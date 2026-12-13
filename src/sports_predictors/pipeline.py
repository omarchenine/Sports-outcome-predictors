"""End-to-end orchestration: data -> features -> models -> evaluation artefacts.

Design notes
------------
* Every sport is reduced to the same honest binary task: *does side A win?*
  Draws never enter the modelling rows (football draws still move the Elo
  ratings, they are simply not scored as a prediction target).
* Splits are strictly chronological. ``cutoff`` is per sport so that each
  evaluation window holds enough matches to be worth reporting.
* Formula 1 is a multi-entrant sport, so races are reduced to head-to-head
  pairs among classified finishers with a randomly oriented A/B side. Rows from
  one race are correlated, which is why the bootstrap in :mod:`evaluation`
  resamples whole races, not rows.
* MMA bouts are oriented at random for the same reason. Unlike the other
  sports, MMA carries rich *prior-performance* features (striking, grappling,
  takedown defence) that have to be accumulated chronologically so that a bout
  can never see its own statistics; ``_mma_contests`` does that accumulation
  before handing the contests to the generic builder.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import (
    ARTIFACT_DIR,
    METRIC_DIR,
    MODEL_DIR,
    SETTINGS,
    SNAPSHOT_VERSION,
    WEB_DATA_DIR,
    EloParams,
    ensure_dirs,
)
from .data import load_boxing, load_f1, load_mma, load_worldcup
from .evaluation import accuracy, log_loss, summarise
from .features.build import Contest, build_features, feature_columns
from .models.train import fit_all, predict_probabilities

SEED = SETTINGS.random_seed
GRID_PIT_LANE = 21  # a pit-lane start is worse than any numbered grid slot
MAX_ENTITIES = 120
MAX_EXAMPLES = 250

#: MMA Elo configuration. Selected on a held-out slice of the *training* period
#: (2015-01-01 → 2018-01-01) by ``mma_elo_sweep``; see ``docs/DATA.md``. MMA is
#: a much lower-scoring, higher-variance sport than boxing — a single strike can
#: end a bout — so it wants a more responsive K than boxing's 24, while a fight
#: card has no venue advantage to model, so the home term is zero.
MMA_ELO = EloParams(k=32.0, home_advantage=0.0, start_rating=1500.0, regression=0.0)
MMA_CUTOFF = "2018-01-01"
MMA_VALIDATION_START = "2015-01-01"

#: Shrinkage constants for the prior-performance features. Every career-to-date
#: rate is pulled toward a population constant so that a debutant does not look
#: like a fighter who has repeatedly landed zero strikes. They are fixed
#: constants, not tuned parameters.
MMA_SHRINK_MINUTES = 30.0  # ~2.5 full fights of accumulated time
MMA_SHRINK_ATTEMPTS = 10.0  # pseudo-attempts for accuracy / defence shares
MMA_SHRINK_FIGHTS = 4.0  # pseudo-fights for the win-rate prior
MMA_WIN_PRIOR = 0.5

#: Per-fight statistic totals as parsed by :mod:`sports_predictors.data.mma`.
MMA_STAT_FIELDS = (
    "sig_landed",
    "sig_attempted",
    "td_landed",
    "td_attempted",
    "kd",
    "sub_att",
)


@dataclass
class SportConfig:
    name: str
    label: str
    cutoff: str
    primary_book: str
    books: list[str]
    eval_only_world_cup: bool = False
    blurb: str = ""
    tags: list[str] = field(default_factory=list)
    #: Fit the logistic candidate so that it is exactly antisymmetric under a
    #: side swap (no intercept, no centring). MMA opts in.
    symmetric: bool = False


SPORTS: dict[str, SportConfig] = {
    "boxing": SportConfig(
        name="boxing",
        label="Boxing",
        cutoff="2005-01-01",
        primary_book="primary",
        books=["primary"],
        blurb=(
            "Professional bouts across 17 weight divisions. Each bout is "
            "oriented at random so the model cannot learn a positional bias."
        ),
        tags=["Boxing", "Elo", "Logistic regression", "Gradient boosting"],
    ),
    "mma": SportConfig(
        name="mma",
        label="MMA",
        cutoff=MMA_CUTOFF,
        primary_book="primary",
        books=["primary"],
        symmetric=True,
        blurb=(
            "UFC bouts since 1993. Only pre-fight information is used: each "
            "fighter's record, recent form, and career-to-date striking, "
            "grappling and takedown-defence rates as they stood before the "
            "bout. Bouts are oriented at random."
        ),
        tags=["MMA", "Elo", "Symmetric logistic", "Gradient boosting"],
    ),
    "f1": SportConfig(
        name="f1",
        label="Formula 1",
        cutoff="2018-01-01",
        primary_book="primary",
        books=["primary", "constructor"],
        blurb=(
            "Races are reduced to head-to-head pairs among classified "
            "finishers, with separate Elo books for drivers and constructors."
        ),
        tags=["Formula 1", "Elo", "Pairwise ranking", "Gradient boosting"],
    ),
    "worldcup": SportConfig(
        name="worldcup",
        label="FIFA World Cup",
        cutoff="2014-01-01",
        primary_book="primary",
        books=["primary"],
        eval_only_world_cup=True,
        blurb=(
            "Ratings are built over the full international history; the model "
            "is evaluated only on FIFA World Cup finals matches."
        ),
        tags=["Football", "Elo", "Calibration", "Small sample"],
    ),
}


# --------------------------------------------------------------------------- #
# Contest construction
# --------------------------------------------------------------------------- #
def _grid(value) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return float(GRID_PIT_LANE)
    value = int(value)
    return float(GRID_PIT_LANE if value <= 0 else value)


def _mma_contests() -> tuple[pd.DataFrame, dict[str, dict]]:
    fights = load_mma()
    rng = np.random.default_rng(SEED + 2)
    flip = rng.random(len(fights)) < 0.5

    # We maintain rolling cumulative counters per fighter so that every contest
    # receives strict pre-fight features (career experience, win rate, striking
    # rate, accuracy, takedown defence, height/reach/age differences).
    # To prevent leakage, these statistics are accumulated from past fights only
    # and updated *after* the contest is emitted.
    history_fights: dict[str, int] = defaultdict(int)
    history_wins: dict[str, int] = defaultdict(float)
    history_minutes: dict[str, float] = defaultdict(float)
    history_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {f: 0.0 for f in MMA_STAT_FIELDS}
    )

    contests: list[Contest] = []
    final_stats: dict[str, dict] = {}
    for i, row in enumerate(fights.itertuples(index=False)):
        fa, fb = row.fighter_a, row.fighter_b

        def _get_raw(side: str, prop: str) -> float:
            return float(getattr(row, f"{side}_{prop}"))

        sa_state = {
            "fights": float(history_fights[fa]),
            "win_rate": float((history_wins[fa] + MMA_SHRINK_FIGHTS * MMA_WIN_PRIOR) / (history_fights[fa] + MMA_SHRINK_FIGHTS)),
            "sig_landed_pm": float(history_stats[fa]["sig_landed"] / max(history_minutes[fa], 1.0)),
            "sig_att_pm": float(history_stats[fa]["sig_attempted"] / max(history_minutes[fa], 1.0)),
            "sig_acc": float((history_stats[fa]["sig_landed"] + MMA_SHRINK_ATTEMPTS * 0.4) / (history_stats[fa]["sig_attempted"] + MMA_SHRINK_ATTEMPTS)),
            "td_landed_pm": float(history_stats[fa]["td_landed"] / max(history_minutes[fa], 1.0)),
            "td_acc": float((history_stats[fa]["td_landed"] + MMA_SHRINK_ATTEMPTS * 0.3) / (history_stats[fa]["td_attempted"] + MMA_SHRINK_ATTEMPTS)),
            "kd_pm": float(history_stats[fa]["kd"] / max(history_minutes[fa], 1.0)),
            "sub_pm": float(history_stats[fa]["sub_att"] / max(history_minutes[fa], 1.0)),
            "height_in": _get_raw("a", "height_in"),
            "reach_in": _get_raw("a", "reach_in"),
            "age": _get_raw("a", "age"),
        }
        sb_state = {
            "fights": float(history_fights[fb]),
            "win_rate": float((history_wins[fb] + MMA_SHRINK_FIGHTS * MMA_WIN_PRIOR) / (history_fights[fb] + MMA_SHRINK_FIGHTS)),
            "sig_landed_pm": float(history_stats[fb]["sig_landed"] / max(history_minutes[fb], 1.0)),
            "sig_att_pm": float(history_stats[fb]["sig_attempted"] / max(history_minutes[fb], 1.0)),
            "sig_acc": float((history_stats[fb]["sig_landed"] + MMA_SHRINK_ATTEMPTS * 0.4) / (history_stats[fb]["sig_attempted"] + MMA_SHRINK_ATTEMPTS)),
            "td_landed_pm": float(history_stats[fb]["td_landed"] / max(history_minutes[fb], 1.0)),
            "td_acc": float((history_stats[fb]["td_landed"] + MMA_SHRINK_ATTEMPTS * 0.3) / (history_stats[fb]["td_attempted"] + MMA_SHRINK_ATTEMPTS)),
            "kd_pm": float(history_stats[fb]["kd"] / max(history_minutes[fb], 1.0)),
            "sub_pm": float(history_stats[fb]["sub_att"] / max(history_minutes[fb], 1.0)),
            "height_in": _get_raw("b", "height_in"),
            "reach_in": _get_raw("b", "reach_in"),
            "age": _get_raw("b", "age"),
        }

        is_flipped = flip[i]
        if is_flipped:
            a, b = fb, fa
            label = 1 if row.winner == fb else 0
            a_st, b_st = sb_state, sa_state
        else:
            a, b = fa, fb
            label = 1 if row.winner == fa else 0
            a_st, b_st = sa_state, sb_state

        extra = {
            "mma_fights_diff": a_st["fights"] - b_st["fights"],
            "mma_win_rate_diff": a_st["win_rate"] - b_st["win_rate"],
            "mma_sig_landed_pm_diff": a_st["sig_landed_pm"] - b_st["sig_landed_pm"],
            "mma_sig_acc_diff": a_st["sig_acc"] - b_st["sig_acc"],
            "mma_td_landed_pm_diff": a_st["td_landed_pm"] - b_st["td_landed_pm"],
            "mma_td_acc_diff": a_st["td_acc"] - b_st["td_acc"],
            "mma_kd_pm_diff": a_st["kd_pm"] - b_st["kd_pm"],
            "mma_sub_pm_diff": a_st["sub_pm"] - b_st["sub_pm"],
            "mma_height_diff": a_st["height_in"] - b_st["height_in"],
            "mma_reach_diff": a_st["reach_in"] - b_st["reach_in"],
            "mma_age_diff": a_st["age"] - b_st["age"],
        }

        contests.append(
            Contest(
                contest_id=row.fight_id,
                date=row.date,
                a=a,
                b=b,
                label=label,
                entities_a={"primary": a},
                entities_b={"primary": b},
                neutral=True,
                home_advantage=0.0,
                extra=extra,
                meta={
                    "a_name": a,
                    "b_name": b,
                    "weight_class": row.weight_class,
                    "event_id": row.event,
                },
            )
        )

        bout_mins = max(float(row.bout_seconds) / 60.0, 0.5)
        history_fights[fa] += 1
        history_fights[fb] += 1
        history_minutes[fa] += bout_mins
        history_minutes[fb] += bout_mins

        if row.winner == fa:
            history_wins[fa] += 1.0
        elif row.winner == fb:
            history_wins[fb] += 1.0

        for f in MMA_STAT_FIELDS:
            history_stats[fa][f] += float(getattr(row, f"a_{f}"))
            history_stats[fb][f] += float(getattr(row, f"b_{f}"))

        final_stats[fa] = sa_state
        final_stats[fb] = sb_state

    frame, state = build_features(contests, ["primary"], primary_book="primary", params=MMA_ELO)
    for entity, info in state["entities"].items():
        st = final_stats.get(entity, {})
        for k, v in st.items():
            info[k] = round(float(v), 4)
    return frame, state


def _boxing_contests() -> tuple[pd.DataFrame, dict[str, dict]]:
    fights = load_boxing()
    rng = np.random.default_rng(SEED)
    flip = rng.random(len(fights)) < 0.5
    contests: list[Contest] = []
    for i, row in enumerate(fights.itertuples(index=False)):
        if flip[i]:
            a, b, label = row.winner, row.loser, 1
        else:
            a, b, label = row.loser, row.winner, 0
        contests.append(
            Contest(
                contest_id=row.fight_id,
                date=row.date,
                a=a,
                b=b,
                label=label,
                entities_a={"primary": a},
                entities_b={"primary": b},
                neutral=True,
                home_advantage=0.0,
                meta={
                    "a_name": a,
                    "b_name": b,
                    "division": row.division,
                    # One fight is one event: bouts never share a simultaneous
                    # block, so each is its own bootstrap cluster.
                    "event_id": row.fight_id,
                },
            )
        )
    return build_features(contests, ["primary"], primary_book="primary")


def _f1_contests() -> tuple[pd.DataFrame, dict[str, dict]]:
    results = load_f1()
    rng = np.random.default_rng(SEED + 1)
    contests: list[Contest] = []
    grid_history: dict[str, list[float]] = {}
    for (season, rnd), race in results.groupby(["season", "round"], sort=False):
        classified = race.dropna(subset=["position"]).sort_values("position")
        if len(classified) < 4:
            continue
        race_date = race["race_date"].iloc[0]
        event_id = f"{int(season)}-R{int(rnd):02d}"
        entries = list(classified.itertuples(index=False))
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                ahead, behind = entries[i], entries[j]
                if rng.random() < 0.5:
                    a_entry, b_entry, label = ahead, behind, 1
                else:
                    a_entry, b_entry, label = behind, ahead, 0
                grid_a = _grid(a_entry.grid)
                grid_b = _grid(b_entry.grid)
                contests.append(
                    Contest(
                        contest_id=f"{event_id}-{a_entry.driver_id}-{b_entry.driver_id}",
                        date=race_date,
                        a=a_entry.driver_id,
                        b=b_entry.driver_id,
                        label=label,
                        entities_a={
                            "primary": a_entry.driver_id,
                            "constructor": a_entry.constructor_id,
                        },
                        entities_b={
                            "primary": b_entry.driver_id,
                            "constructor": b_entry.constructor_id,
                        },
                        neutral=True,
                        home_advantage=0.0,
                        event=event_id,
                        extra={
                            "x_grid_a": grid_a,
                            "x_grid_b": grid_b,
                            "x_grid_diff": grid_b - grid_a,
                        },
                        meta={
                            "a_name": a_entry.driver_name,
                            "b_name": b_entry.driver_name,
                            "event_id": event_id,
                            "season": int(season),
                        },
                    )
                )
        for entry in entries:
            grid_history.setdefault(entry.driver_id, []).append(_grid(entry.grid))
    frame, state = build_features(contests, ["primary", "constructor"], primary_book="primary")
    # Attach the constructor of each driver and their recent average grid.
    latest_ctor = (
        results.sort_values("race_date")
        .groupby("driver_id")["constructor_id"]
        .last()
        .to_dict()
    )
    for entity, info in state["entities"].items():
        history = grid_history.get(entity, [])
        info["constructor_id"] = latest_ctor.get(entity)
        info["avg_grid"] = round(float(np.mean(history[-10:])), 1) if history else GRID_PIT_LANE
    return frame, state


def _worldcup_contests() -> tuple[pd.DataFrame, dict[str, dict]]:
    matches = load_worldcup()
    contests: list[Contest] = []
    for row in matches.itertuples(index=False):
        if row.home_score > row.away_score:
            result, label = 1.0, 1
        elif row.home_score < row.away_score:
            result, label = 0.0, 0
        else:
            result, label = 0.5, None  # draw: moves ratings, not a target
        contests.append(
            Contest(
                contest_id=row.match_id,
                date=row.date,
                a=row.home_team,
                b=row.away_team,
                label=label,
                result=result,
                entities_a={"primary": row.home_team},
                entities_b={"primary": row.away_team},
                neutral=bool(row.neutral),
                home_advantage=0.0 if row.neutral else SETTINGS.elo.home_advantage,
                meta={
                    "a_name": row.home_team,
                    "b_name": row.away_team,
                    "tournament": row.tournament,
                    "is_world_cup": bool(row.is_world_cup),
                    "event_id": str(row.date)[:4],
                },
            )
        )
    return build_features(contests, ["primary"], primary_book="primary")


BUILDERS = {
    "boxing": _boxing_contests,
    "mma": _mma_contests,
    "f1": _f1_contests,
    "worldcup": _worldcup_contests,
}


def build_sport(name: str) -> tuple[pd.DataFrame, dict[str, dict]]:
    frame, state = BUILDERS[name]()
    frame["label"] = frame["label"].astype(int)
    out = ARTIFACT_DIR / "features"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out / f"{name}_features.parquet", index=False)
    return frame, state


def _split(name: str, frame: pd.DataFrame, config: SportConfig):
    train = frame[frame["date"] < pd.Timestamp(config.cutoff)]
    test = frame[frame["date"] >= pd.Timestamp(config.cutoff)]
    if config.eval_only_world_cup:
        test = test[test["is_world_cup"]]
    return train.reset_index(drop=True), test.reset_index(drop=True)


def build_all(cutoff: str | None = None) -> dict[str, dict[str, object]]:
    ensure_dirs()
    summary: dict[str, dict[str, object]] = {}
    for name, config in SPORTS.items():
        frame, _ = build_sport(name)
        train, test = _split(name, frame, config)
        summary[name] = {
            "rows": len(frame),
            "train": len(train),
            "test": len(test),
            "cutoff": config.cutoff,
        }
    return summary


# --------------------------------------------------------------------------- #
# Training and evaluation
# --------------------------------------------------------------------------- #
def _groups(test: pd.DataFrame) -> np.ndarray | None:
    if "event_id" in test.columns:
        return test["event_id"].astype(str).to_numpy()
    return None


def _yearly(test: pd.DataFrame, preds: dict[str, np.ndarray], best: str) -> list[dict]:
    frame = test[["date", "label"]].copy()
    frame["year"] = frame["date"].dt.year
    frame["elo"] = preds["elo"]
    frame["best"] = preds[best]
    rows: list[dict] = []
    for year, group in frame.groupby("year"):
        labels = group["label"].to_numpy()
        rows.append(
            {
                "year": int(year),
                "n": len(group),
                "accuracy_elo": round(float(np.mean((group["elo"] >= 0.5) == labels)), 4),
                "accuracy_best": round(float(np.mean((group["best"] >= 0.5) == labels)), 4),
                "logloss_elo": round(_logloss(labels, group["elo"].to_numpy()), 4),
                "logloss_best": round(_logloss(labels, group["best"].to_numpy()), 4),
            }
        )
    return rows


def _logloss(labels: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1 - 1e-12)
    return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))


def _entities(state: dict[str, dict], limit: int = MAX_ENTITIES) -> list[dict]:
    entities = [e for e in state["entities"].values() if e["matches"] >= 5]
    entities.sort(key=lambda e: (-e["elo"], -e["matches"]))
    return entities[:limit]


def _examples(test: pd.DataFrame, preds: dict[str, np.ndarray], best: str) -> list[dict]:
    frame = test.copy()
    for name, values in preds.items():
        frame[f"p_{name}"] = values
    frame["prominence"] = frame["elo_primary_a"] + frame["elo_primary_b"]
    frame = frame.sort_values("prominence", ascending=False).head(MAX_EXAMPLES)
    frame = frame.sort_values("date")
    out: list[dict] = []
    for row in frame.itertuples(index=False):
        out.append(
            {
                "date": str(row.date.date()),
                "a": row.a_name,
                "b": row.b_name,
                "label": int(row.label),
                "elo_diff": round(float(row.elo_primary_diff), 1),
                "p_elo": round(float(row.p_elo), 4),
                "p_logistic": round(float(row.p_logistic), 4),
                "p_best": round(float(getattr(row, f"p_{best}")), 4),
            }
        )
    return out


def _interactive(
    features: list[str], coefficient_model, state: dict[str, dict], rest_default: float
) -> dict:
    payload = {
        "model": coefficient_model.name,
        "features": features,
        "coefficients": [round(c, 8) for c in coefficient_model.coefficients],
        "intercept": round(float(coefficient_model.intercept), 8),
        "rest_default": round(float(rest_default), 4),
        "entities": _entities(state),
    }
    if "constructor" in state.get("books", {}):
        payload["constructors"] = state["books"]["constructor"]
    return payload


def train_sport(name: str, config: SportConfig) -> dict:
    frame, state = build_sport(name)
    train, test = _split(name, frame, config)
    features = feature_columns(frame)

    models = fit_all(train, test, features, seed=SEED, symmetric=config.symmetric)
    groups = _groups(test)
    labels = test["label"].to_numpy(dtype=int)
    preds: dict[str, np.ndarray] = {}
    blocks: dict[str, dict] = {}
    for model_name, model in models.items():
        probabilities = predict_probabilities(model, test)
        preds[model_name] = probabilities
        blocks[model_name] = summarise(labels, probabilities, groups=groups)

    best = min(blocks, key=lambda m: blocks[m]["log_loss"])

    payload = {
        "sport": name,
        "label": config.label,
        "blurb": config.blurb,
        "tags": config.tags,
        "cutoff": config.cutoff,
        "snapshot": SNAPSHOT_VERSION,
        "elo": {
            "k": SETTINGS.elo.k,
            "home_advantage": SETTINGS.elo.home_advantage,
            "start_rating": SETTINGS.elo.start_rating,
        },
        "features": features,
        "counts": {
            "modelling_rows": len(frame),
            "train_rows": len(train),
            "test_rows": len(test),
            "test_events": int(pd.Series(groups).nunique()) if groups is not None else len(test),
            "unique_entities": len(state["entities"]),
        },
        "date_range": {
            "all_min": str(frame["date"].min().date()),
            "all_max": str(frame["date"].max().date()),
            "test_min": str(test["date"].min().date()),
            "test_max": str(test["date"].max().date()),
        },
        "models": blocks,
        "best_model": best,
        "interactive": _interactive(
            features, models["logistic"], state, float(np.median(frame["rest_a"]))
        ),
        "examples": _examples(test, preds, best),
        "yearly": _yearly(test, preds, best),
    }

    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    (WEB_DATA_DIR / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    (METRIC_DIR / f"{name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    import joblib

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for model_name, model in models.items():
        if model.pipeline is not None:
            joblib.dump(model, MODEL_DIR / f"{name}_{model_name}.joblib")

    return {"best_model": best, "models": blocks, "counts": payload["counts"]}


def train_all() -> dict[str, dict]:
    ensure_dirs()
    report: dict[str, dict] = {}
    summary: dict[str, dict] = {"sports": {}, "snapshot": SNAPSHOT_VERSION}
    for name, config in SPORTS.items():
        result = train_sport(name, config)
        report[name] = result
        payload = json.loads((WEB_DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
        summary["sports"][name] = {
            "label": config.label,
            "cutoff": config.cutoff,
            "best_model": result["best_model"],
            "counts": result["counts"],
            "models": {
                model_name: {
                    "accuracy": block["accuracy"],
                    "log_loss": block["log_loss"],
                    "brier": block["brier"],
                    "ece": block["ece"],
                    "accuracy_ci": block["ci"]["accuracy"],
                }
                for model_name, block in result["models"].items()
            },
            "tags": payload["tags"],
            "blurb": payload["blurb"],
        }
    (WEB_DATA_DIR / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (ARTIFACT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _publish_manifest()
    return report


def _publish_manifest() -> None:
    """Copy the provenance manifest next to the web artefacts for display."""
    from .config import SNAPSHOT_DIR

    source = SNAPSHOT_DIR / "manifest.json"
    if source.exists():
        WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
        (WEB_DATA_DIR / "manifest.json").write_text(
            source.read_text(encoding="utf-8"), encoding="utf-8"
        )
