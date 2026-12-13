"""MMA data pipeline.

Source: the ``Greco1899/scrape_ufc_stats`` dataset on GitHub, a community
scrape of UFCStats (ufcstats.com) that is refreshed daily. Four flat files are
consumed:

* ``ufc_fight_results.csv`` — one row per bout: event, bout, outcome, weight
  class, method, finishing round and finishing time.
* ``ufc_fight_stats.csv`` — per-round, per-fighter striking, grappling and
  control statistics. These describe the bout itself, so they are never used as
  an input for the same bout; the aggregation in ``pipeline._mma_contests``
  only folds them into *cumulative averages over strictly earlier fights*.
* ``ufc_fighter_tott.csv`` — fighter "tale of the tape": height, weight,
  reach, stance and date of birth.
* ``ufc_event_details.csv`` — event -> date and location.

Why this source
---------------
UFCStats is the reference public record for UFC bout history, but it has no
bulk export, so a cached flat-file mirror is used instead of scraping it live.
The mirror publishes the same UFCStats tables as plain CSV on ``raw.`` GitHub
URLs, which makes every download hashable into the project's provenance
manifest, exactly like the other three sports.

Known quirks handled here
-------------------------
* ``EVENT`` values carry a trailing space in the results and stats files but
  not in the event-details file. Every join key is stripped first; without that
  the event-date join silently matches almost nothing.
* ``BOUT`` is ``"Fighter A vs. Fighter B"`` and ``OUTCOME`` is written from the
  first fighter's perspective (``W/L`` = A won, ``L/W`` = B won).
* ``SIG.STR.`` and ``TD`` are ``"landed of attempted"`` strings and can be
  ``"---"``; both are parsed defensively to ``(0, 0)``.
* ``HEIGHT``/``REACH``/``DOB`` use ``"--"`` for missing values (many fighters).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..config import SNAPSHOT_DIR
from .snapshots import download

BASE_URL = "https://raw.githubusercontent.com/Greco1899/scrape_ufc_stats/main"
RESULTS_FILE = "ufc_fight_results.csv"
STATS_FILE = "ufc_fight_stats.csv"
TOTT_FILE = "ufc_fighter_tott.csv"
EVENTS_FILE = "ufc_event_details.csv"

#: ``OUTCOME`` values that identify a decisive bout. Draws (``D/D``) and
#: no-contests (``NC/NC``) are dropped from the modelling history, mirroring the
#: boxing loader.
DECISIVE_OUTCOMES = {"W/L", "L/W"}
BOUT_SEPARATOR = " vs. "

_STAT_FIELDS = ("sig_landed", "sig_attempted", "td_landed", "td_attempted", "kd", "sub_att")
_BIO_FIELDS = ("height_in", "reach_in", "weight_lbs", "stance", "dob")
ROUND_SECONDS = 300.0


def _of(value: object) -> tuple[float, float]:
    """Parse ``"19 of 28"`` into ``(19.0, 28.0)``; anything else gives ``(0, 0)``."""
    head, separator, tail = str(value).partition(" of ")
    if not separator:
        return 0.0, 0.0
    try:
        return float(head), float(tail)
    except ValueError:
        return 0.0, 0.0


def _clock(value: object) -> float:
    """Parse ``"3:48"`` into seconds; anything else gives ``0.0``."""
    minutes, separator, seconds = str(value).partition(":")
    if not separator:
        return 0.0
    try:
        return float(minutes) * 60.0 + float(seconds)
    except ValueError:
        return 0.0


def _height_inches(value: object) -> float:
    match = re.match(r"(\d+)'\s*(\d+)\"", str(value))
    return float(int(match.group(1)) * 12 + int(match.group(2))) if match else np.nan


def _reach_inches(value: object) -> float:
    match = re.match(r"(\d+)\"", str(value))
    return float(match.group(1)) if match else np.nan


def _weight_lbs(value: object) -> float:
    match = re.match(r"(\d+)", str(value))
    return float(match.group(1)) if match else np.nan


#: Canonical divisions, longest / most specific first so that e.g.
#: "Light Heavyweight" is matched before "Heavyweight" and "Women's
#: Strawweight" before "Strawweight". The raw source mixes 100+ variants
#: ("UFC Middleweight Title Bout", "Ultimate Fighter 17 Middleweight
#: Tournament", "Interim Flyweight", ...), all of which collapse onto a single
#: division by substring search.
DIVISIONS = (
    "Women's Strawweight",
    "Women's Flyweight",
    "Women's Bantamweight",
    "Women's Featherweight",
    "Light Heavyweight",
    "Strawweight",
    "Flyweight",
    "Bantamweight",
    "Featherweight",
    "Lightweight",
    "Welterweight",
    "Middleweight",
    "Heavyweight",
)
SPECIAL_CLASSES = ("Catch Weight", "Open Weight")


def _weight_class(value: object) -> str:
    """Collapse a raw ``WEIGHTCLASS`` string to a canonical division.

    ``"UFC Middleweight Title Bout"`` -> ``"Middleweight"`` and
    ``"Ultimate Fighter 17 Middleweight Tournament"`` -> ``"Middleweight"``.
    Unrecognised strings become ``"Unknown"``.
    """
    text = str(value)
    for division in DIVISIONS:
        if division in text:
            return division
    for special in SPECIAL_CLASSES:
        if special in text:
            return special
    return "Unknown"


def _event_dates(events: pd.DataFrame) -> pd.DataFrame:
    frame = events.copy()
    frame["EVENT"] = frame["EVENT"].astype(str).str.strip()
    frame["date"] = pd.to_datetime(frame["DATE"], format="%B %d, %Y", errors="coerce")
    frame = frame.dropna(subset=["date"])
    return frame[["EVENT", "date"]].drop_duplicates("EVENT")


def _fight_stats(stats: pd.DataFrame) -> pd.DataFrame:
    """One row per (event, bout, fighter) with the bout totals across rounds."""
    frame = stats.copy()
    frame["EVENT"] = frame["EVENT"].astype(str).str.strip()
    frame["BOUT"] = frame["BOUT"].astype(str).str.strip()
    landed = frame["SIG.STR."].map(_of)
    takedowns = frame["TD"].map(_of)
    frame["sig_landed"] = [pair[0] for pair in landed]
    frame["sig_attempted"] = [pair[1] for pair in landed]
    frame["td_landed"] = [pair[0] for pair in takedowns]
    frame["td_attempted"] = [pair[1] for pair in takedowns]
    frame["kd"] = pd.to_numeric(frame["KD"], errors="coerce").fillna(0.0)
    frame["sub_att"] = pd.to_numeric(frame["SUB.ATT"], errors="coerce").fillna(0.0)
    return frame.groupby(["EVENT", "BOUT", "FIGHTER"], as_index=False).agg(
        {field: "sum" for field in _STAT_FIELDS}
    )


def _fighter_bio(tott: pd.DataFrame) -> pd.DataFrame:
    frame = tott.copy()
    frame["FIGHTER"] = frame["FIGHTER"].astype(str).str.strip()
    stance = frame["STANCE"].astype(str).str.strip()
    return pd.DataFrame(
        {
            "FIGHTER": frame["FIGHTER"],
            "height_in": frame["HEIGHT"].map(_height_inches),
            "reach_in": frame["REACH"].map(_reach_inches),
            "weight_lbs": frame["WEIGHT"].map(_weight_lbs),
            "stance": stance.where(~stance.isin({"nan", "--", ""}), None),
            "dob": pd.to_datetime(frame["DOB"], format="%b %d, %Y", errors="coerce"),
        }
    ).drop_duplicates("FIGHTER")


def _impute_physical(frame: pd.DataFrame) -> pd.DataFrame:
    """Fill missing height and reach with the weight-class median.

    Roughly 11% of heights and 46% of reaches are missing in the source. The
    fill is a *static* population constant (never derived from a bout result),
    so it cannot leak an outcome; it only makes the difference features
    computable for every fighter.
    """
    long = pd.concat(
        [
            pd.DataFrame(
                {
                    "weight_class": frame["weight_class"],
                    "height_in": frame[f"{side}_height_in"],
                    "reach_in": frame[f"{side}_reach_in"],
                }
            )
            for side in ("a", "b")
        ],
        ignore_index=True,
    )
    by_class = long.groupby("weight_class")[["height_in", "reach_in"]].median()
    overall = long[["height_in", "reach_in"]].median()
    for side in ("a", "b"):
        for field in ("height_in", "reach_in"):
            column = f"{side}_{field}"
            filled = frame[column].fillna(frame["weight_class"].map(by_class[field]))
            frame[column] = filled.fillna(overall[field])
    return frame


def canonicalise(
    results: pd.DataFrame,
    stats: pd.DataFrame,
    tott: pd.DataFrame,
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Collapse the four raw tables into one row per decisive bout.

    The returned frame carries, for each side, the *raw totals of that bout*
    (``a_sig_landed`` ...) plus static physical attributes. Turning those
    totals into leakage-safe pre-fight averages is the job of the contest
    builder, not of this function.
    """
    bouts = results.copy()
    bouts["EVENT"] = bouts["EVENT"].astype(str).str.strip()
    bouts["BOUT"] = bouts["BOUT"].astype(str).str.strip()
    bouts = bouts[bouts["OUTCOME"].isin(DECISIVE_OUTCOMES)]
    bouts = bouts.drop_duplicates(["EVENT", "BOUT"])

    parts = bouts["BOUT"].str.partition(BOUT_SEPARATOR)
    bouts["fighter_a"] = parts[0].str.strip()
    bouts["fighter_b"] = parts[2].str.strip()
    bouts["a_won"] = (bouts["OUTCOME"] == "W/L").to_numpy()

    bouts = bouts.merge(_event_dates(events), on="EVENT", how="left")
    bouts = bouts.dropna(subset=["date"])
    bouts["weight_class"] = bouts["WEIGHTCLASS"].map(_weight_class)
    bouts["finish_round"] = pd.to_numeric(bouts["ROUND"], errors="coerce")
    bouts["bout_seconds"] = (
        (bouts["finish_round"] - 1.0).clip(lower=0.0) * ROUND_SECONDS
        + bouts["TIME"].map(_clock)
    )

    fight_stats = _fight_stats(stats)
    for side in ("a", "b"):
        renamed = fight_stats.rename(
            columns={"FIGHTER": f"fighter_{side}", **{f: f"{side}_{f}" for f in _STAT_FIELDS}}
        )
        keep = ["EVENT", "BOUT", f"fighter_{side}", *[f"{side}_{f}" for f in _STAT_FIELDS]]
        bouts = bouts.merge(renamed[keep], on=["EVENT", "BOUT", f"fighter_{side}"], how="left")
        bouts[f"{side}_has_stats"] = bouts[f"{side}_sig_attempted"].notna()
        for field in _STAT_FIELDS:
            bouts[f"{side}_{field}"] = bouts[f"{side}_{field}"].fillna(0.0)

    bio = _fighter_bio(tott)
    for side in ("a", "b"):
        renamed = bio.rename(
            columns={"FIGHTER": f"fighter_{side}", **{f: f"{side}_{f}" for f in _BIO_FIELDS}}
        )
        keep = [f"fighter_{side}", *[f"{side}_{f}" for f in _BIO_FIELDS]]
        bouts = bouts.merge(renamed[keep], on=f"fighter_{side}", how="left")
        age = (bouts["date"] - bouts[f"{side}_dob"]).dt.days / 365.25
        bouts[f"{side}_age"] = age

    bouts = _impute_physical(bouts)
    median_age = float(pd.concat([bouts["a_age"], bouts["b_age"]]).median())
    bouts["a_age"] = bouts["a_age"].fillna(median_age)
    bouts["b_age"] = bouts["b_age"].fillna(median_age)

    bouts = bouts.sort_values("date", kind="mergesort").reset_index(drop=True)
    bouts["fight_id"] = ["mma_" + str(index) for index in range(len(bouts))]
    bouts["winner"] = np.where(bouts["a_won"], bouts["fighter_a"], bouts["fighter_b"])
    bouts["loser"] = np.where(bouts["a_won"], bouts["fighter_b"], bouts["fighter_a"])
    bouts["sport"] = "mma"
    bouts = bouts.rename(columns={"EVENT": "event", "METHOD": "method"})

    columns = [
        "fight_id",
        "sport",
        "date",
        "event",
        "weight_class",
        "method",
        "finish_round",
        "bout_seconds",
        "fighter_a",
        "fighter_b",
        "a_won",
        "winner",
        "loser",
        *[f"{side}_{field}" for side in ("a", "b") for field in _STAT_FIELDS],
        *[f"{side}_has_stats" for side in ("a", "b")],
        *[f"{side}_{field}" for side in ("a", "b") for field in _BIO_FIELDS],
        *[f"{side}_age" for side in ("a", "b")],
    ]
    return bouts[columns]


def load_mma(*, write_snapshot: bool = True) -> pd.DataFrame:
    """Download, clean, and return one row per decisive UFC bout."""
    results = pd.read_csv(download(f"{BASE_URL}/{RESULTS_FILE}", RESULTS_FILE))
    stats = pd.read_csv(download(f"{BASE_URL}/{STATS_FILE}", STATS_FILE))
    tott = pd.read_csv(download(f"{BASE_URL}/{TOTT_FILE}", TOTT_FILE))
    events = pd.read_csv(download(f"{BASE_URL}/{EVENTS_FILE}", EVENTS_FILE))
    clean = canonicalise(results, stats, tott, events)
    if write_snapshot:
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        clean.to_csv(SNAPSHOT_DIR / "mma_fights.csv", index=False)
    return clean
