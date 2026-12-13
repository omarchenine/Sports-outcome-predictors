"""Boxing data pipeline.

Source: the ``octonion/boxing`` dataset on GitHub, a BoxRec-derived export of
professional bouts split by weight division. Each row is one boxer's
perspective on a bout, so a bout can appear once or twice. We canonicalise to
one row per bout and derive the winner from either perspective.

Columns we rely on (0-indexed in the raw file):
    0  division        2  boxer name      3  bout date      8  opponent name
    16 outcome (W/L/D/NC)  17 win method  18 rounds boxed  19 scheduled rounds
    20 weight class   15 venue
Ambiguous rating columns (21-24) are deliberately ignored: they are
undocumented, and every rating in this project is recomputed from scratch so
that leakage is provably impossible.
"""

from __future__ import annotations

import pandas as pd

from ..config import SNAPSHOT_DIR
from .snapshots import download

BASE_URL = "https://raw.githubusercontent.com/octonion/boxing/master/csv"
DIVISIONS = [
    "Bantamweight",
    "Cruiserweight",
    "Featherweight",
    "Flyweight",
    "Heavyweight",
    "Light+Flyweight",
    "Light+Heavyweight",
    "Light+Middleweight",
    "Light+Welterweight",
    "Lightweight",
    "Middleweight",
    "Minimumweight",
    "Super+Bantamweight",
    "Super+Featherweight",
    "Super+Flyweight",
    "Super+Middleweight",
    "Welterweight",
]

RAW_COLUMNS = {
    0: "division",
    2: "boxer",
    3: "date",
    8: "opponent",
    15: "venue",
    16: "outcome",
    17: "method",
    18: "rounds",
    19: "scheduled_rounds",
    20: "weight_class",
}


def _read_division(division: str) -> pd.DataFrame:
    path = download(f"{BASE_URL}/fights_{division}.csv", f"fights_{division}.csv")
    raw = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    keep = {i: name for i, name in RAW_COLUMNS.items() if i < raw.shape[1]}
    frame = raw[list(keep)].rename(columns=keep)
    frame["division"] = division
    return frame


def _canonicalise(frame: pd.DataFrame) -> pd.DataFrame:
    """Collapse either perspective to a single decisive-or-drawn bout record."""
    frame = frame.copy()
    frame["bout_key"] = [
        f"{date}|{'|'.join(sorted([boxer, opponent]))}"
        for date, boxer, opponent in zip(
            frame["date"], frame["boxer"], frame["opponent"], strict=True
        )
    ]
    # One row per bout is enough: W means `boxer` won, L means `opponent` won.
    deduped = frame.drop_duplicates("bout_key")

    winners: list[str] = []
    losers: list[str] = []
    draws: list[bool] = []
    for boxer, opponent, outcome in zip(
        deduped["boxer"], deduped["opponent"], deduped["outcome"], strict=True
    ):
        if outcome == "W":
            winners.append(boxer)
            losers.append(opponent)
            draws.append(False)
        elif outcome == "L":
            winners.append(opponent)
            losers.append(boxer)
            draws.append(False)
        else:  # D or NC — kept only to expose the draw rate in the summary.
            winners.append(boxer)
            losers.append(opponent)
            draws.append(True)

    clean = pd.DataFrame(
        {
            "bout_key": deduped["bout_key"].to_numpy(),
            "date": deduped["date"].to_numpy(),
            "division": deduped["division"].to_numpy(),
            "winner": winners,
            "loser": losers,
            "draw": draws,
            "method": deduped["method"].to_numpy(),
            "rounds": deduped["rounds"].to_numpy(),
            "scheduled_rounds": deduped["scheduled_rounds"].to_numpy(),
            "weight_class": deduped["weight_class"].to_numpy(),
            "venue": deduped["venue"].to_numpy(),
        }
    )
    clean = clean[~clean["draw"].astype(bool)]
    clean = clean.drop(columns=["draw"])
    clean["date"] = pd.to_datetime(clean["date"], format="%Y-%m-%d", errors="coerce")
    clean = clean.dropna(subset=["date"])
    clean["sport"] = "boxing"
    clean = clean.sort_values("date", kind="mergesort").reset_index(drop=True)
    clean["fight_id"] = ["box_" + str(i) for i in range(len(clean))]
    return clean[
        [
            "fight_id",
            "sport",
            "date",
            "division",
            "winner",
            "loser",
            "method",
            "rounds",
            "scheduled_rounds",
            "weight_class",
            "venue",
        ]
    ]


def load_boxing(*, write_snapshot: bool = True) -> pd.DataFrame:
    """Download, clean, and return one row per decisive professional bout."""
    frames = [_read_division(division) for division in DIVISIONS]
    combined = pd.concat(frames, ignore_index=True)
    clean = _canonicalise(combined)
    if write_snapshot:
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        clean.to_csv(SNAPSHOT_DIR / "boxing_fights.csv", index=False)
    return clean
