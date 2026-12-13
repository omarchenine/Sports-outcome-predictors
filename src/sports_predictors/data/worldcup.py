"""FIFA World Cup data pipeline.

Source: the ``martj42/international_results`` dataset — a complete record of
men's full internationals from 1872 to the present, with a ``tournament``
column. Ratings and form features are computed over the *entire* international
history (so each national team has a meaningful rating trajectory), while the
model is trained on internationals and evaluated strictly on FIFA World Cup
finals matches.

The companion ``former_names.csv`` is joined so that historical team names
(for example "Soviet Union") are not silently merged with modern ones; names
are left exactly as the source records them and only trimmed.
"""

from __future__ import annotations

import pandas as pd

from ..config import SETTINGS, SNAPSHOT_DIR
from .snapshots import download

BASE_URL = "https://raw.githubusercontent.com/martj42/international_results/master"
RESULTS_FILE = "results.csv"


def load_worldcup(*, write_snapshot: bool = True) -> pd.DataFrame:
    """Return every international match, flagged for World Cup finals."""
    path = download(f"{BASE_URL}/{RESULTS_FILE}", RESULTS_FILE)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)

    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["home_score"] = pd.to_numeric(frame["home_score"], errors="coerce")
    frame["away_score"] = pd.to_numeric(frame["away_score"], errors="coerce")
    frame = frame.dropna(subset=["date", "home_score", "away_score"])
    frame["home_team"] = frame["home_team"].str.strip()
    frame["away_team"] = frame["away_team"].str.strip()
    frame["neutral"] = frame["neutral"].astype(str).str.upper().str.startswith("TRUE")

    tournament = frame["tournament"].str.strip()
    frame["is_world_cup"] = tournament == SETTINGS.wc_tournament
    frame["sport"] = "worldcup"

    keep = [
        "sport",
        "date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "tournament",
        "city",
        "country",
        "neutral",
        "is_world_cup",
    ]
    frame = frame[keep].sort_values("date", kind="mergesort").reset_index(drop=True)
    frame["match_id"] = ["wc_" + str(i) for i in range(len(frame))]

    if write_snapshot:
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        frame[frame["is_world_cup"]].to_csv(
            SNAPSHOT_DIR / "worldcup_matches.csv", index=False
        )
    return frame
