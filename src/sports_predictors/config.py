"""Central configuration: filesystem layout and tunable parameters.

All paths are resolved relative to the repository root so that every entry
point (CLI, API, tests) reads and writes the same directories regardless of
the current working directory.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = Path(os.environ.get("SP_RAW_DIR", DATA_DIR / "raw"))
SNAPSHOT_DIR = DATA_DIR / "snapshots"
ARTIFACT_DIR = REPO_ROOT / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "models"
METRIC_DIR = ARTIFACT_DIR / "metrics"
PLOT_DIR = ARTIFACT_DIR / "plots"
WEB_DATA_DIR = REPO_ROOT / "web" / "data"

# Snapshots are versioned: bump this when the cleaning logic changes in a way
# that invalidates previously published numbers.
SNAPSHOT_VERSION = "2026-12-13"


@dataclass(frozen=True)
class EloParams:
    """Elo rating parameters."""

    k: float = 24.0
    home_advantage: float = 60.0
    start_rating: float = 1500.0
    # Ratings regress toward the mean between seasons/matches by this factor.
    regression: float = 0.0


@dataclass(frozen=True)
class Settings:
    """Runtime settings, overridable through environment variables."""

    test_start: str = os.environ.get("SP_TEST_START", "2018-01-01")
    wc_tournament: str = os.environ.get("SP_WC_TOURNAMENT", "FIFA World Cup")
    random_seed: int = 42
    elo: EloParams = field(default_factory=EloParams)


SETTINGS = Settings()


def ensure_dirs() -> None:
    """Create every output directory the pipeline writes to."""
    for directory in (
        RAW_DIR,
        SNAPSHOT_DIR,
        MODEL_DIR,
        METRIC_DIR,
        PLOT_DIR,
        WEB_DATA_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
