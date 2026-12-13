"""Command line entry points.

    python -m sports_predictors.cli fetch   # download + cache raw data
    python -m sports_predictors.cli build   # feature tables + Elo ratings
    python -m sports_predictors.cli train   # models, evaluation, artifacts
    python -m sports_predictors.cli all     # fetch -> build -> train
"""

from __future__ import annotations

import argparse
import sys

from .config import ensure_dirs
from .data import load_boxing, load_f1, load_mma, load_worldcup


def fetch_main(argv: list[str] | None = None) -> int:
    ensure_dirs()
    print("[fetch] boxing …")
    boxing = load_boxing()
    print(f"        {len(boxing):,} decisive bouts, "
          f"{boxing['date'].min().date()} → {boxing['date'].max().date()}")
    print("[fetch] formula 1 …")
    f1 = load_f1(verbose=True)
    print(f"        {len(f1):,} driver-race rows across "
          f"{f1['season'].nunique()} seasons ({f1['season'].min()}-{f1['season'].max()})")
    print("[fetch] world cup …")
    worldcup = load_worldcup()
    wc = worldcup[worldcup["is_world_cup"]]
    print(f"        {len(worldcup):,} internationals, "
          f"{len(wc):,} World Cup finals matches")
    return 0


def build_main(argv: list[str] | None = None) -> int:
    from .pipeline import build_all

    ensure_dirs()
    summary = build_all()
    for sport, info in summary.items():
        print(f"[build] {sport}: {info['rows']:,} modelling rows, "
              f"train {info['train']:,} / test {info['test']:,} (cutoff {info['cutoff']})")
    return 0


def train_main(argv: list[str] | None = None) -> int:
    from .pipeline import train_all

    ensure_dirs()
    report = train_all()
    for sport, metrics in report.items():
        print(f"[train] {sport}: best={metrics['best_model']} "
              f"acc={metrics['models'][metrics['best_model']]['accuracy']:.3f}")
    return 0


def all_main(argv: list[str] | None = None) -> int:
    fetch_main()
    build_main()
    train_main()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sports_predictors")
    parser.add_argument(
        "command",
        choices=["fetch", "build", "train", "all"],
        help="pipeline stage to run",
    )
    args = parser.parse_args(argv)
    handlers = {
        "fetch": fetch_main,
        "build": build_main,
        "train": train_main,
        "all": all_main,
    }
    return handlers[args.command](argv)


if __name__ == "__main__":
    sys.exit(main())
