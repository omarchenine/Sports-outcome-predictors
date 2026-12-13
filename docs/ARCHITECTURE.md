# Architecture

The project is deliberately small and modular. Each stage has one job, reads
only what the previous stage produced, and can be run on its own.

```
data/raw ──► data/snapshots ──► artifacts/features ──► artifacts/{metrics,models}
   │               │                    │                        │
 fetch           clean              features + Elo           training + evaluation
                                                     └──► web/data/*.json ──► web/ (static site)
                                                                   │
                                                            api/ (FastAPI, optional)
```

## Modules

| Module | Responsibility |
| --- | --- |
| `config.py` | Filesystem layout, Elo parameters, snapshot version. All paths resolve from the repo root. |
| `elo.py` | The Elo rating engine. Pure, dependency-free, unit-tested. The single most important leakage guard: ratings are only ever read *before* being updated. |
| `data/snapshots.py` | Cached downloads plus a SHA-256 provenance manifest. |
| `data/boxing.py` | Downloads the 17 division files, canonicalises each bout to one row, derives the winner, drops draws and no-contests. |
| `data/f1.py` | Walks the Jolpica (Ergast-compatible) results endpoint with offset pagination, caching every page so the fetch is resumable under rate limiting. |
| `data/worldcup.py` | Loads the full men's international history and flags FIFA World Cup finals matches. |
| `features/build.py` | The chronological feature builder. Walks contests in date order, emits a feature row *before* updating any rating, and returns the final rating state used by the interactive predictor. |
| `models/train.py` | Fits the Elo baseline (already computed in the features) and the ML candidates. Un-standardises logistic coefficients so the web client can score matchups without scikit-learn. |
| `evaluation.py` | Accuracy, log loss, Brier, ECE, reliability curves, confusion matrices, and a group-aware bootstrap. |
| `pipeline.py` | Orchestration per sport: build the contest list from raw data, engineer features, split chronologically, fit, evaluate, and publish artefacts. |
| `interactive.py` | Closed-form scoring of hypothetical matchups from the published coefficients and rating state. Used by both the API and the web client. |
| `api/app.py` | FastAPI service exposing the published artefacts. Read-only; it never retrains. |
| `cli.py` | `fetch`, `build`, `train`, `all`. |

## The three sports as one task

Every sport is reduced to the same binary question: **does side A win?**

| Sport | Contest | Rows per event | Extra features |
| --- | --- | --- | --- |
| Boxing | One bout | 1 (orientation randomised) | — |
| Formula 1 | Head-to-head pair among classified finishers | n·(n−1)/2 | grid slots, driver Elo, constructor Elo |
| FIFA World Cup | One international | 1 | neutral venue, home advantage |

Draws are handled uniformly: they update the ratings (they are worth 0.5) but
never become a modelling row, because the target is binary.

Randomly orienting side A/B for boxing and F1 removes any positional bias the
learner could otherwise exploit.

## Leakage controls

1. **Single chronological pass.** `build_features` emits a row before mutating
   the books, so no feature can contain its own outcome.
2. **Time-based split.** `train` uses `date < cutoff`, `test` uses
   `date >= cutoff`. There is no `train_test_split` with `shuffle=True`
   anywhere in the codebase.
3. **Baseline is not fitted on test.** The Elo expectation is produced by the
   same chronological pass, so it cannot have seen the future either.
4. **Group-aware uncertainty.** The bootstrap resamples whole events (races,
   tournaments), not rows, so correlated rows within an event cannot fake
   precision.
5. **Recomputed ratings.** Rating columns present in the raw boxing export are
   ignored; every rating in the project is recomputed from scratch.

## Extraction and publishing

`train_sport` writes one JSON document per sport to `web/data/` (compact, for
the browser) and `artifacts/metrics/` (indented, for humans). `train_all`
writes `summary.json` and copies the provenance manifest next to the web
artefacts. The static site reads only those files, so the dashboard and the
predictor are guaranteed to agree with the evaluation.
