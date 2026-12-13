# Sports Outcome Predictors

> Predicting the game is easy. Predicting it without seeing the future is the challenge.

Three sports, one honest question: **does a machine-learning model beat a plain
Elo rating at predicting a sporting outcome, when it is only ever allowed to use
information that existed before the event?**

This repository is an applied machine-learning engineering and evaluation
project, not a tips site. It builds chronological data pipelines for **Boxing**,
**Formula 1**, and the **FIFA World Cup**, fits the same model family on each,
and scores every model - including Elo itself - on matches that happened *after*
its training window.

---

## Headline results

Every number below is produced by `sports-train` from real, public data and is
written verbatim to [`web/data/`](web/data) and [`artifacts/metrics/`](artifacts/metrics).
Lower is better for log loss, Brier, and ECE; higher is better for accuracy.
The **Elo baseline is a first-class model** in every row.

| Sport | Test window | Test rows | Model | Accuracy | Log loss | Brier | ECE | Elo accuracy | Elo log loss |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| Boxing | from 2005-01-01 | 126,453 | Gradient boosting | **0.7924** | **0.4422** | **0.1425** | 0.0153 | 0.7801 | 0.5731 |
| Formula 1 | from 2018-01-01 | 38,145 | Gradient boosting | **0.7627** | **0.5232** | **0.1720** | 0.0601 | 0.7125 | 0.5957 |
| FIFA World Cup | from 2014-01-01 | 231 | Logistic regression | **0.7619** | **0.5234** | 0.1725 | 0.0637 | 0.7446 | 0.5428 |

What the table actually says:

- **The model wins everywhere, but by different margins.** On boxing it adds
  ~1.2 accuracy points and cuts log loss by ~23% over Elo. On Formula 1 it adds
  ~5 points. On the World Cup it is a 231-match sample, and its 95% interval
  (0.687-0.828) overlaps the Elo interval (0.693-0.804), so the win over Elo is
  *not* statistically decisive.
- **Formula 1 rewards reading the footnotes.** The trained model beats Elo
  partly because Elo ignores grid position, which is a legal pre-race feature
  here. The task is head-to-head *among classified finishers*, not "who wins the
  race". See [Limitations](#limitations).
- **Probability quality, not accuracy, is the point.** Elo is reasonably
  accurate on boxing but badly calibrated (ECE 0.183). The trained models bring
  ECE down to roughly 0.01-0.06, which is what you actually need if you want to
  trade on a probability.
- **The baseline is strong.** Elo is within a few points of the best model on
  every sport, which is the honest headline: these are hard problems and a
  simple rating is a real competitor.


Full per-model blocks (confusion matrices, reliability curves, bootstrap
confidence intervals, yearly breakdowns) live in `artifacts/metrics/<sport>.json`.

---

## How it works

```
fetch ──► build ──► train
 │         │         └─ models, metrics, calibration, CIs, web/data/*.json
 │         └─ chronological feature tables + final Elo state (parquet)
 └─ cached raw snapshots + SHA-256 provenance manifest
```

### Leakage controls

The whole project hinges on not peeking at the future:

1. **One chronological pass.** The feature builder walks the contest history in
   date order and emits each row *before* it updates any Elo rating or form
   buffer. A row can only ever see strictly earlier contests.
2. **Simultaneous contests are frozen together.** When one event produces many
   rows (a Formula 1 race expands to every pair of finishers), all of those rows
   are scored from the state as it stood *before* the event, then the event is
   applied once. Without this, a later pair in a race would see an earlier pair's
   result from the same race, which is a leak that inflated Formula 1 accuracy by
   ~19 points before it was caught.
3. **No random splits.** Training uses matches before a per-sport cutoff;
   evaluation uses only matches at or after it. There is no shuffle anywhere.
4. **Pre-event features only.** Grid position, prior results, and rating state
   are known before the event. Finishing position is used to build the label,
   never as an input.
5. **Event-level uncertainty.** Formula 1 rows inside one race are correlated,
   so bootstrap confidence intervals resample whole races (grouped by race id),
   not individual rows.
6. **Ratings are recomputed, never imported.** No external or vendor rating is
   used, so no rating can silently carry future information.

### The task, per sport

Every sport is reduced to one honest binary question: *does side A win?* In
Formula 1 and boxing, sides are oriented at random so the model cannot learn a
positional bias. Football draws move the Elo ratings but are not scored as a
prediction target.

---

## Repository layout

| Path | Responsibility |
|---|---|
| `src/sports_predictors/data/` | Fetching, caching, cleaning, and provenance for the three sources |
| `src/sports_predictors/elo.py` | Elo books (driver + constructor aware) and expectation math |
| `src/sports_predictors/features/build.py` | The single leakage-safe chronological feature pass |
| `src/sports_predictors/models/train.py` | Elo baseline, logistic regression, gradient boosting |
| `src/sports_predictors/evaluation.py` | Accuracy, log loss, Brier, ECE, reliability, grouped bootstrap CIs |
| `src/sports_predictors/pipeline.py` | Orchestration; writes `web/data/*.json` and `artifacts/` |
| `src/sports_predictors/interactive.py` | Closed-form scoring shared by the API and the web client |
| `src/sports_predictors/api/app.py` | FastAPI service exposing the same predictions |
| `web/` | The static analytics application (landing, predictor, evaluation, methodology, data, about) |
| `docs/ARCHITECTURE.md`, `docs/DATA.md` | Architecture and per-source data documentation |
| `tests/` | Unit tests for Elo, features, evaluation, interactive scoring, and the API |

---

## Quickstart

Requires Python 3.10+ (3.12 recommended).

```bash
git clone https://github.com/omarchenine/Sports-outcome-predictors.git
cd Sports-outcome-predictors

python3 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -e ".[dev]"      # or: pip install -r requirements.txt
```

### Reproduce the results

```bash
make fetch   # downloads the three public sources into data/raw + data/snapshots
make build   # chronological feature tables + Elo ratings
make train   # models, evaluation, calibration, and web/data/*.json
```

`fetch` is the only step that needs the network. Formula 1 needs ~264 paced
requests because the Jolpica API caps a page at 100 rows; pages are cached
individually so the download is resumable. Re-running the pipeline on the same
snapshot is deterministic - bump `SNAPSHOT_VERSION` in `config.py` when a
cleaning change invalidates published numbers. The provenance manifest with
source URLs, fetch times, byte sizes, and SHA-256 checksums is written to
`data/snapshots/manifest.json` and published to `web/data/manifest.json`.

### Run the app and the API

```bash
make web     # static application on http://localhost:5173
make api     # prediction API on http://localhost:8000  (docs at /docs)
```

The web app reads only the committed JSON artefacts, so it renders real,
already-computed results. The API re-scores matchups live from the published
rating state and logistic coefficients.

### Tests

```bash
make test    # or: .venv/bin/python -m pytest -q
```

The suite (37 tests) covers Elo invariants, the leakage guards in the feature
pass (including the simultaneous-event guard), the metrics and grouped
bootstrap, the interactive scorer, and the API.

---

## Data sources

All three sources are public and real; nothing on the dashboard is synthetic.
Summarised here, documented in full in [`docs/DATA.md`](docs/DATA.md):

| Sport | Source | Coverage |
|---|---|---|
| Boxing | [`octonion/boxing`](https://github.com/octonion/boxing) (BoxRec-derived) | ~144,800 decisive bouts, 1935-2015 |
| Formula 1 | Jolpica (Ergast-compatible) API | Driver-race results, 1958-present |
| FIFA World Cup | [`martj42/international_results`](https://github.com/martj42/international_results) | All men's internationals, 1872-present |

---

## Limitations

Honesty is part of the deliverable, so these are stated rather than hidden:

- **Formula 1 is a rosier task than it sounds.** Pairs are drawn from classified
  finishers and grid position is a legal feature, so part of the ~5 point gain
  over Elo is the model reading starting order that Elo ignores. It does not
  predict race winners, poles, or retirements, and a race is not a two-car field.
- **The World Cup sample is small.** 231 decisive finals matches over four
  tournaments, so the confidence intervals are wide and reported, not glossed over.
- **The boxing predictor invites unrealistic matchups.** It will happily score a
  heavyweight against a welterweight, which never happens in reality. It is an
  exploration tool over historical ratings, not a matchmaker.
- **The boxing export ends in 2015.** There is no genuinely upcoming fight, so
  the predictor is an exploration tool over historical matchups, not a fixture
  picker. Bout-level pre-fight statistics (reach, stance, weigh-in) are absent.
- **Draws are excluded from football modelling** because the task is binary.
  The ratings still see them.
- **No betting odds, injuries, weather, or transfers.** They are not in the
  public sources used and inventing them would break reproducibility.
- **Single train/test window per sport.** It is chronological and leakage-safe
  but a full walk-forward re-fit per season would give a stronger estimate and
  is the natural next step.

---

## Deployment

The application is a static site with a small read-only JSON payload, so it is
published with **GitHub Pages** straight from `web/` (see
[`.github/workflows/pages.yml`](.github/workflows/pages.yml)). The FastAPI
service is optional and can be hosted separately for live scoring.

[`ci.yml`](.github/workflows/ci.yml) runs `ruff` and the test suite on every
push, and a second job asserts that the committed artefacts are internally
consistent (all three sports present, models non-empty, coefficients present,
accuracy within [0, 1]).

---

## License

MIT.
