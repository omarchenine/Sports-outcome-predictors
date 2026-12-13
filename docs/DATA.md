# Data sources

All three sources are public and real. Nothing on the dashboard is synthetic.
Every download is cached to `data/raw/` and recorded in
`data/snapshots/manifest.json` with its source URL, fetch time, byte size, and
SHA-256 checksum. The manifest is committed; the raw files are not.

## Boxing — `octonion/boxing`

- **URL:** `https://raw.githubusercontent.com/octonion/boxing/master/csv/fights_<Division>.csv`
- **Content:** a BoxRec-derived export of professional bouts, split into 17
  weight divisions. Each row is one boxer's perspective on a bout, so a bout
  can appear once or twice.
- **Processing:** rows are canonicalised to one row per bout keyed on
  `date + sorted(boxer, opponent)`; the winner is derived from either
  perspective (`W` means the row's boxer won); draws and no-contests are
  dropped from modelling (they still move ratings if present).
- **Columns used:** division, boxer, date, opponent, venue, outcome, method,
  rounds, scheduled rounds, weight class.
- **Deliberately ignored:** raw rating columns 21–24. They are undocumented and
  would be a leakage risk; every rating here is recomputed.
- **Coverage:** ~144,800 decisive bouts, 1935-04-21 → 2015-05-02.
- **Limitations:** the export ends in 2015, so there is no genuinely upcoming
  fight to score. Bout-level pre-fight statistics (reach, stance, weigh-in) are
  not present, so the feature set is ratings, experience, form, and rest.
- **Known issue:** the raw files are pipe/multi-delimiter CSVs with no header;
  column indices are pinned in `data/boxing.py`.

## Formula 1 — Jolpica (Ergast-compatible) API

- **URL:** `https://api.jolpi.ca/ergast/f1/results.json?limit=100&offset=<n>`
- **Content:** every race result since 1950, one row per driver-race entry,
  including grid position, finishing position, points, laps, status, circuit,
  and constructor.
- **Processing:** pages are walked with offset pagination at 100 rows per page
  and cached individually to `data/raw/f1_pages/`, which makes the fetch
  resumable if the public endpoint rate-limits. Requests are paced at ~1/s and
  a 429 triggers exponential backoff.
- **Scope:** seasons from 1958 onward (the first constructors' championship).
- **Coverage:** ~26,400 result rows across 26,000+ total records.
- **Limitations:** the API caps a page at 100 rows regardless of the `limit`
  parameter, so the full history is ~264 requests. Public rate limiting makes a
  cold fetch slow; the page cache is the mitigation.
- **Pre-event availability:** `grid`, `constructor_id`, and all prior results are
  known before a race. Finishing position is used only to build the label, never
  as a feature.

## FIFA World Cup — `martj42/international_results`

- **URL:** `https://raw.githubusercontent.com/martj42/international_results/master/results.csv`
- **Content:** every men's full international from 1872 to the present, with
  scores, venue, city, country, a `neutral` flag, and a `tournament` column.
- **Processing:** World Cup finals matches are flagged with
  `tournament == "FIFA World Cup"`. Ratings and form are computed over the
  **entire** international history so each nation has a meaningful trajectory;
  the model is trained on internationals and evaluated only on World Cup finals.
- **Team names** are left exactly as the source records them (historical names
  such as "Soviet Union" are not merged with modern ones).
- **Limitations:** World Cup finals are a small sample — a handful of
  tournaments and roughly a hundred decisive matches. Confidence intervals are
  correspondingly wide.

## What is *not* used

- No synthetic or simulated results are mixed into any evaluation.
- No injury lists, transfer news, weather, or betting odds. They are not in the
  public sources used here and inventing them would break reproducibility.
- No pre-computed ratings from any source, so no rating can leak its own future.

## Reproducing

```bash
python -m sports_predictors.cli fetch   # downloads + writes the manifest
```

Rerunning `fetch` reuses the cached files, so the pipeline is deterministic
given the same snapshot. Bump `SNAPSHOT_VERSION` in `config.py` when a change
invalidates previously published numbers.
