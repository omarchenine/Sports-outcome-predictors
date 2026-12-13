"""Formula 1 data pipeline via the Jolpica (Ergast-compatible) API.

Endpoint: ``https://api.jolpi.ca/ergast/f1/results.json``. The API caps a page
at 100 result rows, so the whole history is walked with offset pagination.
Every page is cached to ``data/raw/f1_pages`` the moment it arrives, which
makes the fetch resumable after a rate-limit and keeps reruns reproducible.
Requests are paced at one per second; the public endpoint rate-limits bursts.
"""

from __future__ import annotations

import json
import time
from typing import Any

import pandas as pd

from ..config import RAW_DIR, SNAPSHOT_DIR
from .snapshots import USER_AGENT

API_ROOT = "https://api.jolpi.ca/ergast/f1"
PAGE_SIZE = 100
PAGE_DIR = RAW_DIR / "f1_pages"
SEASON_START = 1958  # first season with a constructors' championship
REQUEST_PAUSE = 1.0


def _fetch_json(url: str, *, retries: int = 6) -> dict[str, Any]:
    import requests

    for attempt in range(retries):
        response = requests.get(url, timeout=60, headers={"User-Agent": USER_AGENT})
        if response.status_code == 429:
            time.sleep(20.0 * (attempt + 1))
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError(f"Gave up fetching {url}")


def _get_page(offset: int, *, refresh: bool = False) -> dict[str, Any]:
    PAGE_DIR.mkdir(parents=True, exist_ok=True)
    cached = PAGE_DIR / f"offset_{offset:06d}.json"
    if cached.exists() and not refresh:
        return json.loads(cached.read_text(encoding="utf-8"))
    payload = _fetch_json(f"{API_ROOT}/results.json?limit={PAGE_SIZE}&offset={offset}")
    cached.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def _to_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _flatten_races(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for race in payload["MRData"]["RaceTable"]["Races"]:
        circuit = race.get("Circuit", {})
        for result in race.get("Results", []):
            driver = result.get("Driver", {})
            constructor = result.get("Constructor", {})
            rows.append(
                {
                    "season": int(race["season"]),
                    "round": int(race["round"]),
                    "race_name": race["raceName"],
                    "race_date": race.get("date"),
                    "circuit_id": circuit.get("circuitId"),
                    "circuit_name": circuit.get("circuitName"),
                    "country": circuit.get("Location", {}).get("country"),
                    "driver_id": driver.get("driverId"),
                    "driver_name": f"{driver.get('givenName', '')} {driver.get('familyName', '')}".strip(),
                    "driver_nationality": driver.get("nationality"),
                    "constructor_id": constructor.get("constructorId"),
                    "constructor_name": constructor.get("name"),
                    "grid": _to_int(result.get("grid")),
                    "position": _to_int(result.get("position")),
                    "position_text": result.get("positionText"),
                    "points": _to_float(result.get("points")),
                    "status": result.get("status"),
                    "laps": _to_int(result.get("laps")),
                }
            )
    return rows


def fetch_results(*, verbose: bool = False) -> list[dict[str, Any]]:
    """Walk every page (resuming from cache) and return flat driver-race rows."""
    first = _get_page(0)
    total = int(first["MRData"]["total"])
    rows = _flatten_races(first)

    offset = PAGE_SIZE
    while offset < total:
        payload = _get_page(offset)
        rows.extend(_flatten_races(payload))
        if verbose and offset % 5000 == 0:
            print(f"  f1: {offset}/{total} pages of results collected")
        offset += PAGE_SIZE
        if not (PAGE_DIR / f"offset_{offset:06d}.json").exists():
            time.sleep(REQUEST_PAUSE)

    rows = [row for row in rows if row["season"] >= SEASON_START]
    return rows


def load_f1(*, write_snapshot: bool = True, verbose: bool = False) -> pd.DataFrame:
    """Return one row per driver-race entry, chronologically ordered."""
    cache = SNAPSHOT_DIR / "f1_results.json"
    if cache.exists():
        rows = json.loads(cache.read_text(encoding="utf-8"))
    else:
        rows = fetch_results(verbose=verbose)
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(rows), encoding="utf-8")

    frame = pd.DataFrame(rows)
    frame["race_date"] = pd.to_datetime(frame["race_date"], errors="coerce")
    frame = frame.dropna(subset=["race_date", "driver_id", "constructor_id"])
    frame = frame.drop_duplicates(["season", "round", "driver_id"])
    frame = frame.sort_values(["race_date", "round"], kind="mergesort").reset_index(drop=True)
    frame["sport"] = "f1"
    if write_snapshot:
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        frame.to_csv(SNAPSHOT_DIR / "f1_results.csv", index=False)
    return frame
