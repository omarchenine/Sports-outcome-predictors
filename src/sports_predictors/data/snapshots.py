"""Raw data acquisition helpers.

Every download is written to ``data/raw`` once and reused afterwards, so a
rerun of the pipeline uses exactly the same snapshot. A provenance manifest
records where each file came from, when it was fetched, its size, and a SHA-256
checksum. The manifest is committed; the raw files themselves are not.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from ..config import RAW_DIR, SNAPSHOT_DIR

MANIFEST_PATH = SNAPSHOT_DIR / "manifest.json"
USER_AGENT = "sports-outcome-predictors/0.1 (+https://chenine.tech)"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(
    url: str,
    filename: str,
    *,
    force: bool = False,
    retries: int = 3,
    timeout: int = 60,
) -> Path:
    """Download ``url`` to ``data/raw/<filename>`` and return the local path.

    The file is only fetched once unless ``force`` is set, which keeps reruns
    reproducible and offline-friendly.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    target = RAW_DIR / filename
    if target.exists() and not force:
        return target

    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = requests.get(
                url, timeout=timeout, headers={"User-Agent": USER_AGENT}
            )
            response.raise_for_status()
            target.write_bytes(response.content)
            _record_provenance(url, filename, target)
            return target
        except Exception as exc:  # retried, then surfaced below
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}: {last_error}")


def _record_provenance(url: str, filename: str, path: Path) -> None:
    manifest = read_manifest()
    manifest[filename] = {
        "source_url": url,
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def read_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.exists():
        return {}
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
