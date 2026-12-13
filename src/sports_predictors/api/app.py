"""Prediction API.

The service is a thin, read-only wrapper over the JSON artefacts produced by
``sports_predictors.cli train``. It never recomputes ratings on the fly and it
never trains anything: what the API serves is exactly what the evaluation
dashboard publishes, so the numbers cannot drift apart.

Run it with::

    uvicorn sports_predictors.api.app:app --reload
"""

from __future__ import annotations

import json
from functools import cache, lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ..config import WEB_DATA_DIR
from ..interactive import available_competitors, predict

SPORTS = ("boxing", "mma", "f1", "worldcup")


@cache
def load_sport(name: str) -> dict:
    path = WEB_DATA_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"missing artefact {path}; run `python -m sports_predictors.cli train` first"
        )
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_summary() -> dict:
    path = WEB_DATA_DIR / "summary.json"
    if not path.exists():
        raise FileNotFoundError(
            f"missing artefact {path}; run `python -m sports_predictors.cli train` first"
        )
    return json.loads(path.read_text(encoding="utf-8"))


class PredictionRequest(BaseModel):
    sport: str = Field(..., description="one of boxing, mma, f1, worldcup")
    a: str = Field(..., description="competitor id for side A")
    b: str = Field(..., description="competitor id for side B")
    grid_a: int | None = Field(None, ge=1, le=21, description="F1 only: grid slot for A")
    grid_b: int | None = Field(None, ge=1, le=21, description="F1 only: grid slot for B")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Sports Outcome Predictors",
        version="0.1.0",
        description="Elo baselines and machine-learning models for boxing, "
        "MMA, Formula 1, and the FIFA World Cup, evaluated strictly on later-in-time "
        "matches.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "sports": list(SPORTS)}

    @app.get("/summary")
    def summary() -> dict:
        try:
            return load_summary()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/sports")
    def sports() -> list[dict]:
        payloads = []
        for name in SPORTS:
            payload = load_sport(name)
            payloads.append(
                {
                    "sport": name,
                    "label": payload["label"],
                    "blurb": payload["blurb"],
                    "tags": payload["tags"],
                    "cutoff": payload["cutoff"],
                    "counts": payload["counts"],
                    "best_model": payload["best_model"],
                }
            )
        return payloads

    @app.get("/sports/{name}")
    def sport(name: str) -> dict:
        if name not in SPORTS:
            raise HTTPException(status_code=404, detail=f"unknown sport: {name}")
        try:
            return load_sport(name)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/sports/{name}/competitors")
    def competitors(name: str) -> list[dict]:
        if name not in SPORTS:
            raise HTTPException(status_code=404, detail=f"unknown sport: {name}")
        try:
            return available_competitors(load_sport(name))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/predict")
    def make_prediction(request: PredictionRequest) -> dict:
        if request.sport not in SPORTS:
            raise HTTPException(status_code=404, detail=f"unknown sport: {request.sport}")
        if request.a == request.b:
            raise HTTPException(status_code=400, detail="pick two different competitors")
        try:
            payload = load_sport(request.sport)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        try:
            return predict(
                payload, request.a, request.b, grid_a=request.grid_a, grid_b=request.grid_b
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


app = create_app()


def main() -> None:  # pragma: no cover - convenience runner
    import uvicorn

    uvicorn.run("sports_predictors.api.app:app", host="0.0.0.0", port=8000, reload=True)
