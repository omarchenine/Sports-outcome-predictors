"""FastAPI service exposing the trained models and evaluation artefacts."""

from .app import app, create_app

__all__ = ["app", "create_app"]
