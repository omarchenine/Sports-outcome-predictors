"""Model training.

Each sport gets the same honest treatment: an Elo baseline that is never
trained on the test window, plus a small set of machine-learning candidates
that share one fixed feature list. The Elo baseline is a first-class
"model" in every comparison table, so a candidate only earns its place by
beating it on held-out, later-in-time matches.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..config import SETTINGS


@dataclass
class FittedModel:
    name: str
    pipeline: Pipeline | None  # None => the Elo baseline
    features: list[str]
    coefficients: list[float] | None = None
    intercept: float | None = None


def _candidates(seed: int, *, symmetric: bool = False) -> dict[str, Pipeline]:
    """The ML candidates every sport shares.

    ``symmetric`` fits the logistic model so that it is exactly antisymmetric
    under a side swap. The features are already differences, so a swap negates
    every input; removing the intercept and the centring step (``with_mean``)
    makes the log-odds negate exactly, hence ``p(B, A) = 1 - p(A, B)``. Only
    MMA opts in — its bouts are randomly oriented and carry no home advantage,
    so a positional term would be modelling a bias that cannot exist.
    """
    return {
        "logistic": Pipeline(
            [
                ("scale", StandardScaler(with_mean=not symmetric)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        C=1.0,
                        random_state=seed,
                        fit_intercept=not symmetric,
                    ),
                ),
            ]
        ),
        "hist_gbm": Pipeline(
            [
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=300,
                        learning_rate=0.06,
                        max_depth=3,
                        l2_regularization=1.0,
                        random_state=seed,
                    ),
                )
            ]
        ),
    }


def fit_all(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    *,
    seed: int | None = None,
    symmetric: bool = False,
) -> dict[str, FittedModel]:
    """Fit Elo + candidates on ``train`` and expose them for prediction."""
    seed = SETTINGS.random_seed if seed is None else seed
    models: dict[str, FittedModel] = {}

    # Baseline: the pre-match Elo expectation already computed in the features.
    models["elo"] = FittedModel(name="elo", pipeline=None, features=features)

    x_train = train[features].to_numpy(dtype=float)
    y_train = train["label"].to_numpy(dtype=int)

    for name, pipeline in _candidates(seed, symmetric=symmetric).items():
        pipeline.fit(x_train, y_train)
        coefficients = None
        intercept = None
        if name == "logistic":
            clf = pipeline.named_steps["clf"]
            scale = pipeline.named_steps["scale"]
            # Coefficients in the original feature space (undo standardisation).
            coefficients = (clf.coef_[0] / scale.scale_).tolist()
            intercept = float(clf.intercept_[0] - np.sum(
                clf.coef_[0] * scale.mean_ / scale.scale_
            ))
        models[name] = FittedModel(
            name=name,
            pipeline=pipeline,
            features=features,
            coefficients=coefficients,
            intercept=intercept,
        )
    return models


def predict_probabilities(model: FittedModel, frame: pd.DataFrame) -> np.ndarray:
    """Probability that side A wins, for every row in ``frame``."""
    if model.pipeline is None:
        return frame["elo_primary_exp"].to_numpy(dtype=float)
    x = frame[model.features].to_numpy(dtype=float)
    return model.pipeline.predict_proba(x)[:, 1]


def logistic_from_coefficients(coefficients, intercept, features):
    """Closed-form logistic evaluation used by the API and the web client."""

    def score(values: dict[str, float]) -> float:
        z = intercept + sum(
            coefficient * float(values.get(feature, 0.0))
            for coefficient, feature in zip(coefficients, features, strict=True)
        )
        return 1.0 / (1.0 + np.exp(-z))

    return score
