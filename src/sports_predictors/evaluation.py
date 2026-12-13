"""Evaluation metrics, calibration, and uncertainty.

Accuracy alone hides a lot: a model can be accurate and badly calibrated, and
a probability model is only useful if its probabilities mean something. Every
report therefore carries accuracy, log loss, the Brier score, calibration, and
a bootstrap confidence interval computed by resampling whole events (races or
tournaments) rather than individual rows, so that clustered rows do not fake
precision.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise

import numpy as np

EPS = 1e-12


def accuracy(labels: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean((probs >= 0.5).astype(int) == labels))


def log_loss(labels: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs, EPS, 1 - EPS)
    return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))


def brier_score(labels: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean((probs - labels) ** 2))


def expected_calibration_error(labels: np.ndarray, probs: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(labels)
    ece = 0.0
    for low, high in pairwise(edges):
        mask = (probs >= low) & (probs < high if high < 1.0 else probs <= high)
        if not mask.any():
            continue
        gap = abs(probs[mask].mean() - labels[mask].mean())
        ece += gap * mask.sum() / total
    return float(ece)


def reliability_curve(
    labels: np.ndarray, probs: np.ndarray, bins: int = 10
) -> list[dict[str, float]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    curve: list[dict[str, float]] = []
    for low, high in pairwise(edges):
        mask = (probs >= low) & (probs < high if high < 1.0 else probs <= high)
        if not mask.any():
            continue
        curve.append(
            {
                "bin_low": round(float(low), 3),
                "bin_high": round(float(high), 3),
                "count": int(mask.sum()),
                "mean_predicted": round(float(probs[mask].mean()), 4),
                "fraction_positive": round(float(labels[mask].mean()), 4),
            }
        )
    return curve


def confusion(labels: np.ndarray, probs: np.ndarray) -> dict[str, int]:
    pred = (probs >= 0.5).astype(int)
    return {
        "true_positive": int(np.sum((pred == 1) & (labels == 1))),
        "false_positive": int(np.sum((pred == 1) & (labels == 0))),
        "false_negative": int(np.sum((pred == 0) & (labels == 1))),
        "true_negative": int(np.sum((pred == 0) & (labels == 0))),
    }


def _make_resampler(
    labels: np.ndarray,
    probs: np.ndarray,
    groups: np.ndarray | None,
    rng: np.random.Generator,
) -> Callable[[], tuple[np.ndarray, np.ndarray]]:
    """Build a draw function once so the group index is not rebuilt per sample.

    Groups are factored to integers and their row positions are computed a
    single time; each draw only re-picks groups and concatenates their blocks.
    The previous implementation recomputed ``np.where(groups == g)`` for every
    group on every iteration, which turned a 1,000-sample bootstrap over string
    event ids into a multi-minute job.
    """
    n = len(labels)
    if groups is None:

        def draw_rows() -> tuple[np.ndarray, np.ndarray]:
            index = rng.integers(0, n, n)
            return labels[index], probs[index]

        return draw_rows

    codes = np.unique(np.asarray(groups), return_inverse=True)[1]
    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes)
    positions = np.split(order, np.cumsum(counts)[:-1])
    n_groups = len(positions)

    def draw_groups() -> tuple[np.ndarray, np.ndarray]:
        picked = rng.integers(0, n_groups, n_groups)
        index = np.concatenate([positions[p] for p in picked])
        return labels[index], probs[index]

    return draw_groups


def bootstrap_ci(
    labels: np.ndarray,
    probs: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    *,
    groups: np.ndarray | None = None,
    iterations: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    draw = _make_resampler(np.asarray(labels), np.asarray(probs, dtype=float), groups, rng)
    samples = [metric(*draw()) for _ in range(iterations)]
    lower, upper = np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "point": round(float(metric(labels, probs)), 6),
        "low": round(float(lower), 6),
        "high": round(float(upper), 6),
        "iterations": iterations,
    }


def summarise(
    labels: np.ndarray,
    probs: np.ndarray,
    *,
    groups: np.ndarray | None = None,
    bins: int = 10,
    iterations: int = 1000,
    seed: int = 42,
) -> dict[str, object]:
    """Full metric block for one model on one evaluation set."""
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, dtype=float)
    return {
        "n": len(labels),
        "base_rate": round(float(labels.mean()), 4),
        "accuracy": round(accuracy(labels, probs), 4),
        "log_loss": round(log_loss(labels, probs), 4),
        "brier": round(brier_score(labels, probs), 4),
        "ece": round(expected_calibration_error(labels, probs, bins), 4),
        "confusion": confusion(labels, probs),
        "calibration": reliability_curve(labels, probs, bins),
        "ci": {
            "accuracy": bootstrap_ci(labels, probs, accuracy, groups=groups,
                                     iterations=iterations, seed=seed),
            "log_loss": bootstrap_ci(labels, probs, log_loss, groups=groups,
                                     iterations=iterations, seed=seed),
            "brier": bootstrap_ci(labels, probs, brier_score, groups=groups,
                                  iterations=iterations, seed=seed),
        },
    }
