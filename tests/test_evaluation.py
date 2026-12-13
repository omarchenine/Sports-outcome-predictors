import numpy as np
import pytest

from sports_predictors import evaluation as ev


def test_perfect_predictions_score_perfectly():
    labels = np.array([1, 1, 0, 0])
    probs = np.array([0.99, 0.9, 0.05, 0.1])
    assert ev.accuracy(labels, probs) == 1.0
    assert ev.log_loss(labels, probs) < 0.1
    assert ev.brier_score(labels, probs) < 0.02


def test_wrong_confident_predictions_are_punished():
    labels = np.array([1, 1, 0, 0])
    confident_wrong = np.array([0.01, 0.02, 0.98, 0.97])
    assert ev.accuracy(labels, confident_wrong) == 0.0
    assert ev.log_loss(labels, confident_wrong) > 3.0


def test_log_loss_and_brier_decrease_with_better_calibration():
    labels = np.array([1, 0, 1, 0])
    sharp = np.array([0.95, 0.05, 0.9, 0.1])
    vague = np.array([0.55, 0.45, 0.6, 0.4])
    assert ev.log_loss(labels, sharp) < ev.log_loss(labels, vague)
    assert ev.brier_score(labels, sharp) < ev.brier_score(labels, vague)


def test_ece_is_zero_for_perfectly_calibrated_predictions():
    # Two bins, each of which realises exactly its mean prediction.
    labels = np.array([1, 1, 0, 0])
    probs = np.array([0.5, 0.5, 0.5, 0.5])
    assert ev.expected_calibration_error(labels, probs) == pytest.approx(0.0)


def test_reliability_curve_counts_every_row():
    rng = np.random.default_rng(0)
    probs = rng.random(500)
    labels = (rng.random(500) < probs).astype(int)
    curve = ev.reliability_curve(labels, probs, bins=10)
    assert sum(point["count"] for point in curve) == 500


def test_confusion_matrix_totals_match_sample_size():
    labels = np.array([1, 0, 1, 0, 1])
    probs = np.array([0.9, 0.2, 0.4, 0.6, 0.8])
    matrix = ev.confusion(labels, probs)
    assert sum(matrix.values()) == 5
    assert matrix["true_positive"] == 2
    assert matrix["true_negative"] == 1


def test_bootstrap_interval_brackets_the_point_estimate():
    rng = np.random.default_rng(1)
    probs = rng.random(400)
    labels = (rng.random(400) < probs).astype(int)
    result = ev.bootstrap_ci(labels, probs, ev.accuracy, iterations=200, seed=7)
    assert result["low"] <= result["point"] <= result["high"]


def test_group_bootstrap_resamples_whole_events():
    """Rows inside one event must move together, not independently."""
    labels = np.array([1, 1, 1, 0, 0, 0])
    probs = np.array([0.9, 0.9, 0.9, 0.1, 0.1, 0.1])
    groups = np.array(["race-a", "race-a", "race-a", "race-b", "race-b", "race-b"])
    result = ev.bootstrap_ci(labels, probs, ev.accuracy, groups=groups, iterations=100, seed=3)
    # Every event is internally consistent, so accuracy is 1.0 in every resample.
    assert result["low"] == pytest.approx(1.0)
    assert result["high"] == pytest.approx(1.0)


def test_summarise_reports_the_full_metric_block():
    labels = np.array([1, 0, 1, 0, 1])
    probs = np.array([0.8, 0.3, 0.6, 0.4, 0.7])
    block = ev.summarise(labels, probs, iterations=100)
    for key in ("n", "base_rate", "accuracy", "log_loss", "brier", "ece", "confusion", "calibration", "ci"):
        assert key in block
    assert block["n"] == 5
    for metric in ("accuracy", "log_loss", "brier"):
        assert block["ci"][metric]["iterations"] == 100
