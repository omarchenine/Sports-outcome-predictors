import pytest

from sports_predictors.interactive import (
    available_competitors,
    build_features,
    logistic_probability,
    predict,
)


def _payload(sport="boxing"):
    entities = [
        {"id": "alpha", "elo": 1700.0, "matches": 40, "form": 0.7, "last_date": "2020-01-01"},
        {"id": "beta", "elo": 1550.0, "matches": 30, "form": 0.4, "last_date": "2020-01-01"},
    ]
    features = [
        "neutral", "home_advantage", "elo_primary_a", "elo_primary_b", "elo_primary_diff",
        "elo_primary_exp", "primary_matches_a", "primary_matches_b", "primary_matches_diff",
        "form_a", "form_b", "form_diff", "rest_a", "rest_b", "rest_diff",
    ]
    interactive = {
        "model": "logistic",
        "features": features,
        "coefficients": [0.0, 0.0, 0.002, -0.002, 0.004, 0.0, 0.001, -0.001, 0.002, 0.5, -0.5, 0.6, 0.0, 0.0, 0.0],
        "intercept": 0.0,
        "rest_default": 90.0,
        "entities": entities,
    }
    payload = {"sport": sport, "interactive": interactive}
    if sport == "f1":
        payload["interactive"]["features"] += ["elo_constructor_a", "elo_constructor_b", "elo_constructor_diff",
                                               "elo_constructor_exp", "constructor_matches_a", "constructor_matches_b",
                                               "constructor_matches_diff", "x_grid_a", "x_grid_b", "x_grid_diff"]
        payload["interactive"]["coefficients"] += [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.05, 0.05, -0.05]
        payload["interactive"]["entities"][0]["constructor_id"] = "team-x"
        payload["interactive"]["entities"][1]["constructor_id"] = "team-y"
        payload["interactive"]["constructors"] = {
            "team-x": {"elo": 1600.0, "matches": 100},
            "team-y": {"elo": 1500.0, "matches": 100},
        }
    return payload


def test_build_features_contains_every_model_feature():
    payload = _payload()
    values = build_features(payload, "alpha", "beta")
    for feature in payload["interactive"]["features"]:
        assert feature in values


def test_stronger_side_is_favoured():
    payload = _payload()
    values = build_features(payload, "alpha", "beta")
    assert values["elo_primary_exp"] > 0.5
    assert logistic_probability(payload, values) > 0.5


def test_predict_is_symmetric_for_boxing():
    payload = _payload()
    forward = predict(payload, "alpha", "beta")
    reverse = predict(payload, "beta", "alpha")
    assert forward["model"]["probability_a"] == pytest.approx(1 - reverse["model"]["probability_a"], abs=1e-6)
    assert forward["elo"]["probability_a"] == pytest.approx(1 - reverse["elo"]["probability_a"], abs=1e-6)


def test_predict_reports_elo_and_model_separately():
    result = predict(_payload(), "alpha", "beta")
    assert set(result) >= {"elo", "model", "features", "winner", "agreement"}
    assert result["winner"] in {"alpha", "beta"}
    assert 0.0 <= result["model"]["probability_a"] <= 1.0


def test_f1_prediction_uses_grid_slots():
    payload = _payload("f1")
    values = build_features(payload, "alpha", "beta", grid_a=1, grid_b=10)
    assert values["x_grid_a"] == 1.0
    assert values["x_grid_b"] == 10.0
    assert values["x_grid_diff"] == 9.0


def test_pit_lane_is_encoded_as_worst_grid():
    payload = _payload("f1")
    values = build_features(payload, "alpha", "beta", grid_a=0, grid_b=5)
    assert values["x_grid_a"] == 21.0


def test_unknown_competitor_raises():
    with pytest.raises(KeyError):
        build_features(_payload(), "gamma", "beta")


def test_available_competitors_returns_entities():
    assert len(available_competitors(_payload())) == 2
