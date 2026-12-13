"""Closed-form scoring for hypothetical matchups.

The web client and the API both need to answer the same question without a
round-trip to scikit-learn: *given two competitors, what does the model say?*

Every sport's published JSON artefact carries the fitted logistic
coefficients (already un-standardised back into the original feature space),
the intercept, the final rating state for each entity, and the median rest
value used at training time. Assembling the feature vector and evaluating the
logistic function therefore needs nothing but arithmetic, which is what this
module does. The Elo baseline is computed from the same rating state.
"""

from __future__ import annotations

from .elo import expected_score

GRID_PIT_LANE = 21


def entity_index(payload: dict) -> dict[str, dict]:
    return {entity["id"]: entity for entity in payload["interactive"]["entities"]}


def _grid(value: float | None) -> float:
    if value is None:
        return float(GRID_PIT_LANE)
    value = float(value)
    return float(GRID_PIT_LANE if value <= 0 else value)


def build_features(
    payload: dict,
    a: str,
    b: str,
    *,
    grid_a: float | None = None,
    grid_b: float | None = None,
) -> dict[str, float]:
    """Feature vector for ``a`` versus ``b`` from the published rating state."""
    entities = entity_index(payload)
    if a not in entities or b not in entities:
        raise KeyError(f"unknown competitor: {a if a not in entities else b}")
    ea, eb = entities[a], entities[b]
    rest = float(payload["interactive"]["rest_default"])

    values: dict[str, float] = {
        "neutral": 1.0,
        "home_advantage": 0.0,
        "elo_primary_a": float(ea["elo"]),
        "elo_primary_b": float(eb["elo"]),
        "elo_primary_diff": float(ea["elo"]) - float(eb["elo"]),
        "elo_primary_exp": expected_score(float(ea["elo"]), float(eb["elo"])),
        "primary_matches_a": float(ea["matches"]),
        "primary_matches_b": float(eb["matches"]),
        "primary_matches_diff": float(ea["matches"]) - float(eb["matches"]),
        "form_a": float(ea["form"]),
        "form_b": float(eb["form"]),
        "form_diff": float(ea["form"]) - float(eb["form"]),
        "rest_a": rest,
        "rest_b": rest,
        "rest_diff": 0.0,
    }

    if payload["sport"] == "f1":
        constructors = payload["interactive"].get("constructors", {})
        ca = constructors.get(ea.get("constructor_id"), {"elo": 1500.0, "matches": 0})
        cb = constructors.get(eb.get("constructor_id"), {"elo": 1500.0, "matches": 0})
        grid_a_value = _grid(grid_a)
        grid_b_value = _grid(grid_b)
        values.update(
            {
                "elo_constructor_a": float(ca["elo"]),
                "elo_constructor_b": float(cb["elo"]),
                "elo_constructor_diff": float(ca["elo"]) - float(cb["elo"]),
                "elo_constructor_exp": expected_score(float(ca["elo"]), float(cb["elo"])),
                "constructor_matches_a": float(ca["matches"]),
                "constructor_matches_b": float(cb["matches"]),
                "constructor_matches_diff": float(ca["matches"]) - float(cb["matches"]),
                "x_grid_a": grid_a_value,
                "x_grid_b": grid_b_value,
                "x_grid_diff": grid_b_value - grid_a_value,
            }
        )
    elif payload["sport"] == "mma":
        for metric in (
            "fights",
            "win_rate",
            "sig_landed_pm",
            "sig_acc",
            "td_landed_pm",
            "td_acc",
            "kd_pm",
            "sub_pm",
            "height_in",
            "reach_in",
            "age",
        ):
            va = float(ea.get(metric, 0.0))
            vb = float(eb.get(metric, 0.0))
            values[f"mma_{metric}_diff"] = va - vb
    return values


def logistic_probability(payload: dict, values: dict[str, float]) -> float:
    """Evaluate the published logistic model on a feature vector."""
    interactive = payload["interactive"]
    z = float(interactive["intercept"])
    for coefficient, feature in zip(
        interactive["coefficients"], interactive["features"], strict=True
    ):
        z += float(coefficient) * float(values.get(feature, 0.0))
    return 1.0 / (1.0 + pow(2.718281828459045, -z))


def predict(
    payload: dict,
    a: str,
    b: str,
    *,
    grid_a: float | None = None,
    grid_b: float | None = None,
) -> dict:
    """Full prediction block: Elo baseline, model probability, and the features."""
    values = build_features(payload, a, b, grid_a=grid_a, grid_b=grid_b)
    entities = entity_index(payload)
    model_probability = logistic_probability(payload, values)
    elo_probability = values["elo_primary_exp"]
    return {
        "sport": payload["sport"],
        "side_a": {"id": a, "name": a, **entities[a]},
        "side_b": {"id": b, "name": b, **entities[b]},
        "elo": {
            "probability_a": round(float(elo_probability), 4),
            "probability_b": round(1.0 - float(elo_probability), 4),
            "rating_a": entities[a]["elo"],
            "rating_b": entities[b]["elo"],
        },
        "model": {
            "name": payload["interactive"]["model"],
            "probability_a": round(float(model_probability), 4),
            "probability_b": round(1.0 - float(model_probability), 4),
        },
        "features": {key: round(float(value), 3) for key, value in values.items()},
        "agreement": round(abs(float(model_probability) - float(elo_probability)), 4),
        "winner": a if model_probability >= 0.5 else b,
    }


def available_competitors(payload: dict) -> list[dict]:
    """Entities the interactive predictor will accept, best-rated first."""
    return payload["interactive"]["entities"]
