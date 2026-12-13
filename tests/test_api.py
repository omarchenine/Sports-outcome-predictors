import pytest
from fastapi.testclient import TestClient

from sports_predictors.api.app import app, load_sport
from sports_predictors.config import WEB_DATA_DIR

client = TestClient(app)

ARTIFACTS = WEB_DATA_DIR / "boxing.json"
needs_artifacts = pytest.mark.skipif(
    not ARTIFACTS.exists(), reason="run `python -m sports_predictors.cli train` first"
)


def test_health_always_responds():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_unknown_sport_is_not_found():
    assert client.get("/sports/cricket").status_code == 404
    assert client.post("/predict", json={"sport": "cricket", "a": "x", "b": "y"}).status_code == 404


@needs_artifacts
def test_sports_listing_covers_all_four_domains():
    response = client.get("/sports")
    assert response.status_code == 200
    assert {row["sport"] for row in response.json()} == {"boxing", "mma", "f1", "worldcup"}


@needs_artifacts
def test_predict_returns_probabilities_and_features():
    payload = load_sport("boxing")
    ids = [entity["id"] for entity in payload["interactive"]["entities"]]
    response = client.post("/predict", json={"sport": "boxing", "a": ids[0], "b": ids[1]})
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["model"]["probability_a"] <= 1.0
    assert 0.0 <= body["elo"]["probability_a"] <= 1.0
    assert body["winner"] in {ids[0], ids[1]}


@needs_artifacts
def test_predict_rejects_identical_competitors():
    payload = load_sport("boxing")
    competitor = payload["interactive"]["entities"][0]["id"]
    response = client.post("/predict", json={"sport": "boxing", "a": competitor, "b": competitor})
    assert response.status_code == 400


@needs_artifacts
def test_competitors_endpoint_matches_the_artefact():
    payload = load_sport("boxing")
    response = client.get("/sports/boxing/competitors")
    assert response.status_code == 200
    assert len(response.json()) == len(payload["interactive"]["entities"])
