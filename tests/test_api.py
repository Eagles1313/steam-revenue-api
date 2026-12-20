"""Tests for the API: normal inputs, edge cases, invalid inputs and security.

Run from the project root:  pytest -v
"""

import time

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.features import INPUT_FEATURES
from app.main import app, service
from app.schemas import EXAMPLE_GAME
from train import load_data, split


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # "with" runs the startup step that loads the model
        yield c


def game(**changes):
    """The example game with some fields changed."""
    g = dict(EXAMPLE_GAME)
    g.update(changes)
    return g


# ---------------------------------------------------------------- normal use
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_model_info(client):
    info = client.get("/model-info").json()
    assert len(info["input_features"]) == 13
    assert info["best_alpha"] == 10.0


def test_predict_valid(client):
    r = client.post("/predict", json=EXAMPLE_GAME)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_revenue_usd_millions"] > 0
    low, high = body["typical_range"]["low_usd_millions"], body["typical_range"]["high_usd_millions"]
    assert low < body["predicted_revenue_usd_millions"] < high
    assert body["warnings"] == []


def test_api_matches_saved_model(client):
    """The API should give exactly what the A1 model gives offline."""
    model = joblib.load("models/steam_revenue_ridge_model.pkl")
    X = pd.DataFrame([EXAMPLE_GAME], columns=INPUT_FEATURES)
    X[["is_indie", "has_multiplayer", "early_access", "controller_support"]] = X[
        ["is_indie", "has_multiplayer", "early_access", "controller_support"]].astype(int)
    offline = float(np.exp(model.predict(X)[0]))
    api = client.post("/predict", json=EXAMPLE_GAME).json()["predicted_revenue_usd_millions"]
    assert api == pytest.approx(offline, rel=1e-4)


def test_model_reproduces_assignment1_test_score():
    """Accuracy check: the deployed model scores the same on the A1 test set (RMSE 0.678, R2 0.835)."""
    _, X_test, _, y_test = split(load_data())
    model = joblib.load("models/steam_revenue_ridge_model.pkl")
    pred = model.predict(X_test)
    rmse = float(np.sqrt(np.mean((pred - y_test) ** 2)))
    assert rmse == pytest.approx(0.678, abs=0.002)


def test_batch(client):
    r = client.post("/predict/batch", json={"games": [EXAMPLE_GAME, game(genre="Puzzle", price_usd=4.99)]})
    assert r.status_code == 200
    assert r.json()["count"] == 2


def test_higher_score_and_wishlists_mean_more_revenue(client):
    """Sanity check on direction: matches the A1 explainability results."""
    base = client.post("/predict", json=EXAMPLE_GAME).json()["predicted_revenue_usd_millions"]
    better = client.post("/predict", json=game(metacritic_score=92, wishlists_k=200)).json()["predicted_revenue_usd_millions"]
    assert better > base


# ---------------------------------------------------------------- edge cases (valid but unusual)
def test_genre_is_case_insensitive(client):
    assert client.post("/predict", json=game(genre="  survival ")).status_code == 200


def test_booleans_accept_0_and_1(client):
    assert client.post("/predict", json=game(is_indie=1, early_access=0)).status_code == 200


def test_free_to_play(client):
    assert client.post("/predict", json=game(price_usd=0)).status_code == 200


def test_zero_wishlists_and_views(client):
    """log1p and the clip on views_per_wishlist mean zeros don't break anything."""
    r = client.post("/predict", json=game(wishlists_k=0, trailer_views_k=0))
    assert r.status_code == 200
    assert np.isfinite(r.json()["predicted_revenue_usd_millions"])


def test_extreme_values_give_warning_not_crash(client):
    r = client.post("/predict", json=game(wishlists_k=50_000, trailer_views_k=5_000_000, team_size=4000))
    assert r.status_code == 200
    warnings = r.json()["warnings"]
    assert len(warnings) == 3 and "extrapolation" in warnings[0]


def test_numbers_sent_as_strings_are_accepted(client):
    assert client.post("/predict", json=game(metacritic_score="78", price_usd="19.99")).status_code == 200


# ---------------------------------------------------------------- invalid inputs
@pytest.mark.parametrize("field, value", [
    ("metacritic_score", 101), ("metacritic_score", -1), ("price_usd", -5), ("team_size", 0),
    ("file_size_gb", 0), ("release_year", 1990), ("wishlists_k", -10), ("languages_supported", 0),
])
def test_out_of_range_values_rejected(client, field, value):
    r = client.post("/predict", json=game(**{field: value}))
    assert r.status_code == 422
    assert r.json()["details"][0]["field"] == field


@pytest.mark.parametrize("field, value", [
    ("metacritic_score", "great"), ("team_size", 8.5), ("is_indie", "maybe"), ("price_usd", None), ("genre", 5),
])
def test_wrong_types_rejected(client, field, value):
    r = client.post("/predict", json=game(**{field: value}))
    assert r.status_code == 422
    assert r.json()["error"] == "invalid_input"


def test_unknown_genre_lists_allowed_values(client):
    r = client.post("/predict", json=game(genre="MOBA"))
    assert r.status_code == 422
    assert "Allowed" in r.json()["details"][0]["problem"]


def test_missing_field(client):
    g = game()
    g.pop("wishlists_k")
    r = client.post("/predict", json=g)
    assert r.status_code == 422
    assert r.json()["details"][0] == {"field": "wishlists_k", "problem": "Field required", "input": None}


def test_extra_field_rejected(client):
    assert client.post("/predict", json=game(favourite_colour="blue")).status_code == 422


def test_post_launch_field_rejected_with_explanation(client):
    r = client.post("/predict", json=game(steam_positive_pct=92))
    assert r.status_code == 422
    assert "only known after launch" in r.json()["details"][0]["problem"]


def test_empty_body(client):
    assert client.post("/predict", json={}).status_code == 422


def test_malformed_json(client):
    r = client.post("/predict", content="{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert "valid JSON" in r.json()["details"][0]["problem"]


def test_batch_limits(client):
    assert client.post("/predict/batch", json={"games": []}).status_code == 422
    assert client.post("/predict/batch", json={"games": [EXAMPLE_GAME] * 101}).status_code == 422


def test_batch_reports_which_game_is_wrong(client):
    r = client.post("/predict/batch", json={"games": [EXAMPLE_GAME, game(price_usd=-1)]})
    assert r.status_code == 422
    assert r.json()["details"][0]["field"] == "games.1.price_usd"


def test_wrong_method_and_unknown_route(client):
    assert client.get("/predict").json()["error"] == "method_not_allowed"
    assert client.get("/does-not-exist").json()["error"] == "not_found"


# ---------------------------------------------------------------- security and robustness
def test_api_key_enforced_when_set(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "test-secret")
    assert client.post("/predict", json=EXAMPLE_GAME).status_code == 401
    assert client.post("/predict", json=EXAMPLE_GAME, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/predict", json=EXAMPLE_GAME, headers={"X-API-Key": "test-secret"}).status_code == 200
    assert client.get("/health").status_code == 200  # health stays open for the cloud health check


def test_model_unavailable_returns_503(client, monkeypatch):
    monkeypatch.setattr(service, "model", None)
    monkeypatch.setattr(service, "load_error", "simulated failure")
    r = client.post("/predict", json=EXAMPLE_GAME)
    assert r.status_code == 503
    assert r.json()["error"] == "model_unavailable"
    assert client.get("/health").json()["status"] == "degraded"


def test_response_time(client):
    """Performance: a single prediction should take well under 200 ms on average."""
    client.post("/predict", json=EXAMPLE_GAME)  # warm-up
    start = time.perf_counter()
    for _ in range(50):
        client.post("/predict", json=EXAMPLE_GAME)
    avg_ms = (time.perf_counter() - start) / 50 * 1000
    assert avg_ms < 200
