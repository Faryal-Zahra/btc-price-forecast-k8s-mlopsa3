"""
pytest tests for the Bitcoin Forecast Flask API.

Tests are fully self-contained: model loading is mocked so the test suite
runs without actual model files on disk.
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Ensure the app package is importable from the repo root.
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "app"))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mock_model():
    """Minimal sklearn-compatible mock model."""
    model = MagicMock()
    # Return a plausible BTC price for any input
    model.predict.return_value = [50_000.0]
    return model


@pytest.fixture(scope="module")
def mock_metrics():
    return {
        "mae": 1200.50,
        "rmse": 1800.75,
        "r2": 0.92,
        "mape": 2.4,
        "training_samples": 480,
        "last_trained": "2024-01-01T00:00:00Z",
        "model_version": "v20240101_120000",
        "last_price": 50_000.0,
    }


@pytest.fixture(scope="module")
def app(mock_model, mock_metrics):
    """
    Create a Flask test application with mocked artifacts so no files
    need to exist on disk.
    """
    import app as app_module

    # Patch the global state inside the app module before create_app
    with patch.object(app_module, "_model", mock_model), \
         patch.object(app_module, "_model_loaded", True), \
         patch.object(app_module, "_metrics", mock_metrics), \
         patch.object(app_module, "load_artifacts", return_value=True):

        flask_app = app_module.create_app(
            config={"TESTING": True, "ARTIFACTS_DIR": "/tmp/test_artifacts"}
        )
        flask_app.config["TESTING"] = True

    # Patch the module-level globals so requests see them
    app_module._model = mock_model
    app_module._model_loaded = True
    app_module._metrics = mock_metrics

    yield flask_app

    # Teardown: reset module globals to avoid bleed between test sessions
    app_module._model = None
    app_module._model_loaded = False
    app_module._metrics = {}


@pytest.fixture(scope="module")
def client(app):
    return app.test_client()


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _post_json(client, url, body=None):
    return client.post(
        url,
        data=json.dumps(body) if body is not None else None,
        content_type="application/json",
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_health_endpoint_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_endpoint_fields(self, client):
        resp = client.get("/health")
        data = resp.get_json()
        assert "status" in data
        assert "model_loaded" in data
        assert "timestamp" in data

    def test_health_status_value(self, client):
        resp = client.get("/health")
        data = resp.get_json()
        assert data["status"] == "healthy"

    def test_health_model_loaded_true(self, client):
        resp = client.get("/health")
        data = resp.get_json()
        assert data["model_loaded"] is True


class TestPredictEndpoint:
    def test_predict_default(self, client):
        """POST /predict with no body → 7 predictions."""
        resp = _post_json(client, "/predict")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "predictions" in data
        assert len(data["predictions"]) == 7

    def test_predict_default_structure(self, client):
        resp = _post_json(client, "/predict")
        pred = resp.get_json()["predictions"][0]
        assert "date" in pred
        assert "predicted_close" in pred
        assert "lower_bound" in pred
        assert "upper_bound" in pred

    def test_predict_custom_days(self, client):
        """POST /predict with {"days": 3} → 3 predictions."""
        resp = _post_json(client, "/predict", {"days": 3})
        assert resp.status_code == 200
        data = resp.get_json()
        assert len(data["predictions"]) == 3

    def test_predict_max_days(self, client):
        """POST /predict with {"days": 30} → 30 predictions."""
        resp = _post_json(client, "/predict", {"days": 30})
        assert resp.status_code == 200
        assert len(resp.get_json()["predictions"]) == 30

    def test_predict_invalid_days_too_high(self, client):
        """POST /predict with {"days": 50} → 400."""
        resp = _post_json(client, "/predict", {"days": 50})
        assert resp.status_code == 400

    def test_predict_invalid_days_zero(self, client):
        """POST /predict with {"days": 0} → 400."""
        resp = _post_json(client, "/predict", {"days": 0})
        assert resp.status_code == 400

    def test_predict_invalid_days_negative(self, client):
        """POST /predict with {"days": -1} → 400."""
        resp = _post_json(client, "/predict", {"days": -1})
        assert resp.status_code == 400

    def test_predict_invalid_type(self, client):
        """POST /predict with {"days": "abc"} → 400."""
        resp = _post_json(client, "/predict", {"days": "abc"})
        assert resp.status_code == 400

    def test_predict_invalid_float(self, client):
        """POST /predict with {"days": 3.5} → 400 (must be int)."""
        resp = _post_json(client, "/predict", {"days": 3.5})
        assert resp.status_code == 400

    def test_predict_response_has_model_version(self, client):
        resp = _post_json(client, "/predict")
        data = resp.get_json()
        assert "model_version" in data

    def test_predict_response_has_generated_at(self, client):
        resp = _post_json(client, "/predict")
        data = resp.get_json()
        assert "generated_at" in data

    def test_predict_date_format(self, client):
        resp = _post_json(client, "/predict", {"days": 1})
        pred = resp.get_json()["predictions"][0]
        # Should parse as a valid date
        datetime.strptime(pred["date"], "%Y-%m-%d")

    def test_predict_bounds_ordering(self, client):
        resp = _post_json(client, "/predict", {"days": 1})
        pred = resp.get_json()["predictions"][0]
        assert pred["lower_bound"] <= pred["predicted_close"] <= pred["upper_bound"]


class TestMetricsEndpoint:
    def test_metrics_endpoint_returns_200(self, client):
        resp = client.get("/metrics")
        assert resp.status_code == 200

    def test_metrics_fields(self, client):
        resp = client.get("/metrics")
        data = resp.get_json()
        for field in ["mae", "rmse", "r2", "mape", "training_samples", "last_trained", "model_version"]:
            assert field in data, f"Missing field: {field}"

    def test_metrics_values_are_numeric(self, client):
        resp = client.get("/metrics")
        data = resp.get_json()
        for field in ["mae", "rmse", "r2", "mape"]:
            assert isinstance(data[field], (int, float))

    def test_metrics_training_samples_positive(self, client):
        resp = client.get("/metrics")
        data = resp.get_json()
        assert data["training_samples"] > 0


class TestErrorHandlers:
    def test_404(self, client):
        """GET /nonexistent → 404."""
        resp = client.get("/nonexistent")
        assert resp.status_code == 404

    def test_404_returns_json(self, client):
        resp = client.get("/nonexistent")
        data = resp.get_json()
        assert "error" in data

    def test_method_not_allowed(self, client):
        """DELETE /health → 405."""
        resp = client.delete("/health")
        assert resp.status_code == 405


class TestModelNotLoaded:
    """Test behaviour when the model is NOT loaded."""

    @pytest.fixture
    def unloaded_client(self):
        import app as app_module

        saved_model = app_module._model
        saved_loaded = app_module._model_loaded

        app_module._model = None
        app_module._model_loaded = False

        flask_app = app_module.create_app(
            config={"TESTING": True, "ARTIFACTS_DIR": "/tmp/no_model"}
        )
        flask_app.config["TESTING"] = True

        # Keep globals unloaded
        app_module._model = None
        app_module._model_loaded = False

        with flask_app.test_client() as c:
            yield c

        # Restore
        app_module._model = saved_model
        app_module._model_loaded = saved_loaded

    def test_health_model_loaded_false(self, unloaded_client):
        resp = unloaded_client.get("/health")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["model_loaded"] is False

    def test_predict_without_model_returns_error(self, unloaded_client):
        resp = _post_json(unloaded_client, "/predict")
        # Should return 503 (service unavailable) or similar error code
        assert resp.status_code in (503, 500)
