"""
Flask REST API for Bitcoin Price Forecasting.
Provides endpoints for health check, predictions, and model metrics.
"""

import json
import time
import logging
import os
import threading
from datetime import datetime, timedelta, timezone

import joblib
from flask import Flask, Blueprint, jsonify, request, current_app

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global model state (protected by a RW lock)
# ---------------------------------------------------------------------------
_model_lock = threading.RLock()
_model = None
_scaler = None
_metrics = {}
_model_loaded = False
_last_loaded = None
_START_TIME = time.time()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_artifact_path(filename: str) -> str:
    base = current_app.config.get("ARTIFACTS_DIR", "artifacts")
    return os.path.join(base, filename)


def load_artifacts(app=None):
    """Load model, scaler and metrics from disk. Thread-safe."""
    global _model, _scaler, _metrics, _model_loaded, _last_loaded

    artifacts_dir = "artifacts"
    if app is not None:
        artifacts_dir = app.config.get("ARTIFACTS_DIR", "artifacts")

    model_path = os.path.join(artifacts_dir, "model.pkl")
    scaler_path = os.path.join(artifacts_dir, "scaler.pkl")
    metrics_path = os.path.join(artifacts_dir, "metrics.json")

    with _model_lock:
        try:
            if os.path.exists(model_path):
                _model = joblib.load(model_path)
                logger.info("Model loaded from %s", model_path)
            else:
                logger.warning("Model file not found at %s", model_path)
                _model = None

            if os.path.exists(scaler_path):
                _scaler = joblib.load(scaler_path)
                logger.info("Scaler loaded from %s", scaler_path)
            else:
                _scaler = None

            if os.path.exists(metrics_path):
                with open(metrics_path, "r") as fh:
                    _metrics = json.load(fh)
                logger.info("Metrics loaded from %s", metrics_path)
            else:
                logger.warning("Metrics file not found at %s", metrics_path)
                _metrics = {}

            _model_loaded = _model is not None
            _last_loaded = datetime.now(timezone.utc).replace(tzinfo=None).isoformat() + "Z"
        except Exception as exc:
            logger.error("Failed to load artifacts: %s", exc)
            _model = None
            _model_loaded = False
            _metrics = {}

    return _model_loaded


def _make_predictions(days: int):
    """
    Generate iterative predictions using the loaded ML model.
    Returns a list of dicts compatible with the /predict response schema.
    """
    with _model_lock:
        model = _model
        scaler = _scaler
        metrics = dict(_metrics)

    if model is None:
        raise RuntimeError("Model is not loaded")

    rmse = metrics.get("rmse", 1000.0)

    # Try to load latest processed data for feature-based iterative forecast
    artifacts_dir = "artifacts"
    processed_csv = os.path.join(os.path.dirname(artifacts_dir), "data", "processed", "btc_processed.csv")

    # Determine repository root (app/ is a subdir; processed data is at repo root)
    repo_root = os.path.dirname(os.path.abspath(__file__))
    # When running from app/ the repo root is one level up
    candidate = os.path.join(repo_root, "..", "data", "processed", "btc_processed.csv")
    if os.path.exists(candidate):
        processed_csv = candidate

    if os.path.exists(processed_csv):
        try:
            import sys

            src_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
            if src_dir not in sys.path:
                sys.path.insert(0, src_dir)
            from train_forecast import build_lag_features, forecast_next_n_days
            import pandas as pd

            df = pd.read_csv(processed_csv, index_col=0, parse_dates=True)
            df = build_lag_features(df)
            predictions = forecast_next_n_days(model, df, n_days=days, rmse=rmse, scaler=scaler)
            return predictions
        except Exception as exc:
            logger.warning("Feature-based forecast failed (%s); using price-walk fallback", exc)

    # Fallback: simple price walk using last_price from metrics
    last_price = metrics.get("last_price", 50000.0)
    predictions = []
    current_price = float(last_price)
    base_date = datetime.now(timezone.utc).replace(tzinfo=None).date()

    for i in range(days):
        forecast_date = base_date + timedelta(days=i + 1)
        predicted_close = current_price  # flat forecast as last resort
        half_ci = rmse * 1.96
        predictions.append(
            {
                "date": forecast_date.strftime("%Y-%m-%d"),
                "predicted_close": round(float(predicted_close), 2),
                "lower_bound": round(float(predicted_close - half_ci), 2),
                "upper_bound": round(float(predicted_close + half_ci), 2),
            }
        )

    return predictions


# ---------------------------------------------------------------------------
# Blueprint
# ---------------------------------------------------------------------------
api_bp = Blueprint("api", __name__)


@api_bp.route("/health", methods=["GET"])
def health():
    """Health-check endpoint."""
    return (
        jsonify(
            {
                "status": "healthy",
                "model_loaded": _model_loaded,
                "model_version": _metrics.get("model_version", "unknown"),
                "uptime_seconds": round(time.time() - _START_TIME, 2),
                "timestamp": datetime.now(timezone.utc).replace(tzinfo=None).isoformat() + "Z",
            }
        ),
        200,
    )


@api_bp.route("/predict", methods=["POST"])
def predict():
    """Generate a Bitcoin price forecast."""
    if not _model_loaded:
        return jsonify({"error": "Model not loaded", "model_loaded": False}), 503

    # ---- parse + validate request body ------------------------------------
    body = request.get_json(silent=True) or {}

    days = body.get("forecast_days", body.get("days", 7))

    # Type check
    if not isinstance(days, int) or isinstance(days, bool):
        return (
            jsonify({"error": "'days' must be an integer", "field": "days"}),
            400,
        )

    # Range check
    if days < 1 or days > 30:
        return (
            jsonify(
                {
                    "error": "'days' must be between 1 and 30",
                    "field": "days",
                    "received": days,
                }
            ),
            400,
        )

    try:
        predictions = _make_predictions(days)
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception as exc:
        logger.exception("Prediction failed")
        return jsonify({"error": "Internal prediction error", "detail": str(exc)}), 500

    model_version = _metrics.get("model_version", "unknown")
    return (
        jsonify(
            {
                "predictions": predictions,
                "model_version": model_version,
                "generated_at": datetime.now(timezone.utc).replace(tzinfo=None).isoformat() + "Z",
            }
        ),
        200,
    )


@api_bp.route("/metrics", methods=["GET"])
def metrics():
    """Return model evaluation metrics."""
    if not _metrics:
        return jsonify({"error": "Metrics not available"}), 404

    with _model_lock:
        m = dict(_metrics)

    return (
        jsonify(
            {
                "mae": m.get("mae", 0.0),
                "rmse": m.get("rmse", 0.0),
                "r2": m.get("r2", 0.0),
                "mape": m.get("mape", 0.0),
                "training_samples": m.get("training_samples", 0),
                "last_trained": m.get("last_trained", ""),
                "model_version": m.get("model_version", "unknown"),
            }
        ),
        200,
    )


@api_bp.route("/reload", methods=["POST"])
def reload_model():
    """Thread-safe model reload from disk."""
    logger.info("Reload requested via API")
    success = load_artifacts(current_app._get_current_object())
    if success:
        return jsonify({"status": "reloaded", "model_loaded": True}), 200
    return jsonify({"status": "reload_failed", "model_loaded": False}), 500


# ---------------------------------------------------------------------------
# 404 / 500 handlers (registered on the app, not blueprint)
# ---------------------------------------------------------------------------


def register_error_handlers(app: Flask):
    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"error": "Not found", "path": request.path}), 404

    @app.errorhandler(405)
    def method_not_allowed(e):
        return jsonify({"error": "Method not allowed"}), 405

    @app.errorhandler(500)
    def internal_error(e):
        logger.exception("Unhandled server error")
        return jsonify({"error": "Internal server error"}), 500


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------


def create_app(config: dict | None = None) -> Flask:
    """Application factory."""
    app = Flask(__name__)

    # Defaults
    app.config["ARTIFACTS_DIR"] = os.environ.get("ARTIFACTS_DIR", "artifacts")
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-secret-key")
    app.config["MAX_FORECAST_DAYS"] = int(os.environ.get("MAX_FORECAST_DAYS", 30))

    if config:
        app.config.update(config)

    # Register blueprint
    app.register_blueprint(api_bp)

    # Register error handlers
    register_error_handlers(app)

    # Eagerly load artifacts (non-fatal if missing)
    with app.app_context():
        load_artifacts(app)

    logger.info(
        "Application created. model_loaded=%s artifacts_dir=%s",
        _model_loaded,
        app.config["ARTIFACTS_DIR"],
    )
    return app


# ---------------------------------------------------------------------------
# Entrypoint (development only – production uses gunicorn)
# ---------------------------------------------------------------------------
app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
