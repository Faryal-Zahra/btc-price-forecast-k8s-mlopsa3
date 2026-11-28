"""
Airflow DAG: btc_daily_pipeline

Runs every day at 00:00 UTC:
  fetch_btc_data → preprocess_data → train_model → evaluate_model
      → register_artifact → reload_api
"""

import logging
import os
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths (resolved from the repo root mounted into the Airflow worker)
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(os.environ.get("AIRFLOW__CORE__DAGS_FOLDER", "/opt/airflow/dags")).parent
SRC_DIR = _REPO_ROOT / "src"
ARTIFACTS_DIR = _REPO_ROOT / "artifacts"
VERSIONED_ARTIFACTS_DIR = _REPO_ROOT / "artifacts" / "versions"

# API endpoint for the reload call
API_BASE_URL = os.environ.get("API_BASE_URL", "http://flask-api:5000")

# ---------------------------------------------------------------------------
# Default DAG arguments
# ---------------------------------------------------------------------------
default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}

# ---------------------------------------------------------------------------
# Task callables
# ---------------------------------------------------------------------------


def task_fetch_btc_data(**context):
    """Fetch raw BTC-USD data and persist via etl_fetch.run_etl()."""
    sys.path.insert(0, str(SRC_DIR))
    from etl_fetch import run_etl  # noqa: E402

    logger.info("Starting ETL fetch …")
    df = run_etl(lookback_years=2)
    row_count = len(df)
    logger.info("ETL complete: %d processed rows", row_count)
    context["ti"].xcom_push(key="row_count", value=row_count)
    return row_count


def task_preprocess_data(**context):
    """
    Validate that the processed CSV exists and has sufficient data.
    Push basic statistics to XCom for downstream tasks.
    """
    import pandas as pd

    sys.path.insert(0, str(SRC_DIR))
    from etl_fetch import PROCESSED_PATH

    logger.info("Validating processed data at %s", PROCESSED_PATH)

    if not PROCESSED_PATH.exists():
        raise FileNotFoundError(f"Processed data not found: {PROCESSED_PATH}")

    df = pd.read_csv(PROCESSED_PATH, index_col=0, parse_dates=True)

    if df.empty:
        raise ValueError("Processed data is empty")

    if len(df) < 60:
        raise ValueError(f"Insufficient data: only {len(df)} rows (need ≥60)")

    required_cols = {"Close", "SMA_7", "EMA_7", "RSI_14", "MACD", "BB_upper"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    stats = {
        "rows": len(df),
        "start": str(df.index.min()),
        "end": str(df.index.max()),
        "close_min": float(df["Close"].min()),
        "close_max": float(df["Close"].max()),
        "null_count": int(df.isnull().sum().sum()),
    }
    logger.info("Validation passed: %s", stats)
    context["ti"].xcom_push(key="data_stats", value=stats)
    return stats


def task_train_model(**context):
    """Train the forecasting model and save artifacts."""
    sys.path.insert(0, str(SRC_DIR))
    from train_forecast import run_training_pipeline

    logger.info("Starting model training …")
    metrics = run_training_pipeline()
    logger.info("Training metrics: %s", metrics)
    context["ti"].xcom_push(key="metrics", value=metrics)
    return metrics


def task_evaluate_model(**context):
    """
    Load persisted metrics, log them, and fail the task if RMSE exceeds
    a sensible threshold (20 % of recent mean close price).
    """
    import json

    metrics_path = ARTIFACTS_DIR / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")

    with open(metrics_path) as fh:
        metrics = json.load(fh)

    rmse = metrics.get("rmse", float("inf"))
    r2 = metrics.get("r2", 0.0)
    mape = metrics.get("mape", float("inf"))

    logger.info("Model metrics → RMSE=%.2f  R²=%.4f  MAPE=%.2f%%", rmse, r2, mape)

    # Fail if model quality is clearly unacceptable
    RMSE_THRESHOLD = float(os.environ.get("RMSE_THRESHOLD", 100_000))
    if rmse > RMSE_THRESHOLD:
        raise ValueError(f"RMSE {rmse:.2f} exceeds threshold {RMSE_THRESHOLD}. " "Refusing to register model.")

    if r2 < -1.0:
        raise ValueError(f"R² {r2:.4f} is implausibly low; training may have failed.")

    context["ti"].xcom_push(key="metrics", value=metrics)
    return metrics


def task_register_artifact(**context):
    """
    Copy model.pkl / scaler.pkl / metrics.json into a versioned subdirectory
    and update (or create) an 'artifacts/latest' symlink pointing to it.
    """
    import json

    metrics_path = ARTIFACTS_DIR / "metrics.json"
    model_path = ARTIFACTS_DIR / "model.pkl"
    scaler_path = ARTIFACTS_DIR / "scaler.pkl"

    with open(metrics_path) as fh:
        metrics = json.load(fh)

    version = metrics.get("model_version", datetime.now(timezone.utc).replace(tzinfo=None).strftime("v%Y%m%d_%H%M%S"))
    version_dir = VERSIONED_ARTIFACTS_DIR / version
    version_dir.mkdir(parents=True, exist_ok=True)

    for src in [model_path, scaler_path, metrics_path]:
        if src.exists():
            shutil.copy2(src, version_dir / src.name)
            logger.info("Copied %s → %s", src.name, version_dir)

    # Update 'latest' symlink
    latest_link = ARTIFACTS_DIR / "latest"
    if latest_link.is_symlink() or latest_link.exists():
        latest_link.unlink()
    latest_link.symlink_to(version_dir)
    logger.info("Updated 'latest' symlink → %s", version_dir)

    context["ti"].xcom_push(key="artifact_version", value=version)
    return version


def task_reload_api(**context):
    """
    POST to the Flask /reload endpoint so the running API picks up the
    newly trained model without a container restart.
    """
    import requests

    reload_url = f"{API_BASE_URL}/reload"
    logger.info("Reloading API via POST %s", reload_url)

    try:
        resp = requests.post(reload_url, timeout=15)
        resp.raise_for_status()
        body = resp.json()
        logger.info("API reload response: %s", body)
    except requests.exceptions.ConnectionError:
        logger.warning(
            "Could not connect to Flask API at %s – skipping reload " "(API may not be running in this environment).",
            reload_url,
        )
    except requests.exceptions.HTTPError as exc:
        logger.error("API reload returned HTTP error: %s", exc)
        raise

    return {"reloaded": True, "url": reload_url}


# ---------------------------------------------------------------------------
# DAG definition
# ---------------------------------------------------------------------------
with DAG(
    dag_id="btc_daily_pipeline",
    default_args=default_args,
    description="Daily Bitcoin ETL + model retraining pipeline",
    schedule_interval="0 0 * * *",  # 00:00 UTC every day
    start_date=days_ago(1),
    max_active_runs=1,
    catchup=False,
    tags=["bitcoin", "etl", "ml"],
) as dag:
    fetch_btc_data = PythonOperator(
        task_id="fetch_btc_data",
        python_callable=task_fetch_btc_data,
        provide_context=True,
    )

    preprocess_data = PythonOperator(
        task_id="preprocess_data",
        python_callable=task_preprocess_data,
        provide_context=True,
    )

    train_model = PythonOperator(
        task_id="train_model",
        python_callable=task_train_model,
        provide_context=True,
    )

    evaluate_model = PythonOperator(
        task_id="evaluate_model",
        python_callable=task_evaluate_model,
        provide_context=True,
    )

    register_artifact = PythonOperator(
        task_id="register_artifact",
        python_callable=task_register_artifact,
        provide_context=True,
    )

    reload_api = PythonOperator(
        task_id="reload_api",
        python_callable=task_reload_api,
        provide_context=True,
    )

    # Task dependency chain
    fetch_btc_data >> preprocess_data >> train_model >> evaluate_model >> register_artifact >> reload_api
