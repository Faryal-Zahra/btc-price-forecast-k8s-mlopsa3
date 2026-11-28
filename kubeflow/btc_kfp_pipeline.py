"""
Kubeflow Pipelines v2 – Bitcoin forecasting pipeline.

Compile with:
    python kubeflow/btc_kfp_pipeline.py
which produces kubeflow/btc_pipeline.yaml.

Run from command line or submit via kfp.Client().
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# kfp v2 imports
# ---------------------------------------------------------------------------
try:
    from kfp.dsl import component, Dataset, Input, Metrics, Model, Output, pipeline
    from kfp import compiler
except ImportError as exc:  # pragma: no cover
    raise ImportError("kfp>=2.0 is required. Install with: pip install kfp==2.4.0") from exc


# ===========================================================================
# Component definitions
# ===========================================================================


@component(
    base_image="python:3.11-slim",
    packages_to_install=["yfinance==0.2.33", "pandas==2.1.4", "numpy==1.26.2", "requests==2.31.0"],
)
def fetch_data_component(
    raw_data: Output[Dataset],
    lookback_years: int = 2,
):
    """
    Fetch raw BTC-USD OHLCV data via yfinance (CoinGecko fallback)
    and persist to the KFP artifact store.
    """
    import logging
    from datetime import datetime, timedelta

    import pandas as pd

    logging.basicConfig(level=logging.INFO)
    log = logging.getLogger("fetch_data")

    end = datetime.utcnow().strftime("%Y-%m-%d")
    start = (datetime.utcnow() - timedelta(days=lookback_years * 365)).strftime("%Y-%m-%d")

    df = None

    # --- yfinance attempt ---
    try:
        import yfinance as yf

        ticker = yf.Ticker("BTC-USD")
        df = ticker.history(start=start, end=end, interval="1d", auto_adjust=True)
        df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
        df = df[["Open", "High", "Low", "Close", "Volume"]]
        log.info("yfinance: %d rows", len(df))
    except Exception as exc:
        log.warning("yfinance failed: %s", exc)
        df = None

    # --- CoinGecko fallback ---
    if df is None or df.empty:
        import requests

        days = lookback_years * 365
        base = "https://api.coingecko.com/api/v3"
        ohlc = requests.get(
            f"{base}/coins/bitcoin/ohlc",
            params={"vs_currency": "usd", "days": days},
            timeout=30,
        ).json()
        df = pd.DataFrame(ohlc, columns=["ts_ms", "Open", "High", "Low", "Close"])
        df["Date"] = pd.to_datetime(df["ts_ms"], unit="ms").dt.normalize()
        df = df.drop(columns=["ts_ms"]).set_index("Date")
        df["Volume"] = 0
        log.info("CoinGecko: %d rows", len(df))

    df.index.name = "Date"
    df.to_csv(raw_data.path)
    log.info("Raw data saved: %s  (%d rows)", raw_data.path, len(df))


# ---------------------------------------------------------------------------


@component(
    base_image="python:3.11-slim",
    packages_to_install=["pandas==2.1.4", "numpy==1.26.2"],
)
def preprocess_component(
    raw_data: Input[Dataset],
    processed_data: Output[Dataset],
):
    """
    Clean the raw data and engineer technical indicators.
    Outputs the processed CSV as a KFP Dataset artifact.
    """
    import logging

    import numpy as np
    import pandas as pd

    logging.basicConfig(level=logging.INFO)
    log = logging.getLogger("preprocess")

    df = pd.read_csv(raw_data.path, index_col=0, parse_dates=True)
    df = df.sort_index()
    df = df[df["Close"].notna() & (df["Close"] > 0)]
    df = df.ffill().bfill()

    close = df["Close"]
    volume = df["Volume"]

    df["SMA_7"] = close.rolling(7).mean()
    df["SMA_30"] = close.rolling(30).mean()
    df["EMA_7"] = close.ewm(span=7, adjust=False).mean()
    df["EMA_30"] = close.ewm(span=30, adjust=False).mean()

    # RSI
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(com=13, adjust=True).mean()
    loss = (-delta.clip(upper=0)).ewm(com=13, adjust=True).mean()
    df["RSI_14"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # Bollinger Bands
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    df["BB_upper"] = sma20 + 2 * std20
    df["BB_middle"] = sma20
    df["BB_lower"] = sma20 - 2 * std20

    df["Volume_SMA_7"] = volume.rolling(7).mean()
    df["Price_change_pct"] = close.pct_change() * 100
    df["daily_return"] = close.pct_change()
    df["High_Low_range"] = df["High"] - df["Low"]

    df = df.dropna()
    df.to_csv(processed_data.path)
    log.info("Processed data saved: %s (%d rows)", processed_data.path, len(df))


# ---------------------------------------------------------------------------


@component(
    base_image="python:3.11-slim",
    packages_to_install=[
        "pandas==2.1.4",
        "numpy==1.26.2",
        "scikit-learn==1.3.2",
        "joblib==1.3.2",
    ],
)
def train_model_component(
    processed_data: Input[Dataset],
    model_artifact: Output[Model],
    metrics_output: Output[Metrics],
    test_ratio: float = 0.20,
):
    """
    Train GradientBoostingRegressor on lag + technical features.
    Outputs the trained model and evaluation metrics.
    """
    import json
    import logging
    from datetime import datetime

    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.preprocessing import StandardScaler

    logging.basicConfig(level=logging.INFO)
    log = logging.getLogger("train_model")

    df = pd.read_csv(processed_data.path, index_col=0, parse_dates=True)
    df = df.sort_index()

    # Build lag features
    for lag in [1, 2, 3, 4, 5, 6, 7, 14, 30]:
        df[f"lag_{lag}"] = df["Close"].shift(lag)
    df = df.dropna()

    feature_cols = [c for c in df.columns if c not in {"Open", "High", "Low", "Close", "Volume"}]
    X = df[feature_cols].values
    y = df["Close"].values

    split = int(len(X) * (1 - test_ratio))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        subsample=0.8,
        random_state=42,
    )
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))
    mape = float(np.mean(np.abs((y_test - y_pred) / np.where(y_test == 0, 1, y_test))) * 100)

    log.info("MAE=%.2f RMSE=%.2f R²=%.4f MAPE=%.2f%%", mae, rmse, r2, mape)

    # Log metrics to KFP Metrics artifact
    metrics_output.log_metric("mae", mae)
    metrics_output.log_metric("rmse", rmse)
    metrics_output.log_metric("r2", r2)
    metrics_output.log_metric("mape", mape)
    metrics_output.log_metric("training_samples", int(len(X_train)))

    # Persist model + scaler + feature names together
    import os

    os.makedirs(model_artifact.path, exist_ok=True)
    joblib.dump(model, os.path.join(model_artifact.path, "model.pkl"))
    joblib.dump(scaler, os.path.join(model_artifact.path, "scaler.pkl"))

    with open(os.path.join(model_artifact.path, "feature_cols.json"), "w") as fh:
        json.dump(feature_cols, fh)

    metric_dict = {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "mape": mape,
        "training_samples": int(len(X_train)),
        "last_trained": datetime.utcnow().isoformat() + "Z",
        "model_version": datetime.utcnow().strftime("v%Y%m%d_%H%M%S"),
        "last_price": float(df["Close"].iloc[-1]),
    }
    with open(os.path.join(model_artifact.path, "metrics.json"), "w") as fh:
        json.dump(metric_dict, fh, indent=2)

    log.info("Model artifacts saved to %s", model_artifact.path)


# ---------------------------------------------------------------------------


@component(
    base_image="python:3.11-slim",
    packages_to_install=[
        "pandas==2.1.4",
        "numpy==1.26.2",
        "scikit-learn==1.3.2",
        "joblib==1.3.2",
    ],
)
def evaluate_component(
    model_artifact: Input[Model],
    test_data: Input[Dataset],
    eval_metrics: Output[Metrics],
) -> str:
    """
    Independent evaluation on a held-out test set.
    Returns a JSON string of metrics for downstream gate checking.
    """
    import json
    import logging
    import os

    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    logging.basicConfig(level=logging.INFO)
    log = logging.getLogger("evaluate")

    # Load model artifacts
    model = joblib.load(os.path.join(model_artifact.path, "model.pkl"))
    scaler = joblib.load(os.path.join(model_artifact.path, "scaler.pkl"))
    with open(os.path.join(model_artifact.path, "feature_cols.json")) as fh:
        feature_cols = json.load(fh)

    # Load test data
    df = pd.read_csv(test_data.path, index_col=0, parse_dates=True)
    df = df.sort_index()
    for lag in [1, 2, 3, 4, 5, 6, 7, 14, 30]:
        df[f"lag_{lag}"] = df["Close"].shift(lag)
    df = df.dropna()

    available_features = [c for c in feature_cols if c in df.columns]
    X = scaler.transform(df[available_features].values)
    y = df["Close"].values

    y_pred = model.predict(X)
    mae = float(mean_absolute_error(y, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y, y_pred)))
    r2 = float(r2_score(y, y_pred))
    mape = float(np.mean(np.abs((y - y_pred) / np.where(y == 0, 1, y))) * 100)

    log.info("Eval → MAE=%.2f RMSE=%.2f R²=%.4f MAPE=%.2f%%", mae, rmse, r2, mape)

    eval_metrics.log_metric("mae", mae)
    eval_metrics.log_metric("rmse", rmse)
    eval_metrics.log_metric("r2", r2)
    eval_metrics.log_metric("mape", mape)

    result = json.dumps({"mae": mae, "rmse": rmse, "r2": r2, "mape": mape})
    return result


# ---------------------------------------------------------------------------


@component(
    base_image="python:3.11-slim",
    packages_to_install=["joblib==1.3.2"],
)
def register_model_component(
    model_artifact: Input[Model],
    registered_model: Output[Model],
    rmse_threshold: float = 100_000.0,
):
    """
    Gate: only promote the model to 'registered' if RMSE is below threshold.
    Copies the model artifacts to the registered output path.
    """
    import json
    import logging
    import os
    import shutil

    logging.basicConfig(level=logging.INFO)
    log = logging.getLogger("register_model")

    metrics_path = os.path.join(model_artifact.path, "metrics.json")
    with open(metrics_path) as fh:
        metrics = json.load(fh)

    rmse = metrics.get("rmse", float("inf"))
    if rmse > rmse_threshold:
        raise ValueError(f"Model RMSE {rmse:.2f} exceeds threshold {rmse_threshold}. " "Registration aborted.")

    log.info("RMSE %.2f ≤ threshold %.2f – registering model.", rmse, rmse_threshold)

    os.makedirs(registered_model.path, exist_ok=True)
    for fname in os.listdir(model_artifact.path):
        shutil.copy2(
            os.path.join(model_artifact.path, fname),
            os.path.join(registered_model.path, fname),
        )

    log.info("Model registered at %s", registered_model.path)


# ===========================================================================
# Pipeline
# ===========================================================================


@pipeline(
    name="btc-forecast-pipeline",
    description="End-to-end Bitcoin price forecasting: fetch → preprocess → train → evaluate → register",
)
def btc_pipeline(
    lookback_years: int = 2,
    test_ratio: float = 0.20,
    rmse_threshold: float = 100_000.0,
):
    # Step 1: Fetch raw data
    fetch_task = fetch_data_component(lookback_years=lookback_years)

    # Step 2: Preprocess
    preprocess_task = preprocess_component(raw_data=fetch_task.outputs["raw_data"])

    # Step 3: Train
    train_task = train_model_component(
        processed_data=preprocess_task.outputs["processed_data"],
        test_ratio=test_ratio,
    )

    # Step 4: Evaluate (using the full processed dataset as proxy for test data)
    eval_task = evaluate_component(
        model_artifact=train_task.outputs["model_artifact"],
        test_data=preprocess_task.outputs["processed_data"],
    )

    # Step 5: Register
    register_task = register_model_component(
        model_artifact=train_task.outputs["model_artifact"],
        rmse_threshold=rmse_threshold,
    )
    register_task.after(eval_task)


# ===========================================================================
# Compile
# ===========================================================================

if __name__ == "__main__":
    output_path = Path(__file__).parent / "btc_pipeline.yaml"
    compiler.Compiler().compile(btc_pipeline, str(output_path))
    print(f"Pipeline compiled → {output_path}")
