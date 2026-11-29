"""
Bitcoin price forecast model training script.

Loads processed BTC-USD data, engineers lag features, trains a
GradientBoostingRegressor, evaluates it and persists model + metrics.
Also exposes forecast_next_n_days() for iterative multi-step forecasting.
"""

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = _REPO_ROOT / "data" / "processed" / "btc_processed.csv"
ARTIFACTS_DIR = _REPO_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
SCALER_PATH = ARTIFACTS_DIR / "scaler.pkl"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

# ---------------------------------------------------------------------------
# Feature configuration
# ---------------------------------------------------------------------------
LAG_DAYS = [1, 2, 3, 4, 5, 6, 7, 14, 30]
RECENT_ROWS = 60

FEATURE_COLS = [
    "SMA_7",
    "SMA_30",
    "EMA_7",
    "EMA_30",
    "RSI_14",
    "MACD",
    "MACD_signal",
    "BB_upper",
    "BB_middle",
    "BB_lower",
    "Volume_SMA_7",
    "Price_change_pct",
    "High_Low_range",
    "daily_return",
]

TARGET_COL = "Close"


# ---------------------------------------------------------------------------
# 1. Data loading
# ---------------------------------------------------------------------------


def load_processed_data(path: Path = PROCESSED_PATH) -> pd.DataFrame:
    """Load the processed BTC CSV produced by etl_fetch.py."""
    logger.info("Loading processed data from %s", path)
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df = df.sort_index()
    logger.info("Loaded %d rows, %d columns", len(df), len(df.columns))
    return df


# ---------------------------------------------------------------------------
# 2. Feature engineering (lag features)
# ---------------------------------------------------------------------------


def build_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add lag features for the Close price.
    lag_N = Close price N days ago.
    """
    df = df.copy()
    for lag in LAG_DAYS:
        df[f"lag_{lag}"] = df[TARGET_COL].shift(lag)
    df = df.dropna()
    logger.info("After lag features: %d rows", len(df))
    return df


def get_feature_names(df: pd.DataFrame) -> List[str]:
    """Return ordered list of feature column names."""
    lag_cols = [f"lag_{n}" for n in LAG_DAYS]
    available_base = [c for c in FEATURE_COLS if c in df.columns]
    return available_base + lag_cols


# ---------------------------------------------------------------------------
# 3. Train / test split
# ---------------------------------------------------------------------------


def train_test_split_ts(df: pd.DataFrame, test_ratio: float = 0.20) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split – no shuffling."""
    split_idx = int(len(df) * (1 - test_ratio))
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]
    logger.info("Split: %d train / %d test", len(train), len(test))
    return train, test


# ---------------------------------------------------------------------------
# 4. Model training
# ---------------------------------------------------------------------------


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> GradientBoostingRegressor:
    """Fit a GradientBoostingRegressor."""
    model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        subsample=0.8,
        loss="squared_error",
        random_state=42,
    )
    logger.info("Training GradientBoostingRegressor …")
    model.fit(X_train, y_train)
    logger.info("Training complete.")
    return model


# ---------------------------------------------------------------------------
# 5. Evaluation metrics
# ---------------------------------------------------------------------------


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error (excludes zeros in denominator)."""
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def evaluate_model(
    model: GradientBoostingRegressor,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scaler: Optional[StandardScaler] = None,
) -> Dict[str, float]:
    """Return MAE, RMSE, R2 and MAPE on the test set."""
    y_pred = model.predict(X_test)

    # Inverse-transform if scaler was applied to target
    if scaler is not None:
        # scaler was fit on features only; target was not scaled here
        pass

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))
    mape = _mape(y_test, y_pred)

    metrics = {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape}
    logger.info("Evaluation → MAE=%.2f RMSE=%.2f R²=%.4f MAPE=%.2f%%", mae, rmse, r2, mape)
    return metrics


# ---------------------------------------------------------------------------
# 6. Persistence
# ---------------------------------------------------------------------------


def save_artifacts(
    model: GradientBoostingRegressor,
    scaler: StandardScaler,
    metrics: Dict,
    last_price: float,
    training_samples: int,
) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)
    logger.info("Model saved to %s", MODEL_PATH)

    joblib.dump(scaler, SCALER_PATH)
    logger.info("Scaler saved to %s", SCALER_PATH)

    metrics["training_samples"] = training_samples
    metrics["last_trained"] = datetime.now(timezone.utc).replace(tzinfo=None).isoformat() + "Z"
    metrics["model_version"] = datetime.now(timezone.utc).replace(tzinfo=None).strftime("v%Y%m%d_%H%M%S")
    metrics["last_price"] = last_price

    with open(METRICS_PATH, "w") as fh:
        json.dump(metrics, fh, indent=2)
    logger.info("Metrics saved to %s", METRICS_PATH)


# ---------------------------------------------------------------------------
# 7. Forecasting
# ---------------------------------------------------------------------------


def forecast_next_n_days(
    model: GradientBoostingRegressor,
    df: pd.DataFrame,
    n_days: int = 7,
    rmse: float = 1000.0,
    scaler: Optional[StandardScaler] = None,
) -> List[Dict]:
    """
    Iteratively predict the next *n_days* closing prices.

    Strategy
    --------
    - Start from the last row of *df* (which already has lag features).
    - At each step, build a feature row, optionally scale it, predict,
      then append the prediction to the rolling history so the next step
      can build its lags correctly.

    Returns
    -------
    List of dicts: {date, predicted_close, lower_bound, upper_bound}
    """
    feature_names = get_feature_names(df)

    # Keep a mutable copy of the tail we need for lag computation
    history = df[feature_names + [TARGET_COL]].copy()

    predictions = []
    last_date = df.index[-1]

    for i in range(n_days):
        forecast_date = last_date + timedelta(days=i + 1)

        # Build feature row from the last row of history
        last_row = history.iloc[-1].copy()
        raw_values = last_row[feature_names].values.reshape(1, -1)

        # Scale features if a scaler is provided (must match training)
        if scaler is not None:
            X_input = scaler.transform(raw_values)
        else:
            X_input = raw_values

        predicted_close = float(model.predict(X_input)[0])

        # 95% confidence interval using RMSE as proxy for prediction std
        half_ci = 1.96 * rmse
        lower = predicted_close - half_ci
        upper = predicted_close + half_ci

        predictions.append(
            {
                "date": forecast_date.strftime("%Y-%m-%d"),
                "predicted_close": round(predicted_close, 2),
                "lower_bound": round(lower, 2),
                "upper_bound": round(upper, 2),
            }
        )

        # Append a synthetic row to history so the next iteration can use lags
        new_row = last_row.copy()
        new_row[TARGET_COL] = predicted_close
        # Shift lag columns: lag_N ← lag_(N-1), lag_1 ← predicted
        lag_days_sorted = sorted(LAG_DAYS)
        for lag in reversed(lag_days_sorted):
            idx = lag_days_sorted.index(lag)
            if idx > 0:
                prev_lag = lag_days_sorted[idx - 1]
                new_row[f"lag_{lag}"] = last_row.get(f"lag_{prev_lag}", np.nan)
        new_row["lag_1"] = predicted_close
        new_row.name = forecast_date

        history = pd.concat([history, new_row.to_frame().T])

    logger.info("forecast_next_%d_days: generated %d predictions", n_days, len(predictions))
    return predictions


# ---------------------------------------------------------------------------
# 8. Full pipeline
# ---------------------------------------------------------------------------


def run_training_pipeline() -> Dict:
    """End-to-end training: load → features → split → train → eval → save."""
    logger.info("=== Training pipeline started ===")

    df = load_processed_data()
    recent_df = df.tail(RECENT_ROWS)  # enough history for the longest lag (30 days)
    df = build_lag_features(df)

    feature_names = get_feature_names(df)
    X = df[feature_names].values
    y = df[TARGET_COL].values

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    split_idx = int(len(X_scaled) * 0.80)
    X_train, X_test = X_scaled[:split_idx], X_scaled[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    model = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)

    last_price = float(df[TARGET_COL].iloc[-1])
    save_artifacts(model, scaler, metrics, last_price, training_samples=len(X_train))

    # Ship the latest rows with the model so the API can forecast without the full dataset
    recent_df.to_csv(ARTIFACTS_DIR / "recent_data.csv")
    logger.info("Recent data saved to %s", ARTIFACTS_DIR / "recent_data.csv")

    logger.info("=== Training pipeline finished ===")
    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    metrics = run_training_pipeline()
    print("\n--- Training complete ---")
    for k, v in metrics.items():
        print(f"  {k:20s}: {v}")

    # Quick forecast demo
    df = load_processed_data()
    df = build_lag_features(df)
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    rmse = metrics.get("rmse", 1000.0)
    forecast = forecast_next_n_days(model, df, n_days=7, rmse=rmse, scaler=scaler)
    print("\n7-day forecast:")
    for row in forecast:
        print(
            f"  {row['date']}  ${row['predicted_close']:,.2f}"
            f"  [{row['lower_bound']:,.2f} – {row['upper_bound']:,.2f}]"
        )
