"""
Bitcoin ETL – fetch, clean, feature-engineer and persist BTC-USD price data.

Primary source : yfinance (Yahoo Finance)
Fallback source: CoinGecko public REST API
"""

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

# ---------------------------------------------------------------------------
# Directory constants (resolved relative to repo root)
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = _REPO_ROOT / "data" / "raw"
PROCESSED_DIR = _REPO_ROOT / "data" / "processed"
RAW_PATH = RAW_DIR / "btc_raw.csv"
PROCESSED_PATH = PROCESSED_DIR / "btc_processed.csv"


# ---------------------------------------------------------------------------
# 1. Data fetching
# ---------------------------------------------------------------------------


def _fetch_yfinance(start: str, end: str) -> pd.DataFrame:
    """Download BTC-USD OHLCV data via yfinance."""
    try:
        import yfinance as yf

        logger.info("Fetching BTC-USD from yfinance (%s → %s)", start, end)
        ticker = yf.Ticker("BTC-USD")
        df = ticker.history(start=start, end=end, interval="1d", auto_adjust=True)

        if df.empty:
            raise ValueError("yfinance returned empty DataFrame")

        df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
        df.index.name = "Date"
        # Keep standard OHLCV columns (auto_adjust already applies splits/dividends)
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        logger.info("yfinance: fetched %d rows", len(df))
        return df

    except Exception as exc:
        logger.warning("yfinance fetch failed: %s", exc)
        raise


def _fetch_coingecko(days: int = 730) -> pd.DataFrame:
    """
    Fallback: fetch BTC-USD daily OHLC data from CoinGecko public API.
    CoinGecko /coins/{id}/ohlc returns OHLC candles (no volume).
    We supplement with /coins/{id}/market_chart for volume.
    """
    import requests

    logger.info("Falling back to CoinGecko API (last %d days)", days)
    base = "https://api.coingecko.com/api/v3"

    # OHLC endpoint (returns [[timestamp, open, high, low, close], ...])
    ohlc_resp = requests.get(
        f"{base}/coins/bitcoin/ohlc",
        params={"vs_currency": "usd", "days": days},
        timeout=30,
    )
    ohlc_resp.raise_for_status()
    ohlc_data = ohlc_resp.json()  # list of [ts_ms, open, high, low, close]

    df_ohlc = pd.DataFrame(ohlc_data, columns=["ts_ms", "Open", "High", "Low", "Close"])
    df_ohlc["Date"] = pd.to_datetime(df_ohlc["ts_ms"], unit="ms").dt.normalize()
    df_ohlc = df_ohlc.drop(columns=["ts_ms"]).set_index("Date")
    df_ohlc = df_ohlc[~df_ohlc.index.duplicated(keep="last")]

    # Volume from market_chart
    vol_resp = requests.get(
        f"{base}/coins/bitcoin/market_chart",
        params={"vs_currency": "usd", "days": days, "interval": "daily"},
        timeout=30,
    )
    vol_resp.raise_for_status()
    vol_data = vol_resp.json().get("total_volumes", [])
    df_vol = pd.DataFrame(vol_data, columns=["ts_ms", "Volume"])
    df_vol["Date"] = pd.to_datetime(df_vol["ts_ms"], unit="ms").dt.normalize()
    df_vol = df_vol.drop(columns=["ts_ms"]).set_index("Date")
    df_vol = df_vol[~df_vol.index.duplicated(keep="last")]

    df = df_ohlc.join(df_vol, how="left")
    df["Volume"] = df["Volume"].fillna(0)
    logger.info("CoinGecko: fetched %d rows", len(df))
    return df


def _fetch_binance(days: int = 730) -> pd.DataFrame:
    """
    Fallback: daily BTCUSDT klines from the Binance public market-data API
    (no API key needed; returns OHLCV, max 1000 candles per request).
    """
    import requests

    logger.info("Falling back to Binance public API (last %d days)", days)
    url = "https://data-api.binance.vision/api/v3/klines"
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = end_ms - days * 24 * 60 * 60 * 1000

    rows = []
    while start_ms < end_ms:
        resp = requests.get(
            url,
            params={"symbol": "BTCUSDT", "interval": "1d", "startTime": start_ms, "limit": 1000},
            timeout=30,
        )
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        start_ms = batch[-1][0] + 24 * 60 * 60 * 1000

    if not rows:
        raise ValueError("Binance returned no data")

    df = pd.DataFrame(rows).iloc[:, :6]
    df.columns = ["ts_ms", "Open", "High", "Low", "Close", "Volume"]
    df["Date"] = pd.to_datetime(df["ts_ms"], unit="ms").dt.normalize()
    df = df.drop(columns=["ts_ms"]).set_index("Date")
    df = df.astype(float)
    df = df[~df.index.duplicated(keep="last")]
    logger.info("Binance: fetched %d rows", len(df))
    return df


def fetch_raw_data(lookback_years: int = 2) -> pd.DataFrame:
    """
    Fetch raw BTC-USD data for the last *lookback_years* years.
    Tries yfinance first, then Binance, then CoinGecko.
    """
    end = datetime.now(timezone.utc).replace(tzinfo=None).strftime("%Y-%m-%d")
    start = (datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=lookback_years * 365)).strftime(
        "%Y-%m-%d"
    )

    try:
        df = _fetch_yfinance(start, end)
    except Exception:
        try:
            df = _fetch_binance(days=lookback_years * 365)
        except Exception as exc:
            logger.warning("Binance fetch failed: %s", exc)
            # CoinGecko's free tier only serves the last 365 days
            df = _fetch_coingecko(days=min(lookback_years * 365, 365))

    return df


# ---------------------------------------------------------------------------
# 2. Data cleaning
# ---------------------------------------------------------------------------


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove nulls, duplicates, and obvious outliers."""
    initial_len = len(df)
    df = df.copy()

    # Drop duplicate dates
    df = df[~df.index.duplicated(keep="last")]

    # Sort chronologically
    df = df.sort_index()

    # Drop rows where Close is NaN or zero (data error)
    df = df[df["Close"].notna() & (df["Close"] > 0)]

    # Interpolate small gaps (up to 3 consecutive NaN)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in df.columns:
            df[col] = df[col].interpolate(method="time", limit=3)

    # Remove extreme outliers: Close price deviates > 5× rolling median
    rolling_med = df["Close"].rolling(window=30, min_periods=1).median()
    mask = (df["Close"] / rolling_med).between(0.1, 10.0)
    df = df[mask]

    # Fill any remaining NaN with forward-fill then back-fill
    df = df.ffill().bfill()

    logger.info(
        "clean_data: %d → %d rows (removed %d)",
        initial_len,
        len(df),
        initial_len - len(df),
    )
    return df


# ---------------------------------------------------------------------------
# 3. Feature engineering
# ---------------------------------------------------------------------------


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(com=period - 1, adjust=True).mean()
    loss = (-delta.clip(upper=0)).ewm(com=period - 1, adjust=True).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line


def _bollinger_bands(series: pd.Series, window: int = 20, num_std: float = 2.0):
    sma = series.rolling(window=window).mean()
    std = series.rolling(window=window).std()
    upper = sma + num_std * std
    lower = sma - num_std * std
    return upper, sma, lower


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add technical indicators and derived features."""
    df = df.copy()
    close = df["Close"]
    volume = df["Volume"]

    # Simple Moving Averages
    df["SMA_7"] = close.rolling(window=7).mean()
    df["SMA_30"] = close.rolling(window=30).mean()

    # Exponential Moving Averages
    df["EMA_7"] = close.ewm(span=7, adjust=False).mean()
    df["EMA_30"] = close.ewm(span=30, adjust=False).mean()

    # RSI
    df["RSI_14"] = _rsi(close, period=14)

    # MACD
    df["MACD"], df["MACD_signal"] = _macd(close)

    # Bollinger Bands
    df["BB_upper"], df["BB_middle"], df["BB_lower"] = _bollinger_bands(close)

    # Volume SMA
    df["Volume_SMA_7"] = volume.rolling(window=7).mean()

    # Price change
    df["Price_change_pct"] = close.pct_change() * 100
    df["daily_return"] = close.pct_change()

    # High-Low range
    df["High_Low_range"] = df["High"] - df["Low"]

    # Drop rows with NaN introduced by rolling windows
    df = df.dropna()

    logger.info("engineer_features: %d rows with %d features", len(df), len(df.columns))
    return df


# ---------------------------------------------------------------------------
# 4. Persistence
# ---------------------------------------------------------------------------


def save_data(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    logger.info("Saved %d rows to %s", len(df), path)


# ---------------------------------------------------------------------------
# 5. Public API
# ---------------------------------------------------------------------------


def run_etl(lookback_years: int = 2) -> pd.DataFrame:
    """
    Full ETL pipeline:
    1. Fetch raw data
    2. Clean
    3. Engineer features
    4. Persist both raw and processed CSVs
    5. Return processed DataFrame
    """
    logger.info("=== ETL pipeline started ===")

    raw_df = fetch_raw_data(lookback_years=lookback_years)
    save_data(raw_df, RAW_PATH)

    clean_df = clean_data(raw_df)
    processed_df = engineer_features(clean_df)
    save_data(processed_df, PROCESSED_PATH)

    logger.info("=== ETL pipeline finished: %d rows ===", len(processed_df))
    return processed_df


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    df = run_etl()
    print(f"\nProcessed data shape : {df.shape}")
    print(f"Date range           : {df.index.min()} → {df.index.max()}")
    print(f"Columns              : {list(df.columns)}")
    print(df.tail(3))
