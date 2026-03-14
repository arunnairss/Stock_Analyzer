"""
indicators.py
Computes technical indicators (MA, RSI, MACD) using Pandas.
"""

import pandas as pd


# ── Moving Averages ────────────────────────────────────────────────────────────

def add_moving_averages(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add MA50 and MA200 columns to the dataframe.
    Shorter-window MAs are computed when the series is too short for the full window.
    """
    df = df.copy()
    n = len(df)

    df["MA50"]  = df["Close"].rolling(window=min(50,  n), min_periods=1).mean()
    df["MA200"] = df["Close"].rolling(window=min(200, n), min_periods=1).mean()
    return df


# ── RSI ───────────────────────────────────────────────────────────────────────

def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Add RSI (Relative Strength Index) column."""
    df = df.copy()
    delta = df["Close"].diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)

    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()

    rs         = avg_gain / avg_loss.replace(0, float("nan"))
    df["RSI"]  = 100 - (100 / (1 + rs))
    return df


# ── MACD ──────────────────────────────────────────────────────────────────────

def add_macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """
    Add MACD, MACD_Signal, and MACD_Hist columns.

    MACD      = EMA(fast) − EMA(slow)
    Signal    = EMA(MACD, signal)
    Histogram = MACD − Signal
    """
    df = df.copy()
    ema_fast = df["Close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["Close"].ewm(span=slow, adjust=False).mean()

    df["MACD"]        = ema_fast - ema_slow
    df["MACD_Signal"] = df["MACD"].ewm(span=signal, adjust=False).mean()
    df["MACD_Hist"]   = df["MACD"] - df["MACD_Signal"]
    return df


# ── Bollinger Bands (bonus) ───────────────────────────────────────────────────

def add_bollinger_bands(df: pd.DataFrame, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    """Add BB_Upper, BB_Middle, BB_Lower columns."""
    df = df.copy()
    mid              = df["Close"].rolling(window=window, min_periods=1).mean()
    std              = df["Close"].rolling(window=window, min_periods=1).std()
    df["BB_Middle"]  = mid
    df["BB_Upper"]   = mid + num_std * std
    df["BB_Lower"]   = mid - num_std * std
    return df


# ── Convenience wrapper ───────────────────────────────────────────────────────

def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all indicators and return an enriched dataframe."""
    df = add_moving_averages(df)
    df = add_rsi(df)
    df = add_macd(df)
    df = add_bollinger_bands(df)
    return df
