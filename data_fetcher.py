"""
data_fetcher.py
Fetches historical stock data using yfinance.
"""

import yfinance as yf
import pandas as pd


TIMEFRAME_MAP = {
    "1M":  ("1mo",  "1d"),
    "3M":  ("3mo",  "1d"),
    "6M":  ("6mo",  "1d"),
    "1Y":  ("1y",   "1d"),
    "2Y":  ("2y",   "1wk"),
    "5Y":  ("5y",   "1wk"),
}


def fetch_stock_data(ticker: str, timeframe: str = "6M") -> pd.DataFrame:
    """
    Fetch historical OHLCV data for a given ticker and timeframe.

    Parameters
    ----------
    ticker    : Stock symbol, e.g. 'AAPL', 'TSLA', 'RELIANCE.NS'
    timeframe : One of '1M', '3M', '6M', '1Y', '2Y', '5Y'

    Returns
    -------
    pd.DataFrame with columns: Open, High, Low, Close, Volume
    Index: DatetimeIndex
    """
    ticker = ticker.strip().upper()
    period, interval = TIMEFRAME_MAP.get(timeframe, ("6mo", "1d"))

    try:
        raw = yf.download(
            ticker,
            period=period,
            interval=interval,
            auto_adjust=True,
            progress=False,
        )
    except Exception as exc:
        raise RuntimeError(f"yfinance download failed for '{ticker}': {exc}") from exc

    if raw.empty:
        raise ValueError(
            f"No data returned for ticker '{ticker}'. "
            "Check the symbol (use .NS suffix for Indian stocks)."
        )

    # Flatten MultiIndex columns if present (yfinance ≥ 0.2 may produce them)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index.name = "Date"
    df.dropna(inplace=True)
    return df


def get_ticker_info(ticker: str) -> dict:
    """Return basic metadata (name, sector, currency) for a ticker."""
    ticker = ticker.strip().upper()
    try:
        info = yf.Ticker(ticker).info
        return {
            "name":     info.get("longName", ticker),
            "sector":   info.get("sector", "N/A"),
            "currency": info.get("currency", "USD"),
            "exchange": info.get("exchange", "N/A"),
        }
    except Exception:
        return {"name": ticker, "sector": "N/A", "currency": "N/A", "exchange": "N/A"}
