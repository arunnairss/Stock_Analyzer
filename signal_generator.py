"""
signal_generator.py
Rule-based Buy / Sell / Hold signal generator.
"""

from __future__ import annotations
import pandas as pd


# ── Thresholds ────────────────────────────────────────────────────────────────

RSI_OVERBOUGHT = 70
RSI_OVERSOLD   = 30


def generate_signal(df: pd.DataFrame) -> dict:
    """
    Analyse the latest row of an indicator-enriched dataframe and return
    a signal dict with keys:
        signal     : 'BUY' | 'SELL' | 'HOLD'
        confidence : 0-100  (rough percentage)
        reasons    : list[str]  (plain-English explanations)
        latest     : dict  (latest indicator values for display)
    """
    if df.empty:
        return _empty_signal()

    row = df.iloc[-1]

    # ── Collect evidence ─────────────────────────────────────────────────────
    bullish_reasons: list[str] = []
    bearish_reasons: list[str] = []

    # Moving average crossover
    ma50  = row.get("MA50",  None)
    ma200 = row.get("MA200", None)
    if ma50 is not None and ma200 is not None and not pd.isna(ma50) and not pd.isna(ma200):
        if ma50 > ma200:
            bullish_reasons.append(f"MA50 ({ma50:.2f}) > MA200 ({ma200:.2f})  — Golden Cross / uptrend")
        else:
            bearish_reasons.append(f"MA50 ({ma50:.2f}) < MA200 ({ma200:.2f})  — Death Cross / downtrend")

    # RSI
    rsi = row.get("RSI", None)
    if rsi is not None and not pd.isna(rsi):
        if rsi < RSI_OVERSOLD:
            bullish_reasons.append(f"RSI ({rsi:.1f}) is oversold (< {RSI_OVERSOLD})  — potential reversal up")
        elif rsi > RSI_OVERBOUGHT:
            bearish_reasons.append(f"RSI ({rsi:.1f}) is overbought (> {RSI_OVERBOUGHT})  — potential reversal down")
        else:
            bullish_reasons.append(f"RSI ({rsi:.1f}) is in neutral range (30–70)")

    # MACD crossover
    macd        = row.get("MACD",        None)
    macd_signal = row.get("MACD_Signal", None)
    if macd is not None and macd_signal is not None and not pd.isna(macd) and not pd.isna(macd_signal):
        if macd > macd_signal:
            bullish_reasons.append(f"MACD ({macd:.3f}) > Signal ({macd_signal:.3f})  — bullish momentum")
        else:
            bearish_reasons.append(f"MACD ({macd:.3f}) < Signal ({macd_signal:.3f})  — bearish momentum")

    # Bollinger Band position
    close     = row.get("Close",    None)
    bb_lower  = row.get("BB_Lower", None)
    bb_upper  = row.get("BB_Upper", None)
    if close is not None and bb_lower is not None and bb_upper is not None:
        if not any(pd.isna(v) for v in [close, bb_lower, bb_upper]):
            if close < bb_lower:
                bullish_reasons.append(f"Price below lower Bollinger Band — potential mean-reversion up")
            elif close > bb_upper:
                bearish_reasons.append(f"Price above upper Bollinger Band — potential mean-reversion down")

    # ── Decide signal ─────────────────────────────────────────────────────────
    bull_score = len(bullish_reasons)
    bear_score = len(bearish_reasons)
    total      = bull_score + bear_score or 1

    if bull_score > bear_score:
        signal     = "BUY"
        confidence = int(round(bull_score / total * 100))
        reasons    = bullish_reasons
    elif bear_score > bull_score:
        signal     = "SELL"
        confidence = int(round(bear_score / total * 100))
        reasons    = bearish_reasons
    else:
        signal     = "HOLD"
        confidence = 50
        reasons    = bullish_reasons + bearish_reasons

    # ── Latest values ─────────────────────────────────────────────────────────
    def _fmt(val):
        return round(float(val), 4) if val is not None and not pd.isna(val) else "N/A"

    latest = {
        "Close":       _fmt(close),
        "MA50":        _fmt(ma50),
        "MA200":       _fmt(ma200),
        "RSI":         _fmt(rsi),
        "MACD":        _fmt(macd),
        "MACD_Signal": _fmt(macd_signal),
    }

    return {
        "signal":     signal,
        "confidence": confidence,
        "reasons":    reasons,
        "latest":     latest,
    }


def _empty_signal() -> dict:
    return {
        "signal":     "HOLD",
        "confidence": 0,
        "reasons":    ["Insufficient data to generate a signal."],
        "latest":     {},
    }
