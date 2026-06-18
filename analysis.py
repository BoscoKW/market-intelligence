import pandas as pd
import numpy as np


def compute_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    delta = prices.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_macd(prices: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_bollinger_bands(prices: pd.Series, period: int = 20, std_dev: float = 2.0):
    sma = prices.rolling(period).mean()
    std = prices.rolling(period).std()
    upper = sma + std_dev * std
    lower = sma - std_dev * std
    return upper, sma, lower


def compute_sma(prices: pd.Series, period: int) -> pd.Series:
    return prices.rolling(period).mean()


def compute_ema(prices: pd.Series, period: int) -> pd.Series:
    return prices.ewm(span=period, adjust=False).mean()


def compute_stochastic(df: pd.DataFrame, k_period=14, d_period=3):
    low_min = df["Low"].rolling(k_period).min()
    high_max = df["High"].rolling(k_period).max()
    k = 100 * (df["Close"] - low_min) / (high_max - low_min).replace(0, np.nan)
    d = k.rolling(d_period).mean()
    return k, d


def compute_atr(df: pd.DataFrame, period=14) -> pd.Series:
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift()).abs()
    lc = (df["Low"] - df["Close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["Close"]

    df["RSI"] = compute_rsi(close)
    df["MACD"], df["MACD_Signal"], df["MACD_Hist"] = compute_macd(close)
    df["BB_Upper"], df["BB_Mid"], df["BB_Lower"] = compute_bollinger_bands(close)
    df["SMA20"] = compute_sma(close, 20)
    df["SMA50"] = compute_sma(close, 50)
    df["SMA200"] = compute_sma(close, 200)
    df["EMA12"] = compute_ema(close, 12)
    df["EMA26"] = compute_ema(close, 26)
    df["Stoch_K"], df["Stoch_D"] = compute_stochastic(df)
    df["ATR"] = compute_atr(df)
    df["Volume_SMA20"] = df["Volume"].rolling(20).mean()
    df["Volume_Ratio"] = df["Volume"] / df["Volume_SMA20"]

    # VWAP (running from start of loaded period)
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
    df["VWAP"] = (typical_price * df["Volume"]).cumsum() / df["Volume"].cumsum()

    return df


def generate_signal(df: pd.DataFrame) -> dict:
    if df.empty or len(df) < 30:
        return {"signal": "HOLD", "score": 0, "reasons": ["Insufficient data"]}

    latest = df.iloc[-1]
    prev = df.iloc[-2]
    score = 0
    reasons = []

    # RSI signals
    rsi = latest.get("RSI", 50)
    if pd.notna(rsi):
        if rsi < 30:
            score += 25
            reasons.append(f"RSI {rsi:.1f} — oversold (bullish)")
        elif rsi < 40:
            score += 10
            reasons.append(f"RSI {rsi:.1f} — approaching oversold")
        elif rsi > 70:
            score -= 25
            reasons.append(f"RSI {rsi:.1f} — overbought (bearish)")
        elif rsi > 60:
            score -= 10
            reasons.append(f"RSI {rsi:.1f} — approaching overbought")

    # MACD signals
    macd = latest.get("MACD")
    macd_sig = latest.get("MACD_Signal")
    prev_macd = prev.get("MACD")
    prev_sig = prev.get("MACD_Signal")
    if all(pd.notna(x) for x in [macd, macd_sig, prev_macd, prev_sig]):
        if prev_macd < prev_sig and macd > macd_sig:
            score += 20
            reasons.append("MACD bullish crossover")
        elif prev_macd > prev_sig and macd < macd_sig:
            score -= 20
            reasons.append("MACD bearish crossover")
        elif macd > macd_sig:
            score += 10
            reasons.append("MACD above signal (bullish momentum)")
        else:
            score -= 10
            reasons.append("MACD below signal (bearish momentum)")

    # Bollinger Band signals
    close = latest.get("Close")
    bb_upper = latest.get("BB_Upper")
    bb_lower = latest.get("BB_Lower")
    bb_mid = latest.get("BB_Mid")
    if all(pd.notna(x) for x in [close, bb_upper, bb_lower, bb_mid]):
        if close < bb_lower:
            score += 15
            reasons.append("Price below lower Bollinger Band (oversold)")
        elif close > bb_upper:
            score -= 15
            reasons.append("Price above upper Bollinger Band (overbought)")

    # Moving average signals
    sma20 = latest.get("SMA20")
    sma50 = latest.get("SMA50")
    sma200 = latest.get("SMA200")
    if all(pd.notna(x) for x in [close, sma20, sma50]):
        if close > sma20 > sma50:
            score += 15
            reasons.append("Price above SMA20 & SMA50 (uptrend)")
        elif close < sma20 < sma50:
            score -= 15
            reasons.append("Price below SMA20 & SMA50 (downtrend)")
    if pd.notna(sma200) and pd.notna(close):
        if close > sma200:
            score += 10
            reasons.append("Price above SMA200 (long-term bullish)")
        else:
            score -= 10
            reasons.append("Price below SMA200 (long-term bearish)")

    # Volume confirmation
    vol_ratio = latest.get("Volume_Ratio")
    if pd.notna(vol_ratio) and vol_ratio > 1.5:
        if score > 0:
            score += 5
            reasons.append(f"High volume ({vol_ratio:.1f}x avg) confirms bullish move")
        elif score < 0:
            score -= 5
            reasons.append(f"High volume ({vol_ratio:.1f}x avg) confirms bearish move")

    # Stochastic
    stoch_k = latest.get("Stoch_K")
    stoch_d = latest.get("Stoch_D")
    if all(pd.notna(x) for x in [stoch_k, stoch_d]):
        if stoch_k < 20 and stoch_d < 20:
            score += 10
            reasons.append(f"Stochastic {stoch_k:.0f} — oversold zone")
        elif stoch_k > 80 and stoch_d > 80:
            score -= 10
            reasons.append(f"Stochastic {stoch_k:.0f} — overbought zone")

    score = max(-100, min(100, score))

    if score >= 40:
        signal = "STRONG BUY"
    elif score >= 15:
        signal = "BUY"
    elif score <= -40:
        signal = "STRONG SELL"
    elif score <= -15:
        signal = "SELL"
    else:
        signal = "HOLD"

    return {"signal": signal, "score": score, "reasons": reasons}


def get_trend_summary(df: pd.DataFrame) -> str:
    if df.empty or len(df) < 5:
        return "Insufficient data"
    close = df["Close"]
    recent_change = ((close.iloc[-1] - close.iloc[-5]) / close.iloc[-5]) * 100
    monthly_change = ((close.iloc[-1] - close.iloc[0]) / close.iloc[0]) * 100 if len(df) >= 20 else None

    if recent_change > 3:
        trend = "Strong Uptrend"
    elif recent_change > 0:
        trend = "Mild Uptrend"
    elif recent_change > -3:
        trend = "Mild Downtrend"
    else:
        trend = "Strong Downtrend"
    return trend
