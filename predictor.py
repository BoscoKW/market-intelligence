import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from datetime import timedelta


def predict_prices(df: pd.DataFrame, days_ahead: int = 7) -> pd.DataFrame:
    if df.empty or len(df) < 30:
        return pd.DataFrame()

    close = df["Close"].dropna().values
    n = len(close)
    X = np.arange(n).reshape(-1, 1)

    scaler = MinMaxScaler()
    y_scaled = scaler.fit_transform(close.reshape(-1, 1)).flatten()

    # Fit on last 60 days for recency
    window = min(60, n)
    X_window = X[-window:]
    y_window = y_scaled[-window:]

    model = LinearRegression()
    model.fit(X_window, y_window)

    # Predict future
    future_X = np.arange(n, n + days_ahead).reshape(-1, 1)
    future_scaled = model.predict(future_X)
    future_prices = scaler.inverse_transform(future_scaled.reshape(-1, 1)).flatten()

    last_date = df.index[-1]
    future_dates = pd.bdate_range(start=last_date + timedelta(days=1), periods=days_ahead)

    pred_df = pd.DataFrame({
        "Date": future_dates,
        "Predicted_Price": future_prices,
    }).set_index("Date")

    # Confidence: tighter bounds = higher confidence
    residuals = close[-window:] - scaler.inverse_transform(
        model.predict(X_window).reshape(-1, 1)
    ).flatten()
    std = np.std(residuals)

    pred_df["Upper_Bound"] = pred_df["Predicted_Price"] + 1.5 * std
    pred_df["Lower_Bound"] = pred_df["Predicted_Price"] - 1.5 * std

    return pred_df


def get_price_targets(df: pd.DataFrame, current_price: float) -> dict:
    if df.empty or len(df) < 20:
        return {}

    close = df["Close"].dropna()

    # Support / resistance from recent highs/lows
    recent = close.tail(30)
    resistance = float(recent.max())
    support = float(recent.min())

    # ATR-based targets
    high = df["High"].tail(14)
    low = df["Low"].tail(14)
    close_prev = df["Close"].tail(15).iloc[:-1]
    tr = pd.concat([
        high.values - low.values,
        (high.values - close_prev.values),
        (close_prev.values - low.values),
    ], axis=1).max(axis=1) if False else (high.values - low.values)
    atr = float(np.mean(tr))

    return {
        "support": support,
        "resistance": resistance,
        "target_1": current_price + atr,
        "target_2": current_price + 2 * atr,
        "stop_loss": current_price - atr,
        "atr": atr,
    }


def predict_direction(df: pd.DataFrame) -> dict:
    if df.empty or len(df) < 14:
        return {"direction": "Neutral", "confidence": 0}

    close = df["Close"].dropna()
    n = len(close)
    X = np.arange(n).reshape(-1, 1)

    # Short-term trend (14 days)
    X_short = X[-14:]
    y_short = close.values[-14:]
    model = LinearRegression().fit(X_short, y_short)
    slope = model.coef_[0]
    avg_price = float(close.mean())
    slope_pct = (slope / avg_price) * 100

    if slope_pct > 0.3:
        direction = "Bullish"
        confidence = min(95, int(abs(slope_pct) * 20))
    elif slope_pct < -0.3:
        direction = "Bearish"
        confidence = min(95, int(abs(slope_pct) * 20))
    else:
        direction = "Neutral"
        confidence = max(10, 50 - int(abs(slope_pct) * 40))

    return {"direction": direction, "confidence": confidence, "slope_pct": slope_pct}
