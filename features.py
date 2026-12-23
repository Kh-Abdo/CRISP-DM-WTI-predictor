"""v2 feature set: one source of truth for training (train_v2.py) and the app (app.py).

All 19 features are stationary: returns, ratios and distances to moving averages, never price
levels or raw volume, so their meaning does not drift as oil prices and volumes change over the years.
Rows touched by the negative-price artefact of April 2020 are masked for 60 sessions.
"""
import numpy as np
import pandas as pd

BASE_FEATURES = [
    "WTI_Close_Ret", "DXY_Close_Ret", "SP500_Close_Ret", "Gold_Close_Ret", "VIX_Close_Ret",
    "WTI_Ret_Lag1", "WTI_Ret_Lag2",
    "MA_7", "MA_21", "MA_50",
    "RSI", "MACD", "MACD_Hist",
    "BB_Width", "BB_Pct",
    "Vol_7", "ATR_Rel", "Dist_Fib_50", "Volume_Rel",
]
# Oil-specific information (added Dec 2026): oil volatility index, Brent-WTI spread, EIA inventories.
# OVX and Brent start in 2007; the inventory columns are attached by inventories.attach().
NEW_FEATURES = [
    "OVX_Ret", "OVX_Rel", "OVX_VRP",
    "Spread_Rel", "Spread_Chg",
    "Inv_Chg", "Inv_Chg_vs_Season", "Inv_Dev_5y", "Inv_Release_Day",
]
FEATURES = BASE_FEATURES + NEW_FEATURES
MASK_SESSIONS = 60          # sessions masked after a price below $1 (April 2020)


def _log_ret(s):
    ratio = s / s.shift(1)
    return np.log(ratio.where(ratio > 0))


def build_features(df):
    """df: WTI_Open/High/Low/Close/Volume, DXY_Close, SP500_Close, Gold_Close, VIX_Close (trading days)."""
    d = df.copy()
    c = d["WTI_Close"]

    for col in ["WTI_Close", "DXY_Close", "SP500_Close", "Gold_Close", "VIX_Close"]:
        d[col + "_Ret"] = _log_ret(d[col])
    d["WTI_Ret_Lag1"] = d["WTI_Close_Ret"].shift(1)
    d["WTI_Ret_Lag2"] = d["WTI_Close_Ret"].shift(2)

    d["MA_7"]  = c.rolling(7).mean()  / c - 1
    d["MA_21"] = c.rolling(21).mean() / c - 1
    d["MA_50"] = c.rolling(50).mean() / c - 1

    delta = c.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rsi   = 100 - 100 / (1 + gain / loss)
    rsi[(loss == 0) & gain.notna()] = 100.0
    d["RSI"] = rsi

    macd   = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    d["MACD"]      = macd / c
    d["MACD_Hist"] = (macd - signal) / c

    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    d["BB_Width"] = 4 * std20 / sma20
    d["BB_Pct"]   = (c - (sma20 - 2 * std20)) / (4 * std20)

    d["Vol_7"] = d["WTI_Close_Ret"].rolling(7).std()
    tr = pd.concat([d["WTI_High"] - d["WTI_Low"],
                    (d["WTI_High"] - c.shift()).abs(),
                    (d["WTI_Low"] - c.shift()).abs()], axis=1).max(axis=1)
    d["ATR_Rel"] = tr.rolling(14).mean() / c
    rh = c.rolling(20).max()
    rl = c.rolling(20).min()
    d["Dist_Fib_50"] = (c - (rh - (rh - rl) * 0.5)) / c
    d["Volume_Rel"] = d["WTI_Volume"] / d["WTI_Volume"].rolling(20, min_periods=10).mean() - 1

    # OVX: daily change, level vs its 60-day average, and implied minus realised volatility (risk premium)
    if "OVX_Close" in d:
        ovx = d["OVX_Close"]
        d["OVX_Ret"] = _log_ret(ovx)
        d["OVX_Rel"] = ovx / ovx.rolling(60, min_periods=40).mean() - 1
        d["OVX_VRP"] = ovx / 100 - d["WTI_Close_Ret"].rolling(21).std() * np.sqrt(252)
    # Brent-WTI spread as a share of the WTI price, and its daily change
    if "Brent_Close" in d:
        d["Spread_Rel"] = (d["Brent_Close"] - c) / c
        d["Spread_Chg"] = d["Spread_Rel"].diff()
    for col in FEATURES:                      # e.g. no inventory file: the columns exist, empty
        if col not in d:
            d[col] = np.nan

    d[FEATURES] = d[FEATURES].replace([np.inf, -np.inf], np.nan)
    bad_win = (c < 1.0).astype(float).rolling(MASK_SESSIONS, min_periods=1).max() > 0
    d.loc[bad_win, FEATURES] = np.nan
    return d


def target(df):
    """Next-day WTI log return; NaN on return legs that touch a price below $1."""
    c = df["WTI_Close"]
    y = _log_ret(c).shift(-1)
    bad = c < 1.0
    y[bad | bad.shift(-1, fill_value=False)] = np.nan
    return y.rename("Target_Return")
