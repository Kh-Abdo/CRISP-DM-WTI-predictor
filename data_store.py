"""Stored market history for the WTI app.

data/market.csv keeps every trading day since the start of the Yahoo series. An update only downloads
the days after the last stored date (plus a short overlap, so a half-finished last day gets corrected),
cleans them the same way as before, and appends them.

Run  python data_store.py  to update the file (the GitHub Action does this every weekday).
"""
import os
import numpy as np
import pandas as pd
import yfinance as yf

DATA_FILE = "data/market.csv"
TICKERS   = {"CL=F": "WTI", "DX-Y.NYB": "DXY", "^GSPC": "SP500", "GC=F": "Gold", "^VIX": "VIX"}
OVERLAP_DAYS = 10            # re-download the last few days: Yahoo revises them after the close


def _download(**kw):
    raw = yf.download(list(TICKERS), interval="1d", auto_adjust=True, progress=False, **kw)
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = pd.DataFrame(index=raw.index)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[f"WTI_{col}"] = raw[col]["CL=F"]
    df["DXY_Close"]   = raw["Close"]["DX-Y.NYB"]
    df["SP500_Close"] = raw["Close"]["^GSPC"]
    df["Gold_Close"]  = raw["Close"]["GC=F"]
    df["VIX_Close"]   = raw["Close"]["^VIX"]
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "Date"
    return df


FFILL_LIMIT = 3             # other markets' holidays: carry a value forward at most 3 sessions
SESSION_END_NY = 17.5       # 17:30 New York time: after this, today's WTI session is complete


def _completed_sessions(df, now=None):
    """Drop today's row while the New York session is still open (a partial day the models never saw)."""
    now = now or pd.Timestamp.now(tz="America/New_York")
    today = pd.Timestamp(now.date())
    if now.hour + now.minute / 60 < SESSION_END_NY:
        return df[df.index < today]
    return df[df.index <= today]


def clean(df, now=None):
    """Keep completed WTI trading days, fix impossible values, fill short macro gaps forward."""
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["WTI_Close", "WTI_High", "WTI_Low"])
    df = _completed_sessions(df, now)
    # OHLC sanity: the high/low must contain the open and the close
    ohlc = df[["WTI_Open", "WTI_High", "WTI_Low", "WTI_Close"]]
    df["WTI_High"] = ohlc.max(axis=1)
    df["WTI_Low"]  = ohlc.min(axis=1)
    # Zero volume is a missing value, not a day without trading
    df["WTI_Volume"] = df["WTI_Volume"].mask(df["WTI_Volume"] <= 0)
    df = df.ffill(limit=FFILL_LIMIT).dropna()
    return df


def load_stored(path=DATA_FILE):
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def update(path=DATA_FILE, save=True):
    """Return the full, cleaned history, downloading only what is missing."""
    stored = load_stored(path)
    if stored.empty:
        new = _download(period="max")
    else:
        start = stored.index.max() - pd.Timedelta(days=OVERLAP_DAYS)
        new = _download(start=start.strftime("%Y-%m-%d"))

    if new.empty:                     # Yahoo down or no new day: keep what we have
        return stored

    # Old rows first, fresh rows last, so a re-downloaded day replaces the stored one.
    combined = clean(pd.concat([stored, new]))
    if save:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            combined.to_csv(path, float_format="%.6f", lineterminator="\n")
        except OSError:
            pass                      # read-only disk: the data is still returned
    return combined


if __name__ == "__main__":
    before = load_stored()
    after = update()
    print(f"{len(before)} rows before, {len(after)} rows now, "
          f"{after.index.min().date()} to {after.index.max().date()}")
