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
TICKERS   = {"CL=F": "WTI", "DX-Y.NYB": "DXY", "^GSPC": "SP500", "GC=F": "Gold", "^VIX": "VIX",
             "^OVX": "OVX", "BZ=F": "Brent"}
CORE = ["WTI_Open", "WTI_High", "WTI_Low", "WTI_Close", "WTI_Volume",
        "DXY_Close", "SP500_Close", "Gold_Close", "VIX_Close"]
EXTRA = ["OVX_Close", "Brent_Close"]        # start in 2007: may be missing on older rows
OVERLAP_DAYS = 10            # re-download the last few days: Yahoo revises them after the close


def _download(**kw):
    """One request per ticker: a single multi-ticker request over many years returns gappy data."""
    if "period" in kw:                       # full history
        kw = {"start": "2000-01-01"}
    parts = {}
    for tic in TICKERS:
        raw = yf.download(tic, interval="1d", auto_adjust=True, progress=False, **kw)
        if raw is None or raw.empty:
            continue
        raw.columns = [c[0] if isinstance(c, tuple) else c for c in raw.columns]
        raw.index = pd.to_datetime(raw.index).tz_localize(None).normalize()
        parts[tic] = raw
    if "CL=F" not in parts:
        return pd.DataFrame()
    wti = parts["CL=F"]
    df = pd.DataFrame({f"WTI_{c}": wti[c] for c in ["Open", "High", "Low", "Close", "Volume"]})
    for tic, name in TICKERS.items():
        if tic != "CL=F":
            df[f"{name}_Close"] = parts[tic]["Close"] if tic in parts else np.nan
    df = df.reindex(sorted(set(df.index).union(*[p.index for p in parts.values()])))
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
    df = df.ffill(limit=FFILL_LIMIT).dropna(subset=CORE)
    return df


def load_all(path=DATA_FILE):
    """Stored daily history plus the weekly inventory features (for training)."""
    import inventories
    return inventories.attach(clean(load_stored(path)))


def load_stored(path=DATA_FILE):
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def update(path=DATA_FILE, save=True):
    """Return the full, cleaned history, downloading only what is missing."""
    stored = load_stored(path)
    if stored.empty or any(c not in stored.columns for c in CORE + EXTRA):
        new = _download(period="max")         # first run, or a new column to fill back in time
    else:
        start = stored.index.max() - pd.Timedelta(days=OVERLAP_DAYS)
        new = _download(start=start.strftime("%Y-%m-%d"))

    if new.empty:                     # Yahoo down or no new day: keep what we have
        return _with_inventories(stored)

    # Old rows first, fresh rows last, so a re-downloaded day replaces the stored one.
    combined = clean(pd.concat([stored, new]))
    if save:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            combined.to_csv(path, float_format="%.6f", lineterminator="\n")
        except OSError:
            pass                      # read-only disk: the data is still returned
    return _with_inventories(combined)


def _with_inventories(df):
    try:
        import inventories
        return inventories.attach(df)
    except Exception:                 # e.g. inventories.csv missing: the app still runs without them
        return df


if __name__ == "__main__":
    before = load_stored()
    after = update()
    print(f"{len(before)} rows before, {len(after)} rows now, "
          f"{after.index.min().date()} to {after.index.max().date()}")
