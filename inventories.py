"""Weekly US crude oil inventories (EIA, excluding the Strategic Petroleum Reserve).

EIA blocks plain scripted downloads, so the table is read from EIA's history page with a headless
browser (Playwright). The result is stored in data/inventories.csv, updated by the daily GitHub Action;
the app only reads that file.

No look-ahead: a week's figure (week ending Friday) is published the following Wednesday at 10:30
New York time, or Thursday when a US federal holiday falls between Monday and Wednesday. A value is used
only from its release day onward (it is known before that day's 14:30 settlement).

Run  python inventories.py  to update the file (needs: pip install playwright; playwright install chromium).
"""
import os
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

INV_FILE = "data/inventories.csv"
EIA_URL = "https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=WCESTUS1&f=W"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0 Safari/537.36")
INV_FEATURES = ["Inv_Chg", "Inv_Chg_vs_Season", "Inv_Dev_5y", "Inv_Release_Day"]
STALE_DAYS = 12             # a weekly value older than this (missed release) is treated as missing

_JS = r"""() => { const out = [];
  document.querySelectorAll('tr').forEach(tr => {
    const td = [...tr.querySelectorAll('td')].map(t => t.innerText.trim());
    const m = td[0] && td[0].match(/^(\d{4})-(\w{3})$/);
    if (!m) return;
    for (let i = 1; i + 1 < td.length; i += 2)
      if (td[i] && td[i + 1]) out.push([m[1], td[i], td[i + 1].replace(/,/g, '')]);
  });
  return out; }"""


def fetch_eia(channel=None):
    """Download the full weekly history from EIA. Returns a Series: week-end date -> thousand barrels."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=channel)
        page = browser.new_page(user_agent=UA)
        resp = page.goto(EIA_URL, timeout=90_000)
        if resp is None or resp.status != 200:
            raise RuntimeError(f"EIA answered {resp.status if resp else 'nothing'}")
        rows = page.evaluate(_JS)
        browser.close()
    dates, vals = [], []
    for year, mmdd, val in rows:
        dates.append(pd.Timestamp(f"{year}-{mmdd.replace('/', '-')}"))
        vals.append(float(val))
    s = pd.Series(vals, index=pd.DatetimeIndex(dates, name="Week_End"), name="Stocks").sort_index()
    if len(s) < 1000:
        raise RuntimeError(f"only {len(s)} weeks parsed")
    return s[~s.index.duplicated(keep="last")]


def load(path=INV_FILE):
    if not os.path.exists(path):
        return pd.Series(dtype=float, name="Stocks")
    return pd.read_csv(path, index_col="Week_End", parse_dates=True)["Stocks"]


def update(path=INV_FILE, channel=None):
    stored = load(path)
    new = fetch_eia(channel)
    merged = pd.concat([stored, new]) if len(stored) else new
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    merged.index.name, merged.name = "Week_End", "Stocks"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    merged.to_frame().to_csv(path, float_format="%.0f", lineterminator="\n")
    return stored, merged


def release_dates(week_end):
    """Wednesday after the week end, or Thursday if a federal holiday falls Monday-Wednesday."""
    hol = USFederalHolidayCalendar().holidays(week_end.min(), week_end.max() + pd.Timedelta(days=14))
    wed = week_end + pd.Timedelta(days=5)
    delayed = [bool(((hol >= d - pd.Timedelta(days=2)) & (hol <= d)).any()) for d in wed]
    return wed + pd.to_timedelta(np.where(delayed, 1, 0), unit="D")


def weekly_features(stocks):
    """Stationary weekly signals, indexed by release date."""
    s = stocks.dropna()
    chg = s.pct_change()
    wk = s.index.isocalendar().week.clip(upper=52).values
    df = pd.DataFrame({"Stocks": s.values, "Chg": chg.values, "Week": wk}, index=s.index)
    season_chg, season_lvl = [], []
    for i, (d, w) in enumerate(zip(df.index, df["Week"])):
        past = df[(df["Week"] == w) & (df.index < d) & (df.index >= d - pd.DateOffset(years=5, days=3))]
        season_chg.append(past["Chg"].mean() if len(past) >= 3 else np.nan)
        season_lvl.append(past["Stocks"].mean() if len(past) >= 3 else np.nan)
    out = pd.DataFrame({
        "Inv_Chg": df["Chg"],                                        # weekly % change in stocks
        "Inv_Chg_vs_Season": df["Chg"] - np.array(season_chg),       # change vs the usual change that week
        "Inv_Dev_5y": df["Stocks"] / np.array(season_lvl) - 1,       # stocks vs 5-year same-week average
    }, index=df.index)
    out.index = release_dates(out.index)
    out.index.name = "Release"
    return out


def attach(daily, stocks=None):
    """Add the inventory features to a daily frame, each value from its release day onward."""
    stocks = load() if stocks is None else stocks
    d = daily.copy()
    if stocks.empty:
        for c in INV_FEATURES:
            d[c] = np.nan
        return d
    wf = weekly_features(stocks).sort_index()
    wf["Release_Date"] = wf.index
    left = pd.DataFrame({"Date": d.index.values})
    m = pd.merge_asof(left, wf, left_on="Date", right_index=True, direction="backward",
                      tolerance=pd.Timedelta(days=STALE_DAYS))
    for c in ["Inv_Chg", "Inv_Chg_vs_Season", "Inv_Dev_5y"]:
        d[c] = m[c].values
    d["Inv_Release_Day"] = (m["Release_Date"].values == m["Date"].values).astype(float)
    d.loc[m["Release_Date"].isna().values, "Inv_Release_Day"] = np.nan
    return d


if __name__ == "__main__":
    import sys
    before, after = update(channel=sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"{len(before)} weeks before, {len(after)} now, last week ending {after.index.max().date()}")
