
import streamlit as st
import pandas as pd
import numpy as np
import json, math
import xgboost as xgb
from features import build_features as v2_features
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="WTI Price Predictor", page_icon="🛢️", layout="wide")

MODELS_DIR = "models"
SELECTABLE = ["LSTM", "XGBoost"]
COLORS     = {"XGBoost": "steelblue", "LSTM": "darkorange", "SVR": "green", "ARIMAX": "firebrick"}

# ── Artefacts ────────────────────────────────────────────────
def models_version():
    """Changes whenever a model file changes, so a push with new models is never served from the old cache."""
    import hashlib, os
    h = hashlib.sha1()
    for f in sorted(os.listdir(MODELS_DIR)):
        with open(os.path.join(MODELS_DIR, f), "rb") as fh:
            h.update(f.encode()); h.update(fh.read())
    return h.hexdigest()

@st.cache_resource
def load_artifacts(version):
    art = {}
    with open(f"{MODELS_DIR}/feature_names.json") as f:
        art["features"] = json.load(f)
    with open(f"{MODELS_DIR}/eval_metrics.json") as f:
        art["eval"] = json.load(f)
    with open(f"{MODELS_DIR}/scalers.json") as f:
        art["scalers"] = json.load(f)              # plain numbers: no pickles, no scikit-learn needed
    art["xgb"] = xgb.XGBRegressor()
    art["xgb"].load_model(f"{MODELS_DIR}/xgboost_model.json")
    art["lstm"], art["lstm_error"] = None, None
    try:
        # Plain-NumPy copy of models/lstm_model.keras: same weights, no TensorFlow needed.
        from lstm_numpy import NumpyLSTM
        art["lstm"] = NumpyLSTM(f"{MODELS_DIR}/lstm_weights.npz")
    except Exception as e:
        art["lstm"], art["lstm_error"] = None, str(e)
    return art

art        = load_artifacts(models_version())
FEATURES   = art["features"]
EVAL       = art["eval"]
LF         = EVAL.get("pooled", EVAL.get("last_fold", {}))     # pooled walk-forward results (all folds)
BASE       = EVAL.get("pooled_baselines", {})
SIG        = EVAL.get("pooled_significance", {})
TIME_STEPS = int(EVAL.get("time_steps", 30))

def is_num(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))

# ── Sidebar ──────────────────────────────────────────────────
st.sidebar.title("⚙️ Settings")
available = [m for m in SELECTABLE if m == "XGBoost" or art["lstm"] is not None]
if art["lstm"] is None:
    st.sidebar.warning("LSTM could not be loaded - XGBoost only. " + str(art["lstm_error"])[:120])
default_winner = EVAL.get("selected_winner", "LSTM")
default_idx    = available.index(default_winner) if default_winner in available else 0

MODEL_NAME = st.sidebar.radio("Primary model", available, index=default_idx,
                              help="Drives the KPIs, metrics and scenario tool. Default = winner chosen in Phase 5.")
OTHER_NAME = next((m for m in available if m != MODEL_NAME), None)

lookback_days = st.sidebar.slider("Lookback period (days for charts)", 30, 365, 90)
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Model**: {MODEL_NAME}" + (" (Phase 5 winner)" if MODEL_NAME == default_winner else ""))
st.sidebar.markdown("**Target**: Next-day WTI log return")
st.sidebar.markdown(f"**Features**: {len(FEATURES)} technical + macro (stationary)")
if MODEL_NAME == "LSTM":
    st.sidebar.markdown(f"**Sequence length**: {TIME_STEPS} days")
tw = EVAL.get("test_window")
if tw:
    st.sidebar.caption(f"Backtest window: {tw['start']} to {tw['end']} ({tw['n']} days)")
dw = EVAL.get("data")
if dw:
    st.sidebar.caption(f"Models trained on {dw['start']} to {dw['end']}")

st.title("🛢️ WTI Crude Oil — Next-Day Price Predictor")
st.caption(f"CRISP-DM Project | Primary model: {MODEL_NAME} | Macro drivers + technicals")
st.markdown("---")

# ── Live data ────────────────────────────────────────────────
# The full history is stored in data/market.csv (updated every weekday by a GitHub Action).
# Here we only download the days after the last stored date, then keep the result for 1 hour.
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_data():
    import data_store
    return data_store.update()

with st.spinner("Loading market data..."):
    df = fetch_data()
st.sidebar.caption(f"Data: {len(df):,} trading days, {df.index.min():%Y} to {df.index.max():%d %b %Y}")

# ── Feature engineering (v2: same code as training, see features.py) ─────
@st.cache_data(ttl=3600, show_spinner=False)
def build_features(df):            # cached, so moving a slider does not recompute 20+ years of features
    return v2_features(df).dropna(subset=FEATURES)

df_fe     = build_features(df)
feat_hist = df_fe[FEATURES]          # raw (unscaled) feature history, most recent row last

# ── Model-aware prediction ───────────────────────────────────
def predict_next_return(model_name, hist, override=None):
    hist = hist.copy()
    if override is not None:                       # scenario: overwrite the latest row
        hist.iloc[-1, :] = [override[f] for f in FEATURES]
    sc = art["scalers"]
    if model_name == "XGBoost":
        mm = sc["xgb_minmax"]
        x = (hist.tail(1).values - np.array(mm["min"])) / np.array(mm["range"])
        return float(art["xgb"].predict(x)[0])
    ls  = sc["lstm"]
    seq = (hist.tail(TIME_STEPS).values - np.array(ls["mean"])) / np.array(ls["std"])
    seq = np.clip(seq, -ls["clip"], ls["clip"]).reshape(1, TIME_STEPS, len(FEATURES))
    p   = float(art["lstm"].predict(seq, verbose=0).ravel()[0])
    return p * ls["y_std"] + ls["y_mean"]

def direction_label(r):
    return "📈 UP" if r > 0 else "📉 DOWN"

pred_return  = predict_next_return(MODEL_NAME, feat_hist)
last_price   = float(df["WTI_Close"].iloc[-1])
target_price = last_price * math.exp(pred_return)

pred_other = None
if OTHER_NAME is not None:
    try:
        pred_other = predict_next_return(OTHER_NAME, feat_hist)
    except Exception:
        pred_other = None

# ── KPIs (selected model) ────────────────────────────────────
st.subheader(f"🎯 {MODEL_NAME} — Next-Day Forecast")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Current WTI Price",     f"${last_price:.2f}")
c2.metric("Next-Day Direction",    direction_label(pred_return))
c3.metric("Predicted Log Return",  f"{pred_return * 100:.4f}%")
c4.metric("Estimated Target Price", f"${target_price:.2f}")

# ── Backtest metrics (selected model, delta vs the other) ────
st.subheader(f"🧪 {MODEL_NAME} — Backtest Metrics (walk-forward, out-of-sample)")
SPECS = [  # key, label, value formatter, delta formatter, lower-is-better
    ("mae",    "MAE",         lambda v: f"{v:.6f}",   lambda d: f"{d:+.6f}",        True),
    ("hit",    "Hit Ratio",   lambda v: f"{v:.2%}",   lambda d: f"{d * 100:+.2f} pts", False),
    ("sharpe", "Sharpe Ratio", lambda v: f"{v:.2f}",  lambda d: f"{d:+.2f}",        False),
    ("r2",     "R²",          lambda v: f"{v:.4f}",   lambda d: f"{d:+.4f}",        False),
]
mcols = st.columns(4)
for col, (key, label, fv, fd, lower_better) in zip(mcols, SPECS):
    v = LF.get(MODEL_NAME, {}).get(key)
    o = LF.get(OTHER_NAME, {}).get(key) if OTHER_NAME else None
    if not is_num(v):
        col.metric(label, "n/a")
        continue
    if is_num(o):
        col.metric(label, fv(v), delta=f"{fd(v - o)} vs {OTHER_NAME}",
                   delta_color="inverse" if lower_better else "normal")
    else:
        col.metric(label, fv(v))

z, up, bh = BASE.get("Predict 0", {}), BASE.get("Always up", {}), BASE.get("Buy and hold", {})
if z:
    sig = SIG.get(MODEL_NAME, {})
    st.caption(
        f"Baselines on the same days: predict 0 → MAE {z['mae']:.6f}, R² {z['r2']:.4f}; "
        f"always up → hit {up['hit']:.2%}; buy and hold → Sharpe {bh['sharpe']:.2f}. "
        f"Hit ratio p-value vs 50%: {sig.get('hit_p', float('nan')):.2f}; "
        f"Diebold-Mariano p-value vs predicting 0: {sig.get('dm_p', float('nan')):.2f} "
        "(below 0.05 would mean a real edge). Sharpe is before costs.")

# ── Other model + agreement ──────────────────────────────────
if pred_other is not None:
    agree = (pred_return > 0) == (pred_other > 0)
    msg = (f"{OTHER_NAME} says {direction_label(pred_other)} "
           f"({pred_other * 100:.4f}%) - " + ("models **agree** on direction." if agree
                                              else "models **disagree** on direction."))
    (st.info if agree else st.warning)(msg)

with st.expander("🆚 Model comparison table (all models and baselines, walk-forward)", expanded=False):
    rows = {n: LF[n] for n in ["XGBoost", "LSTM", "SVR", "ARIMAX"] if n in LF}
    rows.update({f"Baseline: {n}": v for n, v in BASE.items()})
    tbl = pd.DataFrame(rows).T.rename(columns={"mae": "MAE", "rmse": "RMSE", "r2": "R²",
                                                "hit": "Hit Ratio", "sharpe": "Sharpe",
                                                "max_dd": "Max DD", "sharpe_net": "Sharpe after costs",
                                                "max_dd_net": "Max DD after costs"})
    tbl = tbl.drop(columns=[c for c in ["n"] if c in tbl.columns]).astype(float)
    tbl.index.name = "Model"
    def hl(row):
        on = "background-color: #fff3cd; color: #000000" if row.name == MODEL_NAME else ""
        return [on] * len(row)
    st.dataframe(tbl.style.apply(hl, axis=1).format("{:.4f}", na_rep="n/a"))
    fig, ax = plt.subplots(figsize=(6, 2.6))
    mae = tbl["MAE"].dropna()
    bars = ax.bar(mae.index.str.replace("Baseline: ", ""), mae, color=[COLORS.get(m, "gray") for m in mae.index])
    for b, m in zip(bars, mae.index):
        b.set_alpha(1.0 if m == MODEL_NAME else 0.35)
    ax.set_ylabel("MAE (walk-forward)"); ax.set_ylim(mae.min() * 0.95, mae.max() * 1.02); ax.grid(True, alpha=0.3, axis="y")
    st.pyplot(fig); plt.close(fig)
st.markdown("---")

# ── Charts ────────────────────────────────────────────────────
cl, cr = st.columns(2)
with cl:
    st.subheader("WTI Closing Price")
    fig, ax = plt.subplots(figsize=(7, 3))
    df["WTI_Close"].tail(lookback_days).plot(ax=ax, color="black", linewidth=1.2)
    ax.set_ylabel("USD / Barrel"); ax.grid(True, alpha=0.3)
    st.pyplot(fig); plt.close(fig)
with cr:
    st.subheader("RSI-14")
    fig, ax = plt.subplots(figsize=(7, 3))
    df_fe["RSI"].tail(lookback_days).plot(ax=ax, color="purple", linewidth=1.2)
    ax.axhline(70, color="red",   linestyle="--", alpha=0.5, label="Overbought")
    ax.axhline(30, color="green", linestyle="--", alpha=0.5, label="Oversold")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    st.pyplot(fig); plt.close(fig)

# ── Manual Scenario (selected model) ─────────────────────────
st.markdown("---")
st.subheader(f"🔧 Manual Scenario Override — {MODEL_NAME}")
with st.expander("Expand to tweak the latest feature values"):
    if MODEL_NAME == "LSTM":
        st.caption(f"Overrides the most recent day of the {TIME_STEPS}-day input sequence.")
    cols = st.columns(4)
    defaults = feat_hist.iloc[-1].to_dict()
    manual = {}
    for i, feat in enumerate(FEATURES):
        manual[feat] = cols[i % 4].number_input(feat, value=float(defaults[feat]),
                                                format="%.6f", key=f"scn_{feat}")
    if st.button("Run Scenario Prediction"):
        m_ret = predict_next_return(MODEL_NAME, feat_hist, override=manual)
        st.success(f"Scenario ({MODEL_NAME}): **{direction_label(m_ret)}** | "
                   f"Log Return: `{m_ret * 100:.4f}%`")

# ── Macro Table ───────────────────────────────────────────────
st.markdown("---")
st.subheader("📊 Live Macro Snapshot")
names = ["WTI Crude", "Gold", "S&P 500", "DXY", "VIX"]
cols_ = ["WTI_Close", "Gold_Close", "SP500_Close", "DXY_Close", "VIX_Close"]
snap = pd.DataFrame({
    "Asset":       names,
    "Last Price":  [df[c].iloc[-1] for c in cols_],
    "1-Day Chg %": [df[c].pct_change().iloc[-1] * 100 for c in cols_],
})
snap["Last Price"]  = snap["Last Price"].map("${:.2f}".format)
snap["1-Day Chg %"] = snap["1-Day Chg %"].map("{:.2f}%".format)
st.dataframe(snap, hide_index=True)

st.markdown("---")
st.caption("⚠️ For research purposes only. Not financial advice.")
