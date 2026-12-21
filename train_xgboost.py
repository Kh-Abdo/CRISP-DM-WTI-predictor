"""Retrain the XGBoost model used by app.py.

The original models/xgboost_model.pkl (19 Oct) could not be loaded, and once its trees were
recovered they turned out to have no splits at all (gamma=0.1 is too large for daily returns),
so it predicted the same value every day. This script retrains it with the settings from the
later notebook (section 4A/4B): shallow trees, L2 regularisation, early stopping chosen by
walk-forward validation.

It reuses the exact feature code from app.py and the existing models/feature_scaler.pkl, so the
app needs no change. Run it from this folder:  python train_xgboost.py
"""
import ast, json, math, shutil
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import yfinance as yf
from sklearn.model_selection import TimeSeriesSplit

MODELS = "models"
SEED = 42
N_SPLITS, VAL_FRAC = 5, 0.15
XGB_PARAMS = dict(
    n_estimators=1000, learning_rate=0.02,
    max_depth=3, min_child_weight=10,
    subsample=0.7, colsample_bytree=0.7,
    reg_lambda=10.0, reg_alpha=0.0,
    objective="reg:squarederror", eval_metric="rmse",
    tree_method="hist", early_stopping_rounds=50,
    random_state=SEED, verbosity=0,
)

# Take engineer_features() straight from app.py, so training and the app use identical features.
src = open("app.py", encoding="utf-8").read()
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "engineer_features")
ns = {"pd": pd, "np": np, "math": math}
exec(ast.get_source_segment(src, fn), ns)
engineer_features = ns["engineer_features"]

FEATURES = json.load(open(f"{MODELS}/feature_names.json"))
scaler = joblib.load(f"{MODELS}/feature_scaler.pkl")

# Same tickers and cleaning as fetch_data() in app.py, over 20 years.
tickers = ["CL=F", "DX-Y.NYB", "^GSPC", "GC=F", "^VIX"]
raw = yf.download(tickers, period="20y", interval="1d", auto_adjust=True, progress=False)
df = pd.DataFrame()
for col in ["Open", "High", "Low", "Close", "Volume"]:
    df[f"WTI_{col}"] = raw[col]["CL=F"]
df["DXY_Close"], df["SP500_Close"] = raw["Close"]["DX-Y.NYB"], raw["Close"]["^GSPC"]
df["Gold_Close"], df["VIX_Close"] = raw["Close"]["GC=F"], raw["Close"]["^VIX"]
df = df.dropna(subset=["WTI_Close", "WTI_High", "WTI_Low"])
df = df.replace([np.inf, -np.inf], np.nan).ffill().dropna()

d = engineer_features(df)
d["Target_Return"] = d["WTI_Close_Ret"].shift(-1)          # next-day log return, what the app predicts
d = d.dropna(subset=FEATURES + ["Target_Return"])
X = pd.DataFrame(scaler.transform(d[FEATURES]), columns=FEATURES, index=d.index)
y = d["Target_Return"]
print(f"Data: {len(X)} days, {X.index.min().date()} to {X.index.max().date()}")


def metrics(t, p):
    t, p = np.asarray(t), np.asarray(p)
    mae = float(np.mean(np.abs(t - p)))
    rmse = float(np.sqrt(np.mean((t - p) ** 2)))
    r2 = float(1 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2))
    hit = float(np.mean(np.sign(t) == np.sign(p)))
    return dict(mae=mae, rmse=rmse, r2=r2, hit=hit)


folds, best_iters, last = [], [], None
for k, (tr, te) in enumerate(TimeSeriesSplit(n_splits=N_SPLITS).split(X)):
    n_val = max(int(len(tr) * VAL_FRAC), 1)
    tr_in, va = tr[:-n_val], tr[-n_val:]
    m = xgb.XGBRegressor(**XGB_PARAMS)
    m.fit(X.iloc[tr_in], y.iloc[tr_in], eval_set=[(X.iloc[va], y.iloc[va])], verbose=False)
    it = int(m.best_iteration)
    best_iters.append(it)
    p = m.predict(X.iloc[te], iteration_range=(0, it + 1))
    last = metrics(y.iloc[te], p)
    folds.append(last)
    print(f"Fold {k + 1}: trees={it + 1}  MAE={last['mae']:.5f}  R2={last['r2']:.4f}  hit={last['hit']:.2%}  "
          f"pred std={p.std():.5f}")

n_final = int(np.clip(np.median(best_iters) + 1, 50, XGB_PARAMS["n_estimators"]))
final = {k: v for k, v in XGB_PARAMS.items() if k != "early_stopping_rounds"}
final["n_estimators"] = n_final
model = xgb.XGBRegressor(**final).fit(X, y)
joblib.dump(model, f"{MODELS}/xgboost_model.pkl")
print(f"Saved {MODELS}/xgboost_model.pkl  (trees={n_final})")

# Replace the XGBoost numbers the app shows, which described the old constant model.
shutil.copy(f"{MODELS}/eval_metrics.json", f"{MODELS}/eval_metrics.before_retrain.json")
ev = json.load(open(f"{MODELS}/eval_metrics.json"))
cv = {k: float(np.mean([f[k] for f in folds])) for k in ("mae", "rmse", "r2", "hit")}
ev["last_fold"]["XGBoost"].update(last, sharpe=None, max_dd=None)  # not recomputed here
ev["cv_avg"]["XGBoost"] = cv
ev["xgboost_retrained"] = {"trees": n_final, "data_end": str(X.index.max().date()), "params": final}
json.dump(ev, open(f"{MODELS}/eval_metrics.json", "w"), indent=2)
print("Walk-forward average:", {k: round(v, 4) for k, v in cv.items()})
