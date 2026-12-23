"""Retrain every model on the v2 (stationary) feature set and write the app's artefacts.

Follows the notebook's Phase 4/5 v2 method, run on the stored history (data/market.csv):
  * 5-fold walk-forward validation, the same test dates for every model
  * XGBoost, LSTM, SVR and ARIMAX, compared with three baselines (predict 0, always up, buy and hold)
  * significance tests (binomial for the hit ratio, Diebold-Mariano against the zero forecast)
  * Sharpe and drawdown before and after trading costs
  * final XGBoost and LSTM refitted on ALL data (the old LSTM stopped in mid-2023)

Needs TensorFlow/Keras, scikit-learn, statsmodels, scipy and xgboost (training only; the app needs none
of the heavy ones). Run from the repo folder:   python train_v2.py
"""
import json, os, warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVR

import data_store
from features import BASE_FEATURES, FEATURES as ALL_FEATURES, build_features, target

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
MODELS = "models"
SEED, N_SPLITS, VAL_FRAC, TIME_STEPS = 42, 5, 0.15, 30
ANN, COST = 252, 0.0003        # trading cost per position change: 0.03% (log-return units)
CLIP = 5.0                     # LSTM inputs are clipped at +/-5 standard deviations (fat tails)
np.random.seed(SEED)

# ── Data ─────────────────────────────────────────────────────
# The deployed models use the 19 v2 features. FEATURE_SET=extended reruns the evaluation with the 9 extra
# oil-market features (OVX, Brent spread, inventories) on the SAME rows and folds, writes
# models/eval_metrics_extended.json and saves no model. In Dec 2026 the extra features made every model
# slightly worse, so they are not deployed.
FEATURE_SET = os.environ.get("FEATURE_SET", "base")
raw = data_store.load_all()
feat = build_features(raw)
data = feat[ALL_FEATURES].join(target(raw)).dropna()     # rows where every feature exists (from 2007)
FEATURES = ALL_FEATURES if FEATURE_SET == "extended" else BASE_FEATURES
X, y = data[FEATURES], data["Target_Return"]
dates = X.index
print(f"Data: {len(X)} rows x {len(FEATURES)} features, {dates.min().date()} to {dates.max().date()}")


# ── Metrics ──────────────────────────────────────────────────
def metrics(t, p):
    t, p = np.asarray(t, float), np.asarray(p, float)
    e = t - p
    pos = np.sign(p)
    strat = pos * t
    trades = np.abs(np.diff(np.r_[0.0, pos]))           # 0 = hold, 1 = open/close, 2 = flip
    net = strat - trades * COST

    def sharpe(s):
        return float(s.mean() / s.std() * np.sqrt(ANN)) if s.std() > 0 else None

    def max_dd(s):
        cum = np.exp(np.cumsum(s))
        return float((cum / np.maximum.accumulate(np.r_[1.0, cum])[1:] - 1).min())

    hit = float(np.mean(np.sign(t) == np.sign(p)))
    return dict(mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
                r2=float(1 - (e ** 2).sum() / ((t - t.mean()) ** 2).sum()), hit=hit,
                sharpe=sharpe(strat), max_dd=max_dd(strat),
                sharpe_net=sharpe(net), max_dd_net=max_dd(net), n=int(len(t)))


def significance(t, p):
    """Is the model better than chance / than predicting 0?"""
    t, p = np.asarray(t, float), np.asarray(p, float)
    n = len(t)
    k = int(np.sum(np.sign(t) == np.sign(p)))
    up = float(np.mean(t > 0))
    hit_p = float(stats.binomtest(k, n, 0.5, alternative="greater").pvalue)
    hit_vs_long_p = float(stats.binomtest(k, n, max(up, 1 - up), alternative="greater").pvalue)
    d = (t - p) ** 2 - t ** 2                          # loss difference vs the zero forecast
    dm = d.mean() / (d.std(ddof=1) / np.sqrt(n))
    dm_p = float(stats.norm.cdf(dm))                   # one-sided: small p = model beats zero
    return dict(hit_p=hit_p, hit_vs_always_long_p=hit_vs_long_p, dm_stat=float(dm), dm_p=dm_p)


# ── Walk-forward folds (on rows, shared by every model) ──────
folds = list(TimeSeriesSplit(n_splits=N_SPLITS).split(X))
OOS = {m: [] for m in ["XGBoost", "LSTM", "SVR", "ARIMAX"]}

# XGBoost -----------------------------------------------------
XGB_PARAMS = dict(n_estimators=1000, learning_rate=0.02, max_depth=3, min_child_weight=10,
                  subsample=0.7, colsample_bytree=0.7, reg_lambda=10.0, reg_alpha=0.0,
                  objective="reg:pseudohubererror", huber_slope=0.02, eval_metric="rmse",
                  tree_method="hist", early_stopping_rounds=50, random_state=SEED, verbosity=0)
xgb_iters = []
for k, (tr, te) in enumerate(folds):
    sc = MinMaxScaler().fit(X.iloc[tr])
    n_val = max(int(len(tr) * VAL_FRAC), 1)
    tr_in, va = tr[:-n_val], tr[-n_val:]
    m = xgb.XGBRegressor(**XGB_PARAMS, base_score=float(y.iloc[tr_in].median()))
    m.fit(sc.transform(X.iloc[tr_in]), y.iloc[tr_in],
          eval_set=[(sc.transform(X.iloc[va]), y.iloc[va])], verbose=False)
    xgb_iters.append(int(m.best_iteration))
    p = m.predict(sc.transform(X.iloc[te]), iteration_range=(0, m.best_iteration + 1))
    OOS["XGBoost"].append(pd.Series(p, index=dates[te]))
    print(f"XGBoost fold {k + 1}: trees={m.best_iteration + 1}")

# LSTM --------------------------------------------------------
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.regularizers import l2

tf.keras.utils.set_random_seed(SEED)


def build_lstm():
    reg = l2(1e-3)
    net = Sequential([Input(shape=(TIME_STEPS, len(FEATURES))),
                      LSTM(32, kernel_regularizer=reg), Dropout(0.4),
                      Dense(16, activation="tanh", kernel_regularizer=reg), Dropout(0.3),
                      Dense(1)])
    net.compile(optimizer=tf.keras.optimizers.Adam(1e-3, clipnorm=1.0), loss=tf.keras.losses.Huber(1.0))
    return net


Xv = X.values
# Window ending on row j covers rows j-T+1..j; skipped when it straddles the masked April 2020 gap
seq_end = np.array([j for j in range(TIME_STEPS - 1, len(X))
                    if (dates[j] - dates[j - TIME_STEPS + 1]).days <= 60])


def windows(rows):
    return np.stack([Xv[j - TIME_STEPS + 1:j + 1] for j in rows])


def lstm_scalers(rows):
    mu = Xv[rows].mean(0); sd = Xv[rows].std(0); sd[sd == 0] = 1
    ym, ys = float(y.values[rows].mean()), float(y.values[rows].std())
    return mu, sd, ym, ys


def scale_x(W, mu, sd):
    return np.clip((W - mu) / sd, -CLIP, CLIP).astype("float32")


lstm_epochs = []
for k, (tr, te) in enumerate(folds):
    tr_end = seq_end[np.isin(seq_end, tr)]
    te_end = seq_end[np.isin(seq_end, te)]
    n_val = max(int(len(tr_end) * VAL_FRAC), 1)
    fit_end, val_end = tr_end[:-(n_val + TIME_STEPS)], tr_end[-n_val:]   # purge gap between them
    mu, sd, ym, ys = lstm_scalers(tr)
    tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(SEED)
    net = build_lstm()
    es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    h = net.fit(scale_x(windows(fit_end), mu, sd), (y.values[fit_end] - ym) / ys,
                validation_data=(scale_x(windows(val_end), mu, sd), (y.values[val_end] - ym) / ys),
                epochs=100, batch_size=64, verbose=0, callbacks=[es])
    best = int(np.argmin(h.history["val_loss"]) + 1)
    lstm_epochs.append(best)
    p = net.predict(scale_x(windows(te_end), mu, sd), verbose=0).ravel() * ys + ym
    OOS["LSTM"].append(pd.Series(p, index=dates[te_end]))
    print(f"LSTM fold {k + 1}: best epoch={best}")

# SVR ---------------------------------------------------------
for k, (tr, te) in enumerate(folds):
    svr = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=0.5, epsilon=0.002, gamma="scale"))
    svr.fit(X.iloc[tr], y.iloc[tr])
    OOS["SVR"].append(pd.Series(svr.predict(X.iloc[te]), index=dates[te]))
print("SVR done")

# ARIMAX ------------------------------------------------------
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller

arimax_routes = []
for k, (tr, te) in enumerate(folds):
    ytr, yte = y.iloc[tr].values, y.iloc[te].values
    try:
        diffed = [c for c in FEATURES if adfuller(X.iloc[tr][c].values, maxlag=10)[1] > 0.05]
        Z = X.copy()
        if diffed:
            Z[diffed] = Z[diffed].diff()
        Z = Z.fillna(0.0)
        zs = StandardScaler().fit(Z.iloc[tr])
        Ztr, Zte = zs.transform(Z.iloc[tr]), zs.transform(Z.iloc[te])
        res = sm.tsa.SARIMAX(ytr, exog=Ztr, order=(1, 0, 1), trend="c").fit(disp=False, maxiter=200)
        ext = res.append(yte, exog=Zte, refit=False)
        p = np.asarray(ext.get_prediction(start=len(ytr), end=len(ytr) + len(yte) - 1).predicted_mean)
        if not np.all(np.isfinite(p)):
            raise ValueError("non-finite")
        route = "SARIMAX(1,0,1) + exog"
    except Exception as e:
        p, route = np.full(len(yte), ytr.mean()), f"mean-only ({type(e).__name__})"
    arimax_routes.append(route)
    OOS["ARIMAX"].append(pd.Series(p, index=dates[te]))
    print(f"ARIMAX fold {k + 1}: {route}")

# ── Evaluation on dates shared by every model ────────────────
pooled = {m: pd.concat(v).sort_index() for m, v in OOS.items()}
common = pooled["LSTM"].index
for s in pooled.values():
    common = common.intersection(s.index)
last_idx = OOS["LSTM"][-1].index.intersection(common)


def evaluate(idx):
    t = y.loc[idx].values
    res = {m: metrics(t, pooled[m].loc[idx].values) for m in pooled}
    base = {"Predict 0": metrics(t, np.zeros_like(t)),
            "Always up": metrics(t, np.ones_like(t)),
            "Buy and hold": metrics(t, np.ones_like(t))}
    base["Predict 0"].update(hit=float(np.mean(t > 0)), sharpe=None, max_dd=None, sharpe_net=None,
                             max_dd_net=None)   # a zero forecast has no direction or position
    base["Always up"].update(mae=None, rmse=None, r2=None, sharpe=None, max_dd=None, sharpe_net=None,
                             max_dd_net=None)
    base["Buy and hold"].update(mae=None, rmse=None, r2=None, hit=None)
    base["Buy and hold"]["sharpe_net"], base["Buy and hold"]["max_dd_net"] = \
        base["Buy and hold"]["sharpe"], base["Buy and hold"]["max_dd"]          # one trade only
    sig = {m: significance(t, pooled[m].loc[idx].values) for m in pooled}
    return res, base, sig


pooled_m, pooled_base, pooled_sig = evaluate(common)
last_m, last_base, last_sig = evaluate(last_idx)

# Winner: rank-sum over pooled MAE, RMSE, R², hit, Sharpe (notebook rule)
rank = {m: 0.0 for m in ["XGBoost", "LSTM"]}
for key, lower in [("mae", True), ("rmse", True), ("r2", False), ("hit", False), ("sharpe", False)]:
    vals = pd.Series({m: pooled_m[m][key] for m in rank})
    for m, r in vals.rank(ascending=lower).items():
        rank[m] += r
winner = min(rank, key=lambda m: (rank[m], pooled_m[m]["rmse"]))

if FEATURE_SET == "extended":
    json.dump({"features": FEATURES, "test_window": {"start": str(common.min().date()),
               "end": str(common.max().date()), "n": int(len(common))},
               "pooled": pooled_m, "pooled_significance": pooled_sig, "last_fold": last_m},
              open(f"{MODELS}/eval_metrics_extended.json", "w"), indent=2)
    print(pd.DataFrame(pooled_m).T[["mae", "rmse", "r2", "hit", "sharpe", "max_dd"]].to_string(
        float_format=lambda v: f"{v:.4f}"))
    raise SystemExit(0)

# ── Final models on ALL data ──────────────────────────────────
x_scaler = MinMaxScaler().fit(X)
n_trees = int(np.clip(np.median(xgb_iters) + 1, 50, 1000))
final_xgb = xgb.XGBRegressor(**{k: v for k, v in XGB_PARAMS.items() if k != "early_stopping_rounds"},
                             base_score=float(y.median()))
final_xgb.set_params(n_estimators=n_trees)
final_xgb.fit(x_scaler.transform(X), y)
final_xgb.save_model(f"{MODELS}/xgboost_model.json")

all_rows = np.arange(len(X))
mu, sd, ym, ys = lstm_scalers(all_rows)
n_epochs = int(max(np.median(lstm_epochs), 5))
tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(SEED)
final_lstm = build_lstm()
final_lstm.fit(scale_x(windows(seq_end), mu, sd), (y.values[seq_end] - ym) / ys,
               epochs=n_epochs, batch_size=64, verbose=0)
final_lstm.save(f"{MODELS}/lstm_model.keras")

lstm_layer, dense1, dense2 = [l for l in final_lstm.layers if l.weights]
k_, r_, b_ = [w.numpy() for w in lstm_layer.weights]
np.savez(f"{MODELS}/lstm_weights.npz", l1_kernel=k_, l1_recurrent=r_, l1_bias=b_,
         d1_kernel=dense1.weights[0].numpy(), d1_bias=dense1.weights[1].numpy(),
         d2_kernel=dense2.weights[0].numpy(), d2_bias=dense2.weights[1].numpy())

# Check: the NumPy copy must give the same predictions as Keras
from lstm_numpy import NumpyLSTM
chk = scale_x(windows(seq_end[-200:]), mu, sd)
diff = np.abs(NumpyLSTM(f"{MODELS}/lstm_weights.npz").predict(chk).ravel()
              - final_lstm.predict(chk, verbose=0).ravel()).max()
print(f"NumPy LSTM vs Keras, max difference: {diff:.2e}")
assert diff < 1e-4

json.dump({"features": FEATURES,
           "xgb_minmax": {"min": x_scaler.data_min_.tolist(), "range": x_scaler.data_range_.tolist()},
           "lstm": {"mean": mu.tolist(), "std": sd.tolist(), "y_mean": ym, "y_std": ys, "clip": CLIP}},
          open(f"{MODELS}/scalers.json", "w"), indent=2)
json.dump(FEATURES, open(f"{MODELS}/feature_names.json", "w"))

imp = pd.Series(final_xgb.get_booster().get_score(importance_type="gain"))
imp.index = [FEATURES[int(k[1:])] if k.startswith("f") and k[1:].isdigit() else k for k in imp.index]
importance = (imp / imp.sum()).sort_values(ascending=False).round(4).to_dict()
base_file = f"{MODELS}/eval_metrics_extended.json"
comparison = None
if os.path.exists(base_file):
    b = json.load(open(base_file))
    if b["test_window"]["n"] == len(common):
        comparison = {"note": "same rows and folds, 28 features (19 + OVX, Brent spread, inventories)",
                      "pooled": b["pooled"],
                      "pooled_significance": b["pooled_significance"], "last_fold": b["last_fold"]}

cv_avg = {m: {k: float(np.mean([metrics(y.loc[s.index].values, s.values)[k] for s in OOS[m]]))
              for k in ("mae", "rmse", "r2", "hit")} for m in OOS}
ev = {
    "version": "v2",
    "selected_winner": winner,
    "winner_rule": "lowest rank-sum over pooled MAE, RMSE, R2, hit ratio and Sharpe (XGBoost vs LSTM)",
    "time_steps": TIME_STEPS, "annualization": ANN, "trading_cost": COST,
    "data": {"start": str(dates.min().date()), "end": str(dates.max().date()), "rows": int(len(X))},
    "test_window": {"start": str(common.min().date()), "end": str(common.max().date()), "n": int(len(common))},
    "last_fold_window": {"start": str(last_idx.min().date()), "end": str(last_idx.max().date()),
                         "n": int(len(last_idx))},
    "pooled": pooled_m, "pooled_baselines": pooled_base, "pooled_significance": pooled_sig,
    "last_fold": last_m, "last_fold_baselines": last_base, "last_fold_significance": last_sig,
    "cv_avg": cv_avg,
    "with_extra_oil_features": comparison,
    "xgboost_feature_importance_gain": importance,
    "final_models": {"xgboost_trees": n_trees, "lstm_epochs": n_epochs,
                     "trained_on": f"{dates.min().date()} to {dates.max().date()}",
                     "arimax_routes": arimax_routes},
}
json.dump(ev, open(f"{MODELS}/eval_metrics.json", "w"), indent=2)

# ── Report ───────────────────────────────────────────────────
pd.set_option("display.width", 160)
cols = ["mae", "rmse", "r2", "hit", "sharpe", "max_dd", "sharpe_net", "max_dd_net"]
for title, m, b, s in [("POOLED out-of-sample", pooled_m, pooled_base, pooled_sig),
                       ("LAST fold", last_m, last_base, last_sig)]:
    print(f"\n== {title} ==")
    print(pd.DataFrame({**m, **b}).T[cols].to_string(float_format=lambda v: f"{v:.4f}"))
    print(pd.DataFrame(s).T.to_string(float_format=lambda v: f"{v:.3f}"))
print("\nXGBoost gain importance (top 12):", dict(list(importance.items())[:12]))
if comparison:
    print("\n== Same rows WITH the extra oil features (pooled) ==")
    print(pd.DataFrame(comparison["pooled"]).T[["mae", "rmse", "r2", "hit", "sharpe", "max_dd"]].to_string(
        float_format=lambda v: f"{v:.4f}"))
print(f"\nWinner: {winner}  (rank-sum {rank})   final XGBoost trees={n_trees}, LSTM epochs={n_epochs}")
