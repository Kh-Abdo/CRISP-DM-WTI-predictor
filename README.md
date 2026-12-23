# WTI Crude Oil - Next-Day Predictor (Streamlit)

Live dashboard: XGBoost / LSTM forecast of the next-day WTI log return (v2: stationary features, retrained Dec 2026).
App: https://crisp-dm-wti-predictor.streamlit.app/
Project page: https://kh-abdo.github.io/CRISP-DM-WTI-predictor/ (source in `docs/`, served by GitHub Pages)

- Entry point: `app.py`
- Features: `features.py`, the one feature builder used by both training and the app (19 stationary
  features; the April 2020 negative-price period is masked).
- Models: `models/`. XGBoost is stored as JSON, scalers as plain numbers in `scalers.json`, and the LSTM runs in
  plain NumPy (`lstm_numpy.py`, weights in `models/lstm_weights.npz`), so the app needs neither TensorFlow nor
  scikit-learn. `models/eval_metrics.json` holds the walk-forward results, baselines and significance tests.
- Data: `data/market.csv` holds every trading day since 2000. `data_store.py` downloads only the days after
  the last stored date, cleans them and appends them.
- Research only. Not financial advice.

## Automatic jobs (GitHub Actions)

- `update-data.yml`: Monday to Friday at 22:30 UTC, adds the newest days to `data/market.csv` and commits it.
- `keep-awake.yml`: every 4 hours, opens the app, waits for the dashboard and stays a minute, so it rarely sleeps.

Both can be started by hand from the repository's **Actions** tab.

## Retraining

`python train_v2.py` (needs TensorFlow, scikit-learn, statsmodels, scipy and xgboost; training only)
reruns the 5-fold walk-forward test of XGBoost, LSTM, SVR and ARIMAX on `data/market.csv`, compares them
with three baselines (predict 0, always up, buy and hold), refits XGBoost and the LSTM on all data and
rewrites everything in `models/`.
