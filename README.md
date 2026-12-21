# WTI Crude Oil - Next-Day Predictor (Streamlit)

Live dashboard: XGBoost / LSTM forecast of the next-day WTI log return.
App: https://crisp-dm-wti-predictor.streamlit.app/
Project page: https://kh-abdo.github.io/CRISP-DM-WTI-predictor/ (source in `docs/`, served by GitHub Pages)

- Entry point: `app.py`
- Models: `models/`. The LSTM runs in plain NumPy (`lstm_numpy.py`, weights in `models/lstm_weights.npz`),
  so the app does not install TensorFlow and starts much faster. `models/lstm_model.keras` is kept as the original.
- Data: `data/market.csv` holds every trading day since 2000. `data_store.py` downloads only the days after
  the last stored date, cleans them and appends them.
- Research only. Not financial advice.

## Automatic jobs (GitHub Actions)

- `update-data.yml`: Monday to Friday at 22:30 UTC, adds the newest days to `data/market.csv` and commits it.
- `keep-awake.yml`: every 8 hours, opens the app (and clicks "wake up" if needed) so it rarely sleeps.

Both can be started by hand from the repository's **Actions** tab.

## If you retrain the LSTM

Save the new `models/lstm_model.keras`, then run `python lstm_numpy.py export` (needs `h5py`)
to refresh `models/lstm_weights.npz`.
