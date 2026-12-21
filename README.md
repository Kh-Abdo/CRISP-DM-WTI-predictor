# WTI Crude Oil - Next-Day Predictor (Streamlit)

Live dashboard: XGBoost / LSTM forecast of the next-day WTI log return.

- Entry point: `app.py`
- Models: `models/`
- Trained with Python 3.13.15 - select the same minor version in Streamlit Cloud (Advanced settings).
- Research only. Not financial advice.

## XGBoost model, retrained December 2026

The first `models/xgboost_model.pkl` could not be loaded, and its trees had no splits (it predicted the same value every day). It was retrained with `train_xgboost.py`: same 16 features and scaler as the app, 20 years of data, walk-forward validation with early stopping. Walk-forward average: about 51% directional accuracy, R² close to 0.
