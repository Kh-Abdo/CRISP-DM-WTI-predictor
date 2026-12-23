"""LSTM inference in plain NumPy, so the app does not need TensorFlow.

The v2 network (train_v2.py) is   LSTM(32) -> Dropout -> Dense(16, tanh) -> Dropout -> Dense(1).
Dropout does nothing at prediction time. train_v2.py writes the weights to models/lstm_weights.npz
and checks that this code gives the same predictions as Keras.
Weight files with a second LSTM layer (l2_*) are supported too.
"""
import numpy as np

WEIGHTS = "models/lstm_weights.npz"


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _lstm(x, kernel, recurrent, bias, return_sequences):
    """x: (batch, time, features). Keras gate order: input, forget, cell, output."""
    batch, steps, _ = x.shape
    units = recurrent.shape[0]
    h = np.zeros((batch, units), dtype=np.float32)
    c = np.zeros((batch, units), dtype=np.float32)
    xw = x @ kernel + bias
    outs = []
    for t in range(steps):
        z = xw[:, t, :] + h @ recurrent
        i = _sigmoid(z[:, :units])
        f = _sigmoid(z[:, units:2 * units])
        g = np.tanh(z[:, 2 * units:3 * units])
        o = _sigmoid(z[:, 3 * units:])
        c = f * c + i * g
        h = o * np.tanh(c)
        if return_sequences:
            outs.append(h)
    return np.stack(outs, axis=1) if return_sequences else h


class NumpyLSTM:
    def __init__(self, path=WEIGHTS):
        self.w = {k: v.astype(np.float32) for k, v in np.load(path).items()}

    def predict(self, x, verbose=0):
        w = self.w
        x = np.asarray(x, dtype=np.float32)
        two = "l2_kernel" in w
        h = _lstm(x, w["l1_kernel"], w["l1_recurrent"], w["l1_bias"], return_sequences=two)
        if two:
            h = _lstm(h, w["l2_kernel"], w["l2_recurrent"], w["l2_bias"], False)
        h = np.tanh(h @ w["d1_kernel"] + w["d1_bias"])
        return h @ w["d2_kernel"] + w["d2_bias"]
