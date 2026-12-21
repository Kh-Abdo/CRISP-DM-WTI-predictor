"""LSTM inference in plain NumPy, so the app does not need TensorFlow.

The trained Keras model (models/lstm_model.keras) is
    LSTM(64, return_sequences=True) -> Dropout -> LSTM(32) -> Dropout -> Dense(16, tanh) -> Dense(1)
Dropout does nothing at prediction time. The weights are exported once to models/lstm_weights.npz
with:  python lstm_numpy.py export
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
    xw = x @ kernel + bias                       # input part for every step at once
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
        h = _lstm(x, w["l1_kernel"], w["l1_recurrent"], w["l1_bias"], True)
        h = _lstm(h, w["l2_kernel"], w["l2_recurrent"], w["l2_bias"], False)
        h = np.tanh(h @ w["d1_kernel"] + w["d1_bias"])
        return h @ w["d2_kernel"] + w["d2_bias"]


def export(keras_path="models/lstm_model.keras", out=WEIGHTS):
    """Read the weights straight out of the .keras file (a zip holding an HDF5 file)."""
    import io, zipfile
    import h5py
    with zipfile.ZipFile(keras_path) as z:
        f = h5py.File(io.BytesIO(z.read("model.weights.h5")), "r")
        g = lambda p: np.array(f[p])
        np.savez(out,
                 l1_kernel=g("layers/lstm/cell/vars/0"),   l1_recurrent=g("layers/lstm/cell/vars/1"),
                 l1_bias=g("layers/lstm/cell/vars/2"),
                 l2_kernel=g("layers/lstm_1/cell/vars/0"), l2_recurrent=g("layers/lstm_1/cell/vars/1"),
                 l2_bias=g("layers/lstm_1/cell/vars/2"),
                 d1_kernel=g("layers/dense/vars/0"),       d1_bias=g("layers/dense/vars/1"),
                 d2_kernel=g("layers/dense_1/vars/0"),     d2_bias=g("layers/dense_1/vars/1"))
    print("saved", out)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["export"]:
        export()
