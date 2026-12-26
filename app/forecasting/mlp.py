"""
Quantile MLP (NumPy only). Same fit() / limits() steps as the quantile forest.

Inputs are the same features as the forest. Outputs are quantiles of the
volatility-scaled price change for each of the next 200 candles. Training
minimises pinball loss with Adam and stops early on a later validation period.
"""
import numpy as np

from app import progress
from app.forecasting.qrf import (COVERAGE, HEAT_LEVELS, HORIZON, SEQ_LEN,
                                 STRIDE, UP_STEPS, ControlLimitModel)

HIDDEN = 64
BATCH = 256
MAX_EPOCHS = 60
PATIENCE = 8                  # epochs without improvement before stopping
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
VALIDATION_SHARE = 0.15

_coverages = [COVERAGE] + [level / 100 for level in HEAT_LEVELS] + [0.0]   # 0.0 = median
LEVELS = np.unique(np.array([(1 - c) / 2 for c in _coverages]
                            + [(1 + c) / 2 for c in _coverages], dtype=np.float32))
Q = len(LEVELS)
SCALE = np.sqrt(np.arange(1, HORIZON + 1)).astype(np.float32)   # spread grows with time


def _forward(params, X):
    W1, b1, W2, b2, W3, b3 = params
    h1 = np.maximum(X @ W1 + b1, 0)
    h2 = np.maximum(h1 @ W2 + b2, 0)
    a = (h2 @ W3 + b3).reshape(len(X), HORIZON, Q)
    steps = a.copy()
    steps[..., 1:] = np.logaddexp(0, a[..., 1:])     # positive gaps: bands cannot cross
    return np.cumsum(steps, axis=-1), (h1, h2, a)


def _loss(q, Y):
    """Mean pinball loss."""
    error = Y[..., None] - q
    return float(np.mean(np.maximum(LEVELS * error, (LEVELS - 1) * error)))


def _gradients(params, X, Y):
    W1, b1, W2, b2, W3, b3 = params
    q, (h1, h2, a) = _forward(params, X)
    g = ((Y[..., None] < q).astype(np.float32) - LEVELS) / len(X)
    d = np.cumsum(g[..., ::-1], axis=-1)[..., ::-1].copy()
    d[..., 1:] /= 1 + np.exp(-a[..., 1:])            # derivative of softplus
    d3 = d.reshape(len(X), -1)
    d2 = (d3 @ W3.T) * (h2 > 0)
    d1 = (d2 @ W2.T) * (h1 > 0)
    return [X.T @ d1, d1.sum(axis=0), h1.T @ d2, d2.sum(axis=0),
            h2.T @ d3, d3.sum(axis=0)]


def _initial(n_features, Y, rng):
    """Start from the percentiles of all training cases, then learn the changes."""
    def layer(n_in, n_out):
        return (rng.normal(0, np.sqrt(2 / n_in), (n_in, n_out)).astype(np.float32),
                np.zeros(n_out, dtype=np.float32))

    W1, b1 = layer(n_features, HIDDEN)
    W2, b2 = layer(HIDDEN, HIDDEN)
    W3 = np.zeros((HIDDEN, HORIZON * Q), dtype=np.float32)
    base = np.quantile(Y, LEVELS, axis=0).T          # (HORIZON, Q)
    gaps = np.maximum(np.diff(base, axis=1), 1e-3)
    b3 = np.concatenate([base[:, :1], np.log(np.expm1(gaps))], axis=1)
    return [W1, b1, W2, b2, W3, b3.ravel().astype(np.float32)]


class MLPModel(ControlLimitModel):
    def fit(self, end):
        """Train only on cases whose 200-candle future was complete at `end`."""
        rows = np.arange(SEQ_LEN - 1, end - HORIZON + 1, STRIDE)
        cut = int(len(rows) * (1 - VALIDATION_SHARE))
        valid = rows[cut:]
        train = rows[rows <= valid[0] - HORIZON]     # gap: no shared futures

        mean = self.X[train].mean(axis=0)
        std = self.X[train].std(axis=0) + 1e-8
        inputs = lambda i: np.clip((self.X[i] - mean) / std, -5, 5).astype(np.float32)
        X, Y = inputs(train), self.paths[train] / SCALE
        Xv, Yv = inputs(valid), self.paths[valid] / SCALE

        rng = np.random.default_rng(0)
        params = _initial(X.shape[1], Y, rng)
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        best_loss = _loss(_forward(params, Xv)[0], Yv)
        best, waited, step = [p.copy() for p in params], 0, 0

        for epoch in range(1, MAX_EPOCHS + 1):
            progress.report(f"{progress.stage} epoch {epoch}/{MAX_EPOCHS}")
            order = rng.permutation(len(X))
            for start in range(0, len(X), BATCH):
                batch = order[start:start + BATCH]
                step += 1
                for i, grad in enumerate(_gradients(params, X[batch], Y[batch])):
                    if params[i].ndim == 2:
                        grad = grad + WEIGHT_DECAY * params[i]
                    m[i] = 0.9 * m[i] + 0.1 * grad
                    v[i] = 0.999 * v[i] + 0.001 * grad ** 2
                    m_hat = m[i] / (1 - 0.9 ** step)
                    v_hat = v[i] / (1 - 0.999 ** step)
                    params[i] = params[i] - LEARNING_RATE * m_hat / (np.sqrt(v_hat) + 1e-8)

            loss = _loss(_forward(params, Xv)[0], Yv)
            if loss < best_loss:
                best_loss, best, waited = loss, [p.copy() for p in params], 0
            else:
                waited += 1
                if waited >= PATIENCE:
                    break
        return best, mean, std

    def up_probability(self, fitted, t):
        """Read P(change > 0) from the predicted quantiles (limited to 2.5% - 97.5%)."""
        params, mean, std = fitted
        x = np.clip((self.X[t] - mean) / std, -5, 5).astype(np.float32)
        q = _forward(params, x[None, :])[0][0]
        return np.array([1 - np.interp(0.0, q[step], LEVELS) for step in UP_STEPS])

    def limits(self, fitted, t, weights=None, coverage=COVERAGE):
        """(LCL, UCL) price arrays, one value for each of the 200 candles after t."""
        params, mean, std = fitted
        x = np.clip((self.X[t] - mean) / std, -5, 5).astype(np.float32)
        q = _forward(params, x[None, :])[0][0]        # (HORIZON, Q)
        low = int(np.argmin(np.abs(LEVELS - (1 - coverage) / 2)))
        band = np.stack([q[:, low], q[:, Q - 1 - low]]) * SCALE
        return tuple(self.close[t] * np.exp(band.astype(float) * self.vol[t]))