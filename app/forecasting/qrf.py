"""
Quantile regression forest (NumPy only) for control limits.

Input: features summarising the last 500 candles of close and RSI14.
Targets: the lowest and highest close over the next 200 candles, volatility scaled.
LCL / UCL are percentiles of those targets, weighted by how often past cases
share a leaf with the present (Meinshausen, 2006).
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

SEQ_LEN, HORIZON, RSI_PERIOD = 500, 200, 14
COVERAGE = 0.95                  # chance that the whole path stays inside (target)
N_TREES, MAX_DEPTH, MIN_LEAF = 60, 6, 200
MAX_FEATURES, N_BINS = 5, 32
STRIDE = 4                       # train on every 4th candle (neighbors are near duplicates)


def add_rsi(df):
    """Copy of df with an RSI14 column; rows without a value are dropped."""
    delta = df["close"].diff()
    wilder = dict(alpha=1 / RSI_PERIOD, adjust=False, min_periods=RSI_PERIOD)
    gain = delta.clip(lower=0).ewm(**wilder).mean()
    loss = (-delta.clip(upper=0)).ewm(**wilder).mean()
    out = df[["close"]].copy()
    out["rsi14"] = 100 - 100 / (1 + gain / loss)
    return out.dropna()


def _features(df, lc):
    r = lc.diff()
    vol = r.rolling(SEQ_LEN - 1).std() + 1e-8
    cols = [(lc - lc.shift(w)) / (vol * np.sqrt(w)) for w in (1, 4, 16, 50, 100, 200, 499)]
    cols += [r.rolling(w).std() / vol for w in (16, 50, 200)]
    for w in (50, 200, 500):
        low, high = lc.rolling(w).min(), lc.rolling(w).max()
        cols.append((lc - low) / (high - low + 1e-12))
    rsi = df["rsi14"].reset_index(drop=True) / 100
    cols += [rsi, rsi.rolling(50).mean()]
    return np.column_stack([c.to_numpy(float) for c in cols]), vol.to_numpy()


def _weighted_quantile(values, weights, q):
    order = np.argsort(values)
    total = np.cumsum(weights[order])
    i = min(np.searchsorted(total, q * total[-1]), len(order) - 1)
    return values[order][i]


class QuantileForest:
    def __init__(self, X, Y, seed=0):
        rng = np.random.default_rng(seed)
        self.Y = Y
        self.edges = [np.unique(np.quantile(c, np.linspace(0, 1, N_BINS + 1)[1:-1])) for c in X.T]
        B = self._bin(X)
        Z = (Y - Y.mean(axis=0)) / (Y.std(axis=0) + 1e-8)
        n, block = len(X), min(HORIZON // STRIDE, len(X))
        self.trees = []
        for _ in range(N_TREES):
            # Block bootstrap: overlapping futures stay together
            starts = rng.integers(0, n - block + 1, size=n // block + 1)
            rows = (starts[:, None] + np.arange(block)).ravel()[:n]
            tree = []                # [feature, cut, left, right]; feature -1 = leaf
            self._grow(tree, B, Z, rows, 0, rng)
            tree = np.array(tree)
            leaves = self._apply(tree, B)
            self.trees.append((tree, leaves, np.bincount(leaves, minlength=len(tree))))

    def _bin(self, X):
        return np.column_stack([np.searchsorted(e, X[:, f], side="right")
                                for f, e in enumerate(self.edges)])

    def _grow(self, tree, B, Z, rows, depth, rng):
        node = len(tree)
        tree.append([-1, 0, 0, 0])
        if depth >= MAX_DEPTH or len(rows) < 2 * MIN_LEAF:
            return node
        best_score, best = -np.inf, None
        for f in rng.choice(B.shape[1], MAX_FEATURES, replace=False):
            b = B[rows, f]
            left_n = np.cumsum(np.bincount(b, minlength=N_BINS))
            right_n = len(rows) - left_n
            valid = (left_n >= MIN_LEAF) & (right_n >= MIN_LEAF)
            if not valid.any():
                continue
            score = np.zeros(len(left_n))
            for t in range(Z.shape[1]):
                s = np.cumsum(np.bincount(b, weights=Z[rows, t], minlength=N_BINS))
                score += s ** 2 / np.maximum(left_n, 1) + (s[-1] - s) ** 2 / np.maximum(right_n, 1)
            score[~valid] = -np.inf
            cut = int(np.argmax(score))
            if score[cut] > best_score:
                best_score, best = score[cut], (int(f), cut)
        if best is None:
            return node
        f, cut = best
        go_left = B[rows, f] <= cut
        left = self._grow(tree, B, Z, rows[go_left], depth + 1, rng)
        right = self._grow(tree, B, Z, rows[~go_left], depth + 1, rng)
        tree[node] = [f, cut, left, right]
        return node

    @staticmethod
    def _apply(tree, B):
        node = np.zeros(len(B), dtype=int)
        for _ in range(MAX_DEPTH):
            feature, cut, left, right = tree[node].T
            step = np.where(B[np.arange(len(B)), np.maximum(feature, 0)] <= cut, left, right)
            node = np.where(feature >= 0, step, node)
        return node

    def weights(self, x):
        b = self._bin(x[None, :])
        w = np.zeros(len(self.Y))
        for tree, leaves, sizes in self.trees:
            leaf = self._apply(tree, b)[0]
            w[leaves == leaf] += 1.0 / sizes[leaf]
        return w / len(self.trees)


class ControlLimitModel:
    def __init__(self, df):
        self.close = df["close"].to_numpy(float)
        lc = pd.Series(np.log(self.close))
        self.X, self.vol = _features(df, lc)
        future = sliding_window_view(lc.to_numpy(), HORIZON)[1:]
        n_known = len(future)
        base, vol = lc.to_numpy()[:n_known], self.vol[:n_known]
        self.Y = np.column_stack([(future.min(axis=1) - base) / vol,
                                  (future.max(axis=1) - base) / vol])

    def fit(self, end):
        """Forest trained only on cases whose 200-candle future was complete at `end`."""
        rows = np.arange(SEQ_LEN - 1, end - HORIZON + 1, STRIDE)
        return QuantileForest(self.X[rows], self.Y[rows])

    def limits(self, forest, t, weights=None):
        """(LCL, UCL) prices for the 200 candles after t."""
        w = forest.weights(self.X[t]) if weights is None else weights
        tail = (1 - COVERAGE) / 2
        low = _weighted_quantile(forest.Y[:, 0], w, tail)
        high = _weighted_quantile(forest.Y[:, 1], w, 1 - tail)
        return tuple(self.close[t] * np.exp(np.array([low, high]) * self.vol[t]))


def evaluate(model, test_start):
    """Test on non-overlapping paths, against equal-weight history (no forest)."""
    forest = model.fit(test_start)
    equal = np.ones(len(forest.Y))
    rows = []
    for t in range(test_start, len(model.close) - HORIZON, HORIZON):
        path = model.close[t + 1:t + HORIZON + 1]
        row = []
        for w in (None, equal):
            lcl, ucl = model.limits(forest, t, w)
            row += [path.min() >= lcl and path.max() <= ucl,
                    np.mean((path >= lcl) & (path <= ucl)),
                    (ucl - lcl) / model.close[t]]
        rows.append(row)
    m = 100 * np.mean(np.array(rows, dtype=float), axis=0)
    keys = ("coverage", "points", "width", "base_coverage", "base_points", "base_width")
    return dict(zip(keys, map(float, m)), tests=len(rows))