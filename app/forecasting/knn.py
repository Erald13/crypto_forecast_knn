"""k-NN analog forecasting: 100 candles of Close + RSI14 -> next 60 closes."""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

SEQ_LEN, HORIZON, RSI_PERIOD = 100, 60, 14
K_CHOICES = [20, 50, 100]
RSI_WEIGHT = 0.5                 # 0 = price only, 1 = RSI only
QUANTILES = [0.10, 0.50, 0.90]   # lower limit, median, upper limit
MIN_GAP = 30                     # candles between neighbors, avoids near-duplicates
BACKTEST_STEP = 60               # smallest gap between test forecasts (no overlapping futures)
MAX_TESTS = 100                  # per stretch, keeps the phone responsive on 15m data


def add_rsi(df):
    """Copy of df with an RSI14 column; rows without a value are dropped."""
    delta = df["close"].diff()
    wilder = dict(alpha=1 / RSI_PERIOD, adjust=False, min_periods=RSI_PERIOD)
    gain = delta.clip(lower=0).ewm(**wilder).mean()
    loss = (-delta.clip(upper=0)).ewm(**wilder).mean()
    out = df[["close"]].copy()
    out["rsi14"] = 100 - 100 / (1 + gain / loss)
    return out.dropna()


class AnalogKNN:
    def __init__(self, df):
        self.close = df["close"].to_numpy(float)
        self._cache = {}             # end -> neighbors for the largest k
        log_close = np.log(self.close)

        # Row j describes the window ENDING at candle self.ends[j]
        price = sliding_window_view(log_close, SEQ_LEN)
        self.ends = np.arange(SEQ_LEN - 1, len(df))
        # Volatility scaling lets calm and wild periods be compared by shape
        self.vol = np.diff(price, axis=1).std(axis=1) + 1e-8
        self.price = ((price - price[:, -1:]) /
                      (self.vol[:, None] * np.sqrt(SEQ_LEN))).astype(np.float32)
        rsi = df["rsi14"].to_numpy(float) / 100
        self.rsi = sliding_window_view(rsi, SEQ_LEN).astype(np.float32)

        # Scaled future path of every window whose 60 candles are known
        n_known = len(df) - SEQ_LEN - HORIZON + 1
        future = sliding_window_view(log_close, HORIZON)[SEQ_LEN:]
        base = log_close[self.ends[:n_known]]
        self.future = (future - base[:, None]) / self.vol[:n_known, None]

    def neighbors(self, end, k):
        """The search runs once per `end`; smaller k values reuse its first picks."""
        if end not in self._cache:
            self._cache[end] = self._search(end, max(K_CHOICES + [k]))
        return self._cache[end][:k]

    def _search(self, end, k):
        q = end - (SEQ_LEN - 1)
        # Only windows whose full future had already happened at time `end`
        n = q - HORIZON + 1
        d_price = ((self.price[:n] - self.price[q]) ** 2).mean(axis=1)
        d_rsi = ((self.rsi[:n] - self.rsi[q]) ** 2).mean(axis=1)
        dist = ((1 - RSI_WEIGHT) * d_price / d_price.mean()
                + RSI_WEIGHT * d_rsi / d_rsi.mean())

        chosen, blocked = [], np.zeros(n, dtype=bool)
        for j in np.argsort(dist):
            if not blocked[j]:
                chosen.append(j)
                blocked[max(0, j - MIN_GAP):j + MIN_GAP + 1] = True
                if len(chosen) == k:
                    break
        return np.array(chosen)

    def predict(self, end, k):
        """Returns an array (3, HORIZON): lower, median, upper prices."""
        idx = self.neighbors(end, k)
        q = end - (SEQ_LEN - 1)
        paths = self.future[idx] * self.vol[q]
        return self.close[end] * np.exp(np.quantile(paths, QUANTILES, axis=0))


def evaluate(model, origins, k):
    pinball, err, naive, inside, direction = [], [], [], [], []
    for end in origins:
        pred = model.predict(end, k)
        actual = model.close[end + 1:end + HORIZON + 1]
        last = model.close[end]
        loss = [np.maximum(q * (actual - p), (q - 1) * (actual - p))
                for q, p in zip(QUANTILES, pred)]
        pinball.append(np.mean(loss) / last)
        err.append(np.mean(np.abs(pred[1] - actual) / actual))
        naive.append(np.mean(np.abs(last - actual) / actual))
        inside.append(np.mean((actual >= pred[0]) & (actual <= pred[2])))
        direction.append((pred[1, -1] > last) == (actual[-1] > last))
    return {"pinball": float(np.mean(pinball)), "mape": 100 * float(np.mean(err)),
            "naive_mape": 100 * float(np.mean(naive)),
            "coverage": 100 * float(np.mean(inside)),
            "direction": 100 * float(np.mean(direction)), "tests": len(err)}