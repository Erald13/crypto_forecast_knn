"""
50-hour (200 x 15m) forecast from the k-NN analog method in knn.py.

k is chosen on the 70-85% stretch of history and the metrics are measured on the
last 15%. forecast() returns columns timestamp, predicted_close (median), lower
(10%), upper (90%), with the summary values in .attrs.
"""
import pandas as pd

from app.data.cleaner import clean_ohlcv
from app.forecasting.knn import (BACKTEST_STEP, HORIZON, K_CHOICES, MAX_TESTS,
                                 AnalogKNN, add_rsi, evaluate)

MIN_ROWS = 20000                 # about 208 days of 15m candles
CHART_HISTORY_BARS = 1000


class Forecaster:
    def forecast(self, history, symbol="ASSET"):
        df = add_rsi(clean_ohlcv(history))
        n = len(df)
        if n < MIN_ROWS:
            raise ValueError(f"{symbol}: need at least {MIN_ROWS} 15m candles, got {n}. "
                             "Choose an earlier 'From' date.")
        model = AnalogKNN(df)
        val_start, test_start = int(n * 0.70), int(n * 0.85)
        step = max(BACKTEST_STEP, (n - test_start) // MAX_TESTS)
        val = range(val_start, test_start - HORIZON, step)
        test = range(test_start, n - HORIZON, step)
        best_k = min(K_CHOICES, key=lambda k: evaluate(model, val, k)["pinball"])
        metrics = evaluate(model, test, best_k)

        lower, median, upper = model.predict(n - 1, best_k)
        times = pd.date_range(df.index[-1], periods=HORIZON + 1, freq="15min")[1:]
        out = pd.DataFrame({"timestamp": times, "predicted_close": median,
                            "lower": lower, "upper": upper})

        source = history.attrs.get("data_source", "unknown")
        warnings = []
        if metrics["mape"] >= metrics["naive_mape"]:
            warnings.append("Did not beat 'price stays same' in testing.")
        if source == "stale-cache":
            warnings.append("Showing cached data because the network is unavailable.")

        last = float(df["close"].iloc[-1])
        out.attrs = {
            "symbol": symbol, "data_source": source, "k": best_k,
            "last_price": last, "last_timestamp": df.index[-1],
            "expected_price": float(median[-1]),
            "pct_change": (float(median[-1]) / last - 1.0) * 100.0,
            "recent_series": pd.DataFrame({
                "timestamp": df.index[-CHART_HISTORY_BARS:],
                "close": df["close"].to_numpy()[-CHART_HISTORY_BARS:]}),
            "history_rows": n, "backtest": metrics, "warnings": warnings,
        }
        return out