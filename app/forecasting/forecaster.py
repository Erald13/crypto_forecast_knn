"""
Per-candle 95% limits for the next 200 x 15m candles (quantile MLP or forest).

forecast() returns columns timestamp, lower (LCL), upper (UCL), with the summary
values in .attrs. There is no median or other central forecast.
"""
import pandas as pd

from app import progress
from app.data.cleaner import clean_ohlcv
from app.forecasting.mlp import MLPModel
from app.forecasting.qrf import HEAT_LEVELS, HORIZON, ControlLimitModel, add_rsi, evaluate

MODEL = "qrf"                   # default model
MODEL_NAMES = {"mlp": "MLP", "qrf": "Forest"}
MIN_ROWS = 20000                 # about 208 days of 15m candles
CHART_HISTORY_BARS = 1500


class Forecaster:
    def __init__(self, model=MODEL):
        self.model = model           # "mlp" or "qrf"

    def forecast(self, history, symbol="ASSET"):
        progress.report("preparing data")
        df = add_rsi(clean_ohlcv(history))
        n = len(df)
        if n < MIN_ROWS:
            raise ValueError(f"{symbol}: need at least {MIN_ROWS} 15m candles, got {n}. "
                             "Choose an earlier 'From' date.")
        kind = self.model
        model = MLPModel(df) if kind == "mlp" else ControlLimitModel(df)
        metrics = evaluate(model, int(n * 0.70))
        progress.stage = "final model"
        final = model.fit(n - 1)
        lcl, ucl = model.limits(final, n - 1)

        times = pd.date_range(df.index[-1], periods=HORIZON + 1, freq="15min")[1:]
        out = pd.DataFrame({"timestamp": times,
                            "lower": lcl, "upper": ucl})
        for level in HEAT_LEVELS:
            out[f"lo{level}"], out[f"hi{level}"] = model.limits(final, n - 1, coverage=level / 100)

        out["median"] = model.limits(final, n - 1, coverage=0.0)[0]
        p_up = [float(100 * p) for p in model.up_probability(final, n - 1)]

        source = history.attrs.get("data_source", "unknown")
        warnings = []
        if metrics["points"] < 90:
            warnings.append("Limits broke more often than planned in testing.")
        if source == "stale-cache":
            warnings.append("Showing cached data because the network is unavailable.")

        last = float(df["close"].iloc[-1])
        out.attrs = {
            "model": "Quantile MLP" if kind == "mlp" else "Quantile forest",
            "p_up": p_up,
            "symbol": symbol, "data_source": source, "last_price": last,
            "last_timestamp": df.index[-1], "lcl": float(lcl[-1]), "ucl": float(ucl[-1]),   # at the last candle
            "down_pct": (lcl[-1] / last - 1.0) * 100.0, "up_pct": (ucl[-1] / last - 1.0) * 100.0,
            "recent_series": pd.DataFrame({
                "timestamp": df.index[-CHART_HISTORY_BARS:],
                "close": df["close"].to_numpy()[-CHART_HISTORY_BARS:]}),
            "history_rows": n, "backtest": metrics, "warnings": warnings,
        }
        return out