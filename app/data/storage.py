"""Save and load candle data and forecasts in the app's private folder."""
import os
import pickle

import pandas as pd


def _path(folder, symbol, kind):
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"{symbol}_{kind}")


def save_data(folder, symbol, history):
    path = _path(folder, symbol, "data.csv")
    history.to_csv(path + ".tmp", index_label="time")
    os.replace(path + ".tmp", path)


def load_data(folder, symbol):
    path = _path(folder, symbol, "data.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No saved data for {symbol}")
    df = pd.read_csv(path, index_col="time", parse_dates=True)
    df.attrs = {"symbol": symbol, "data_source": "saved-data"}
    return df


def save_forecast(folder, symbol, forecast):
    path = _path(folder, symbol, "forecast.pkl")
    with open(path + ".tmp", "wb") as fh:
        pickle.dump({"frame": pd.DataFrame(forecast.to_dict("list")),
                     "attrs": dict(forecast.attrs)}, fh)
    os.replace(path + ".tmp", path)


def load_forecast(folder, symbol):
    """Only reads files this app wrote. Do not load a pickle from anyone else."""
    path = _path(folder, symbol, "forecast.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No saved forecast for {symbol}")
    with open(path, "rb") as fh:
        saved = pickle.load(fh)
    out = saved["frame"]
    out.attrs = saved["attrs"]
    return out


def compare(forecast, history):
    """Add the closes that arrived after a saved forecast. The limits do not change."""
    times = pd.DatetimeIndex(forecast["timestamp"])
    new = history["close"].reindex(times)
    known = new.notna().to_numpy()
    attrs = dict(forecast.attrs)
    origin_close = float(attrs["recent_series"]["close"].iloc[-1])
    count = int(known.sum())
    note = "Saved forecast: no new candles yet."
    attrs["actual"] = []
    if count:
        end = int(known.nonzero()[0][-1]) + 1
        attrs["actual"] = new.iloc[:end].ffill().fillna(origin_close).tolist()
        inside = (known & (new.to_numpy() >= forecast["lower"].to_numpy())
                  & (new.to_numpy() <= forecast["upper"].to_numpy()))
        note = f"Saved forecast: {int(inside.sum())}/{count} new candles inside."
    attrs["last_price"] = float(history["close"].iloc[-1])
    attrs["last_timestamp"] = history.index[-1]
    old = [w for w in attrs.get("warnings", []) if not w.startswith("Saved forecast")]
    attrs["warnings"] = [note] + old
    out = forecast.copy()
    out.attrs = attrs
    return out