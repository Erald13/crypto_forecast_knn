import unittest

import numpy as np
import pandas as pd

from app.forecasting.forecaster import Forecaster
from app.forecasting.qrf import HORIZON


def frame(n):
    close = 50000 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.006, n)))
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                         "volume": 1.0},
                        index=pd.date_range("2024-01-01", periods=n, freq="15min"))


class ControlLimitTests(unittest.TestCase):
    def test_limits_shape_and_order(self):
        out = Forecaster().forecast(frame(22000), "TEST")
        self.assertEqual(len(out), HORIZON)
        self.assertTrue((out["lower"] < out["upper"]).all())
        self.assertNotIn("predicted_close", out.columns)

    def test_short_history_is_rejected(self):
        with self.assertRaises(ValueError):
            Forecaster().forecast(frame(500), "TEST")