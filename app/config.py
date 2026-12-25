"""
Application configuration.

Imported by main.py and the dashboard.
"""

APP_NAME = "Crypto Forecaster v1"

# Binance spot tickers loaded when the app starts. The Tickers field on the
# dashboard replaces these with whatever the user types.
ASSETS = ["BTCUSDT"]

# Most tickers one refresh will accept. Every ticker runs its own search and backtest on the phone.
MAX_TICKERS = 5

# Bar size used for modelling and charts. 10 days = 60 bars of 4 hours.
INTERVAL = "4h"

# Dark background colour (RGBA, 0-1).
BG_COLOR = (0.05, 0.06, 0.08, 1)
