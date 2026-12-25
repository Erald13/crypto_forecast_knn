# Crypto Prediction

A Kivy/Android dashboard that forecasts the next 50 hours (200 fifteen-minute candles) of
Binance spot pairs.

> Educational and statistical tool, not financial advice.

## How it works

The app uses a **quantile regression forest** (Meinshausen, 2006), written in NumPy in
`app/forecasting/qrf.py`, to estimate control limits for the next 200 candles (50 hours).
An ordinary random forest averages past outcomes. A quantile forest keeps their spread,
so it can read percentiles from them. No median or average price is forecast.

### Inputs

The last 500 candles of close and RSI14 are summarised as:

- price change over 1, 4, 16, 50, 100, 200 and 499 candles, scaled by volatility
- recent volatility (16, 50 and 200 candles) relative to the 500-candle volatility
- position within the high-low range of closes (50, 200 and 500 candles)
- RSI14 now and its 50-candle average

### Targets

For each past candle, the price change after each of the following 200 candles,
divided by that candle's volatility.

### From forest to limits

1. Each tree is trained on randomly drawn blocks of past cases. Splits are chosen
   using the changes 10, 50, 100 and 200 candles ahead.
2. The present is sent down every tree. Past cases in the same leaf get weight, and
   the weights are averaged over all trees.
3. For **each** future candle, **LCL** is the weighted 2.5th percentile of the past
   changes and **UCL** is the weighted 97.5th percentile.
4. Both are converted back to prices using today's close and volatility.

The result is a shaded band that usually widens with time. The 95% target applies to
each candle separately, so the chance that the whole path leaves the band at least
once is higher than 5%. These are not classic SPC limits (mean plus or minus 3 sigma).

### Settings (top of `qrf.py`)

| Setting | Value | Meaning |
|---|---|---|
| `SEQ_LEN` / `HORIZON` | 500 / 200 | Input and target length in candles |
| `COVERAGE` | 0.95 | Target share of paths inside the limits |
| `N_TREES` | 60 | Number of trees |
| `MAX_DEPTH` | 6 | Deepest a tree can grow |
| `MIN_LEAF` | 200 | Fewest training draws in a leaf |
| `MAX_FEATURES` | 5 | Features tried at each split |
| `N_BINS` | 32 | Candidate split points per feature |
| `STRIDE` | 4 | Train on every 4th candle |

Some screen text and tests assume 200 candles and 95%, so changing `HORIZON` or
`COVERAGE` also means updating those.

### Testing

The forest is trained on the first 70% of history and tested on separate 200-candle
periods in the last 30%. The app reports:

- **Candles inside:** share of all tested closes within the band (target 95%)
- **Whole path inside:** share of periods where no close left the band
- **Average width:** UCL minus LCL as a share of price (narrower is better at equal coverage)
- **Without the forest:** the same measures with every past case weighted equally

The limits shown on screen come from a second forest trained on all completed cases.
With the default 12 months there are only about 50 test periods, so treat coverage as
a rough estimate.

### Limitations

The limits describe what happened after similar past conditions. News or a new kind of
market can push the price well outside them. At least 20,000 candles are needed.

Tests: `python -m unittest discover -s tests`

---

## Run on Windows (for testing)

Python 3.11 is recommended.

```powershell
cd D:\PythonProject\crypto_forecast
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

The window is desktop-sized, so it won't match the phone exactly. Use the
+ / − buttons on the chart screen to zoom, since pinch needs a touch screen.

---

## Build the Android APK

The APK is built in GitHub Actions. You don't need Linux or Android Studio.

### 1. Push the project to GitHub

```powershell
git add .
git commit -m "Update app"
git push
```

### 2. Run the workflow

1. Open the repository on GitHub and click **Actions**.
2. Click **Build Android APK**, then **Run workflow**.
3. Choose `debug` (or `release`, if you have set up signing) and run it.
4. When the run finishes, download the `crypto-forecast-debug-arm64-v8a`
   artifact from the bottom of the run page. It's a zip containing the `.apk`.

The first build compiles Python, Kivy, NumPy, and pandas for Android and can take
more than an hour. The workflow caches the Android SDK and the compiled
dependencies, so later builds are much faster as long as `buildozer.spec` hasn't
changed.

### 3. Install on the phone

1. Copy the `.apk` to the phone, or open it from a file manager.
2. If Android asks, allow installs from that app under
   **Settings → Apps → Special app access → Install unknown apps**.
3. Tap **Install**, then **Open**.

### Release builds (optional)

To produce a signed release APK, add these repository secrets under
**Settings → Secrets and variables → Actions**:

| Secret | Contents |
|---|---|
| `ANDROID_KEYSTORE_B64` | Your keystore file, base64-encoded |
| `ANDROID_KEYSTORE_PASSWORD` | Keystore password |
| `ANDROID_KEY_ALIAS` | Key alias |
| `ANDROID_KEY_PASSWORD` | Key password |

Keep the keystore and its passwords safe. If you lose them, you can't update the
app with the same signature.

---