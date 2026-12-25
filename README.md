# Crypto Prediction

A Kivy/Android dashboard that forecasts the next 50 hours (200 fifteen-minute candles) of
Binance spot pairs.

> Educational and statistical tool, not financial advice.

## How it works

The last 500 candles (volatility-scaled close shape and RSI14, weighted equally) are
compared with earlier windows whose next 200 candles are known. The k closest, at
least 30 candles apart, give the median and the 10% / 90% limits. k (20, 50 or 100)
is chosen on the 70-85% stretch of history; error, coverage and direction are
measured on the last 15%. At least 20,000 candles are needed. Settings are at the top
of `app/forecasting/knn.py`.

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