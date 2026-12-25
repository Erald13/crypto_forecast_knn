"""One-line verdict per coin and the dashboard summary. No Kivy imports."""


def verdict(attrs):
    """tone is +1 / -1 only when the test error beat 'price stays same'."""
    up = attrs["pct_change"] >= 0
    test = attrs["backtest"]
    beat = test["mape"] < test["naive_mape"]
    return {
        "tone": (1 if up else -1) if beat else 0,
        "headline": f"Median points {'up' if up else 'down'} over 10 days",
        "detail": (f"Test error {test['mape']:.2f}% vs {test['naive_mape']:.2f}% for no change."
                   if beat else "No better than 'price stays same' in testing."),
    }


def summary_text(verdicts):
    counts = ((1, "leaning up"), (-1, "leaning down"), (0, "without a tested edge"))
    parts = [(sum(v["tone"] == tone for v in verdicts), label) for tone, label in counts]
    return " \u00b7 ".join(f"{n} {label}" for n, label in parts if n)
