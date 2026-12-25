"""One-line verdict per coin and the dashboard summary. No Kivy imports."""


def verdict(attrs):
    """tone is +1 when the limits held close to the 95% target in testing, else 0."""
    test = attrs["backtest"]
    return {
        "tone": 1 if test["coverage"] >= 90 else 0,
        "headline": f"95% limits: {attrs['down_pct']:+.1f}% to {attrs['up_pct']:+.1f}%",
        "detail": f"Whole path stayed inside in {test['coverage']:.0f}% of {test['tests']} tests.",
    }


def summary_text(verdicts):
    counts = ((1, "held near target"), (0, "below target"))
    parts = [(sum(v["tone"] == tone for v in verdicts), label) for tone, label in counts]
    return " \u00b7 ".join(f"{n} {label}" for n, label in parts if n)