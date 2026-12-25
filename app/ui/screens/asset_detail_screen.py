"""Per-asset detail screen: price, chart, metrics and test results."""

from kivy.metrics import dp, sp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.gridlayout import GridLayout
from kivy.uix.screenmanager import Screen

from app.ui.components.forecast_card import MetricTile
from app.ui.components.forecast_chart import ChartPanel
from app.ui.layout import (
    CARD,
    CARD_HI,
    DOWN,
    GUTTER_DP,
    MUTED,
    TEXT,
    UP,
    WARN,
    Tag,
    apply_background,
    change_color,
    coin_title,
    display_name,
    fmt_pct,
    fmt_price,
    fmt_ts,
    pair_label,
    make_button,
    make_label,
    make_paragraph,
    scroll_column,
    tint,
)

DISCLAIMER = (
    "For information only, not financial advice. Forecasts are statistical "
    "estimates from past 4h bars and do not account for news, liquidity, or "
    "sudden market events."
)


class AssetDetailScreen(Screen):
    def __init__(self, on_back, on_expand=None, **kwargs):
        super().__init__(**kwargs)
        self._on_back = on_back
        self._on_expand = on_expand or (lambda symbol: None)
        self._symbol = None

        root = BoxLayout(
            orientation="vertical",
            spacing=dp(12),
            padding=[dp(GUTTER_DP), 0, dp(GUTTER_DP), 0],
        )

        header = BoxLayout(size_hint_y=None, height=dp(48), spacing=dp(10))
        back = make_button("Back", on_release=self._back, color=CARD_HI, height_dp=44)
        back.set_fill(CARD_HI, text_color=TEXT)
        back.size_hint_x = None
        back.width = dp(92)
        self.title_label = make_label("", font_size=sp(20), bold=True, height_dp=48)
        header.add_widget(back)
        header.add_widget(self.title_label)
        root.add_widget(header)

        scroll, self.content = scroll_column()
        root.add_widget(scroll)
        self.add_widget(root)

    # -- public --------------------------------------------------------------

    def show_asset(self, symbol, forecast):
        self._symbol = symbol
        name = display_name(symbol)
        self.title_label.text = coin_title(symbol)
        self.content.clear_widgets()

        if forecast is None:
            self.content.add_widget(make_paragraph(
                f"No forecast is available for {name} yet. "
                "Return to the dashboard and tap Refresh.",
                font_size=sp(15),
            ))
            return

        attrs = forecast.attrs
        self.content.add_widget(self._hero(pair_label(symbol), attrs))

        panel = ChartPanel(on_expand=lambda: self._expand())
        panel.show_forecast(f"{name} · 10-day projection (4h bars)", forecast)
        self.content.add_widget(panel)

        self.content.add_widget(make_label("Key metrics", font_size=sp(16), bold=True,
                                          height_dp=26))
        self.content.add_widget(self._metrics_grid(attrs))

        self.content.add_widget(self._test_card(attrs))

        for warning in attrs.get("warnings") or []:
            self.content.add_widget(make_paragraph(warning, font_size=sp(13), color=WARN))

        self.content.add_widget(make_paragraph(DISCLAIMER, font_size=sp(12), color=MUTED))

    # -- internals -----------------------------------------------------------

    def _back(self, *_):
        self._on_back()

    def _expand(self):
        self._on_expand(self._symbol)

    def _hero(self, name, attrs):
        pct = attrs.get("pct_change")
        colour = change_color(pct)

        card = BoxLayout(orientation="vertical", size_hint_y=None,
                         padding=dp(16), spacing=dp(6))
        apply_background(card, CARD)
        card.bind(minimum_height=card.setter("height"))

        card.add_widget(make_label(f"{name} · last 4h bar {fmt_ts(attrs.get('last_timestamp'), short=True)}",
                                   font_size=sp(11), color=MUTED, height_dp=16))
        card.add_widget(make_label(fmt_price(attrs.get("last_price")), font_size=sp(32),
                                   bold=True, height_dp=42))

        row = BoxLayout(size_hint_y=None, height=dp(28), spacing=dp(10))
        tag = Tag(f"10d {fmt_pct(pct)}", fill=tint(colour, 0.16), text_color=colour,
                  font_size=sp(13), radius_dp=14, height_dp=28)
        tag.size_hint_x = None
        tag.width = dp(116)
        row.add_widget(tag)
        row.add_widget(make_label(f"10-day median {fmt_price(attrs.get('expected_price'))}",
                                  font_size=sp(13), color=TEXT, height_dp=28))
        card.add_widget(row)
        return card

    def _metrics_grid(self, attrs):
        grid = GridLayout(cols=2, size_hint_y=None, spacing=dp(8))
        grid.bind(minimum_height=grid.setter("height"))

        pct = attrs.get("pct_change")
        tiles = [
            ("Current price", fmt_price(attrs.get("last_price")), TEXT),
            ("10-day median", fmt_price(attrs.get("expected_price")), change_color(pct)),
            ("Projected change", fmt_pct(pct), change_color(pct)),
            ("Last 4h bar", fmt_ts(attrs.get("last_timestamp")), TEXT),
            ("Neighbors (k)", str(attrs.get("k")), TEXT),
            ("History candles", str(attrs.get("history_rows")), TEXT),
        ]
        for caption, value, colour in tiles:
            tile = MetricTile(caption, height_dp=56)
            tile.set_value(value, colour)
            grid.add_widget(tile)
        return grid

    def _test_card(self, attrs):
        card = BoxLayout(orientation="vertical", size_hint_y=None,
                         padding=dp(16), spacing=dp(8))
        apply_background(card, CARD)
        card.bind(minimum_height=card.setter("height"))
        test = attrs["backtest"]
        card.add_widget(make_label("How it tested", font_size=sp(16), bold=True, height_dp=24))
        for text in (
            f"{test['tests']} overlapping test forecasts on the last 15% of history.",
            f"Median forecast error {test['mape']:.2f}%, against {test['naive_mape']:.2f}% "
            "if the price stays the same.",
            f"Actual price inside the limits {test['coverage']:.1f}% of the time (ideal 80%).",
            f"Direction correct at +60 candles: {test['direction']:.1f}%.",
            f"k-NN analogs, k={attrs['k']}, on 100 candles of close and RSI14. "
            f"Data source: {attrs['data_source']}.",
        ):
            card.add_widget(make_paragraph(text, font_size=sp(13), color=MUTED))
        return card
