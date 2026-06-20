"""Data exploration Dash app — four tabs for market analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from dash import Dash, html, dcc, callback_context
from dash.dependencies import Input, Output, State

from src.analyzer.market_view import make_price_spread_fig, make_depth_fig, make_trade_histogram
from src.analyzer.inspector import build_book_snapshot, get_trades_at, get_raw_csv_row, get_timestamps
from src.analyzer import detectors, patterns, timeseries, ts_figures


def create_explore_app(
    prices_df: pd.DataFrame,
    trades_df: pd.DataFrame | None,
    round_num: int = 0,
    day: int = 0,
    default_product: str | None = None,
) -> Dash:
    """Create the data exploration Dash app."""

    # Discover products
    products = sorted(prices_df["product"].unique())
    if not products:
        raise ValueError("No products found in prices data")
    initial_product = default_product if default_product in products else products[0]

    # Pre-compute timestamps for the initial product
    all_timestamps = get_timestamps(prices_df, initial_product)
    initial_ts = all_timestamps[0] if all_timestamps else 0

    app = Dash(__name__, title=f"Explorer R{round_num}D{day}")
    app.config.suppress_callback_exceptions = True

    # ── Layout ──────────────────────────────────────────────────────
    app.layout = html.Div([
        # Header
        html.Div([
            html.H2(f"Data Explorer — Round {round_num} Day {day}",
                     style={"display": "inline-block", "margin": "0"}),
            html.Div([
                html.Label("Product: ", style={"marginRight": "8px"}),
                dcc.Dropdown(
                    id="product-dropdown",
                    options=[{"label": p, "value": p} for p in products],
                    value=initial_product,
                    style={"width": "200px", "display": "inline-block"},
                    clearable=False,
                ),
            ], style={"display": "inline-block", "marginLeft": "30px", "verticalAlign": "middle"}),
        ], style={"padding": "10px 20px", "borderBottom": "1px solid #ddd"}),

        # Shared state
        dcc.Store(id="selected-timestamp", data=initial_ts),

        # Tabs
        dcc.Tabs(id="tabs", value="market-view", children=[
            dcc.Tab(label="Market View", value="market-view"),
            dcc.Tab(label="Raw Inspector", value="raw-inspector"),
            dcc.Tab(label="Actor Patterns", value="actor-patterns"),
            dcc.Tab(label="Timeseries Analysis", value="timeseries"),
        ]),

        html.Div(id="tab-content"),
    ], style={"fontFamily": "system-ui, sans-serif"})

    # ── Tab rendering callback ──────────────────────────────────────

    @app.callback(
        Output("tab-content", "children"),
        [Input("tabs", "value"),
         Input("product-dropdown", "value"),
         Input("selected-timestamp", "data")],
    )
    def render_tab(tab, product, selected_ts):
        if tab == "market-view":
            return _market_view_layout(prices_df, trades_df, product)
        elif tab == "raw-inspector":
            return _inspector_layout(prices_df, trades_df, product, selected_ts)
        elif tab == "actor-patterns":
            return _patterns_layout(prices_df, trades_df, product)
        elif tab == "timeseries":
            return _timeseries_layout(prices_df, product)
        return html.Div("Unknown tab")

    # ── Click → store timestamp ────────────────────────────────────

    @app.callback(
        Output("selected-timestamp", "data"),
        [Input("price-chart", "clickData")],
        [State("selected-timestamp", "data")],
        prevent_initial_call=True,
    )
    def on_chart_click(click_data, current_ts):
        if click_data and "points" in click_data:
            pts = click_data["points"]
            if pts:
                return pts[0].get("x", current_ts)
        return current_ts

    # ── Inspector slider callback ──────────────────────────────────

    @app.callback(
        [Output("book-snapshot", "children"),
         Output("trades-at-ts", "children"),
         Output("raw-csv-row", "children"),
         Output("ts-display", "children")],
        [Input("ts-slider", "value"),
         Input("ts-prev", "n_clicks"),
         Input("ts-next", "n_clicks")],
        [State("product-dropdown", "value"),
         State("ts-slider", "value")],
        prevent_initial_call=True,
    )
    def update_inspector(slider_val, prev_clicks, next_clicks, product, current_slider):
        ctx = callback_context
        ts_list = get_timestamps(prices_df, product)
        if not ts_list:
            return "No data", "No data", "No data", ""

        triggered = ctx.triggered[0]["prop_id"] if ctx.triggered else ""

        if "ts-prev" in triggered:
            idx = max(0, ts_list.index(current_slider) - 1) if current_slider in ts_list else 0
            ts = ts_list[idx]
        elif "ts-next" in triggered:
            idx = min(len(ts_list) - 1, ts_list.index(current_slider) + 1) if current_slider in ts_list else 0
            ts = ts_list[idx]
        else:
            ts = slider_val

        book = build_book_snapshot(prices_df, ts, product)
        trades = get_trades_at(trades_df, ts, product)
        raw = get_raw_csv_row(prices_df, ts, product)

        return (
            _render_book(book),
            _render_trades(trades),
            _render_raw(raw),
            f"Timestamp: {ts}",
        )

    # ── Pattern selector callback ──────────────────────────────────

    @app.callback(
        Output("pattern-output", "children"),
        [Input("pattern-selector", "value")],
        [State("product-dropdown", "value")],
        prevent_initial_call=True,
    )
    def update_pattern(pattern_type, product):
        return _run_pattern(prices_df, trades_df, product, pattern_type)

    # ── Timeseries analysis callback ─────────────────────────────

    @app.callback(
        Output("ts-output", "children"),
        [Input("ts-analysis-selector", "value")],
        [State("product-dropdown", "value")],
        prevent_initial_call=True,
    )
    def update_timeseries(analysis_type, product):
        return _run_timeseries(prices_df, product, analysis_type)

    return app


# ── Layout builders ────────────────────────────────────────────────

def _market_view_layout(prices_df, trades_df, product):
    price_fig = make_price_spread_fig(prices_df, trades_df, product)
    depth_fig = make_depth_fig(prices_df, product)
    hist_fig = make_trade_histogram(trades_df, product)

    # Share x-axis range
    price_fig.update_layout(xaxis=dict(matches="x"))
    depth_fig.update_layout(xaxis=dict(matches="x"))

    return html.Div([
        dcc.Graph(id="price-chart", figure=price_fig),
        dcc.Graph(id="depth-chart", figure=depth_fig),
        dcc.Graph(id="trade-hist", figure=hist_fig),
    ])


def _inspector_layout(prices_df, trades_df, product, selected_ts):
    ts_list = get_timestamps(prices_df, product)
    if not ts_list:
        return html.Div("No timestamps found for this product")

    # Snap to nearest valid timestamp
    ts = min(ts_list, key=lambda t: abs(t - selected_ts)) if selected_ts else ts_list[0]

    book = build_book_snapshot(prices_df, ts, product)
    trades = get_trades_at(trades_df, ts, product)
    raw = get_raw_csv_row(prices_df, ts, product)

    return html.Div([
        # Navigation
        html.Div([
            html.Button("◄", id="ts-prev", n_clicks=0,
                         style={"fontSize": "20px", "marginRight": "10px"}),
            dcc.Slider(
                id="ts-slider",
                min=ts_list[0], max=ts_list[-1],
                value=ts,
                marks={ts_list[0]: str(ts_list[0]), ts_list[-1]: str(ts_list[-1])},
                tooltip={"placement": "bottom"},
            ),
            html.Button("►", id="ts-next", n_clicks=0,
                         style={"fontSize": "20px", "marginLeft": "10px"}),
            html.Span(id="ts-display", children=f"Timestamp: {ts}",
                       style={"marginLeft": "20px", "fontWeight": "bold"}),
        ], style={"display": "flex", "alignItems": "center", "padding": "10px 20px"}),

        # Content
        html.Div([
            html.Div([
                html.H4("Order Book"),
                html.Div(id="book-snapshot", children=_render_book(book)),
            ], style={"flex": "1", "padding": "10px"}),
            html.Div([
                html.H4("Trades at Timestamp"),
                html.Div(id="trades-at-ts", children=_render_trades(trades)),
            ], style={"flex": "1", "padding": "10px"}),
        ], style={"display": "flex"}),

        html.Div([
            html.H4("Raw CSV Data"),
            html.Div(id="raw-csv-row", children=_render_raw(raw)),
        ], style={"padding": "10px"}),
    ])


def _patterns_layout(prices_df, trades_df, product):
    return html.Div([
        html.Div([
            html.Label("Pattern: ", style={"marginRight": "8px"}),
            dcc.Dropdown(
                id="pattern-selector",
                options=[
                    {"label": "Iso-Size", "value": "iso_size"},
                    {"label": "Iso-Interval", "value": "iso_interval"},
                    {"label": "Iso-Time", "value": "iso_time"},
                    {"label": "Min/Max Reactivity", "value": "extrema"},
                    {"label": "TWAP", "value": "twap"},
                    {"label": "VWAP", "value": "vwap"},
                    {"label": "Orderbook Spikes", "value": "orderbook_spikes"},
                    {"label": "Aggressive Trades", "value": "aggressive_trades"},
                ],
                value="iso_size",
                style={"width": "300px", "display": "inline-block"},
                clearable=False,
            ),
        ], style={"padding": "10px 20px"}),
        html.Div(id="pattern-output",
                 children=_run_pattern(prices_df, trades_df, product, "iso_size")),
    ])


# ── Rendering helpers ──────────────────────────────────────────────

def _render_book(book: dict) -> html.Div:
    asks = book.get("asks", [])
    bids = book.get("bids", [])
    spread = book.get("spread")

    rows = []
    # Asks in reverse order (L3, L2, L1)
    for a in reversed(asks):
        rows.append(html.Tr([
            html.Td(f"Ask L{a['level']}", style={"color": "red"}),
            html.Td(f"{a['price']:.0f}"),
            html.Td(f"{a['volume']:.0f}"),
        ]))

    # Spread separator
    spread_text = f"── spread: {spread:.0f} ──" if spread else "── no spread ──"
    rows.append(html.Tr([html.Td(spread_text, colSpan=3,
                                   style={"textAlign": "center", "fontWeight": "bold",
                                          "borderTop": "2px solid #ccc", "borderBottom": "2px solid #ccc"})]))

    # Bids (L1, L2, L3)
    for b in bids:
        rows.append(html.Tr([
            html.Td(f"Bid L{b['level']}", style={"color": "blue"}),
            html.Td(f"{b['price']:.0f}"),
            html.Td(f"{b['volume']:.0f}"),
        ]))

    return html.Table(rows, style={"fontFamily": "monospace", "fontSize": "14px"})


def _render_trades(trades: list[dict]) -> html.Div:
    if not trades:
        return html.Div("No trades at this timestamp", style={"color": "#888"})

    rows = [html.Tr([html.Th("Price"), html.Th("Qty"), html.Th("Buyer"), html.Th("Seller")])]
    for t in trades:
        rows.append(html.Tr([
            html.Td(f"{t.get('price', '?')}"),
            html.Td(f"{t.get('quantity', '?')}"),
            html.Td(str(t.get("buyer", "—"))),
            html.Td(str(t.get("seller", "—"))),
        ]))

    return html.Table(rows, style={"fontFamily": "monospace", "fontSize": "14px"})


def _render_raw(raw: dict) -> html.Div:
    if not raw:
        return html.Div("No data", style={"color": "#888"})

    rows = [html.Tr([html.Th("Field"), html.Th("Value")])]
    for k, v in raw.items():
        rows.append(html.Tr([html.Td(str(k)), html.Td(str(v))]))

    return html.Table(rows, style={"fontFamily": "monospace", "fontSize": "12px"})


def _run_pattern(prices_df, trades_df, product, pattern_type):
    """Run a detector and return the visualization."""
    if pattern_type == "iso_size":
        result = detectors.detect_iso_size(trades_df, product)
        fig = patterns.make_iso_size_fig(result)
        summary = _pattern_summary(result.get("spikes", []),
                                    ["qty", "count", "z_score"])
    elif pattern_type == "iso_interval":
        result = detectors.detect_iso_interval(trades_df, product)
        fig = patterns.make_iso_interval_fig(result)
        summary = _pattern_summary(result.get("peaks", []),
                                    ["lag", "interval_ms", "strength"])
    elif pattern_type == "iso_time":
        result = detectors.detect_iso_time(trades_df, product)
        fig = patterns.make_iso_time_fig(result)
        summary = html.Div(f"Concentration score: {result.get('concentration_score', 0):.3f}")
    elif pattern_type == "extrema":
        result = detectors.detect_extrema(trades_df, prices_df, product)
        fig = patterns.make_extrema_fig(result, prices_df, trades_df, product)
        summary = html.Div([
            html.P(f"Trades near local min: {result.get('near_min_count', 0)} ({result.get('min_ratio', 0):.0%})"),
            html.P(f"Trades near local max: {result.get('near_max_count', 0)} ({result.get('max_ratio', 0):.0%})"),
        ])
    elif pattern_type == "twap":
        result = detectors.detect_twap(trades_df, product)
        fig = patterns.make_twap_fig(result)
        summary = _pattern_summary(result.get("sequences", []),
                                    ["count", "avg_interval", "avg_size", "regularity_score"])
    elif pattern_type == "vwap":
        result = detectors.detect_vwap(trades_df, prices_df, product)
        fig = patterns.make_vwap_fig(result)
        summary = html.Div(f"Correlation: {result.get('correlation', 0):.3f} (n={result.get('sample_size', 0)})")
    elif pattern_type == "orderbook_spikes":
        result = detectors.detect_orderbook_spikes(prices_df, product)
        fig = patterns.make_spike_fig(result, prices_df, product)
        types = result.get("spike_types", {})
        summary = html.Div([
            html.P(f"Total spikes: {len(result.get('spikes', []))} / {result.get('total_timestamps', 0)} timestamps"),
            html.P(f"Typical spread: {result.get('typical_spread', 0):.0f}"),
            html.P(f"Types: {types}"),
        ])
    elif pattern_type == "aggressive_trades":
        result = detectors.classify_aggressive_trades(trades_df, prices_df, product)
        fig = patterns.make_aggressive_trades_fig(result)
        s = result.get("summary", {})
        summary = html.Div([
            html.P(f"Aggressive buys: {s.get('AGG_BUY', {}).get('count', 0)} trades, {s.get('AGG_BUY', {}).get('volume', 0)} vol"),
            html.P(f"Aggressive sells: {s.get('AGG_SELL', {}).get('count', 0)} trades, {s.get('AGG_SELL', {}).get('volume', 0)} vol"),
            html.P(f"Passive: {s.get('PASSIVE', {}).get('count', 0)} trades, {s.get('PASSIVE', {}).get('volume', 0)} vol"),
        ])
    else:
        return html.Div("Unknown pattern type")

    return html.Div([
        dcc.Graph(figure=fig),
        html.Div(summary, style={"padding": "10px 20px"}),
    ])


def _timeseries_layout(prices_df, product):
    return html.Div([
        html.Div([
            html.Label("Analysis: ", style={"marginRight": "8px"}),
            dcc.Dropdown(
                id="ts-analysis-selector",
                options=[
                    {"label": "ACF (Return Autocorrelation)", "value": "acf"},
                    {"label": "Variance Ratio Test", "value": "variance_ratio"},
                    {"label": "Hurst Exponent", "value": "hurst"},
                    {"label": "Mean-Reversion Sweep", "value": "sweep"},
                ],
                value="acf",
                style={"width": "350px", "display": "inline-block"},
                clearable=False,
            ),
        ], style={"padding": "10px 20px"}),
        html.Div(id="ts-output",
                 children=_run_timeseries(prices_df, product, "acf")),
    ])


def _run_timeseries(prices_df, product, analysis_type):
    """Run a timeseries analysis and return figure + summary."""
    pdf = prices_df[prices_df["product"] == product].sort_values("timestamp")
    if pdf.empty or "mid_price" not in pdf.columns:
        return html.Div("No price data for this product")

    mid = pdf["mid_price"].values
    returns = np.diff(mid)

    if analysis_type == "acf":
        result = timeseries.compute_acf(returns, max_lag=20)
        fig = ts_figures.make_acf_fig(result)
        acf1 = result["acf"][0] if result["acf"] else 0
        sig = result["significance"]
        if acf1 < -sig:
            interp = "Mean-reverting"
        elif acf1 > sig:
            interp = "Trending"
        else:
            interp = "Random walk"
        summary = html.Div([
            html.P(f"Lag-1 ACF: {acf1:+.4f}"),
            html.P(f"Significant lags: {result.get('significant_lags', [])}"),
            html.P(f"Interpretation: {interp}"),
        ])

    elif analysis_type == "variance_ratio":
        result = timeseries.variance_ratio_test(mid)
        fig = ts_figures.make_variance_ratio_fig(result)
        vr_items = list(zip(result.get("periods", []), result.get("vr", [])))
        summary = html.Div([
            html.P(f"VR(k): {', '.join(f'VR({p})={v:.3f}' for p, v in vr_items)}"),
            html.P("All VR < 1 → mean-reverting" if all(v < 1 for _, v in vr_items if not np.isnan(v)) else "Mixed signal"),
        ])

    elif analysis_type == "hurst":
        result = timeseries.hurst_exponent(returns)
        fig = ts_figures.make_hurst_fig(result)
        H = result.get("H", float("nan"))
        summary = html.Div([
            html.P(f"Hurst exponent: H = {H:.4f}"),
            html.P(f"Interpretation: {'Mean-reverting' if H < 0.5 else 'Trending' if H > 0.5 else 'Random walk'}"),
        ])

    elif analysis_type == "sweep":
        result = timeseries.mean_reversion_sweep(mid)
        fig = ts_figures.make_sweep_fig(result)
        best = result.get("best", {})
        summary = html.Div([
            html.P(f"Best: W={best.get('window', '?')}, T={best.get('threshold', '?')}, PnL={best.get('pnl', 0):.0f}"),
            html.P(f"Trades: {best.get('trades', 0)}, PnL/trade: {best.get('pnl_per_trade', 0):.2f}"),
            html.P(f"Final position: {best.get('final_pos', 0)}"),
        ])
    else:
        return html.Div("Unknown analysis type")

    return html.Div([
        dcc.Graph(figure=fig),
        html.Div(summary, style={"padding": "10px 20px"}),
    ])


def _pattern_summary(items: list[dict], columns: list[str]) -> html.Div:
    if not items:
        return html.Div("No significant patterns detected", style={"color": "#888"})

    header = html.Tr([html.Th(c) for c in columns])
    rows = [header]
    for item in items[:10]:
        rows.append(html.Tr([html.Td(str(item.get(c, ""))) for c in columns]))

    return html.Table(rows, style={"fontFamily": "monospace", "fontSize": "13px"})
