"""Shareable Dash report for options replay artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from src.dashboard.qt.options.data_loader import OptionsDataLoader


def create_app(run_dir: str | Path):
    """Create a multi-page Dash app for an options artifact directory."""
    from dash import Dash, Input, Output, dcc, html

    loader = OptionsDataLoader.from_run_dir(run_dir)
    app = Dash(__name__, title="Options replay report")

    nav = html.Nav(
        [
            dcc.Link("Prices", href="/options/prices"),
            dcc.Link("Overview", href="/options/overview"),
            dcc.Link("Smile", href="/options/smile"),
            dcc.Link("Heatmap", href="/options/heatmap"),
            dcc.Link("Attribution", href="/options/attribution"),
            dcc.Link("Replay", href="/options/replay"),
            dcc.Link("Unusual", href="/options/unusual"),
        ],
        style={
            "display": "flex",
            "gap": "12px",
            "padding": "10px 16px",
            "borderBottom": "1px solid #c8d2dc",
            "background": "#eef3f8",
            "fontWeight": 600,
        },
    )

    app.layout = html.Div(
        [
            dcc.Location(id="options-url", refresh=False),
            nav,
            html.Div(id="options-page", style={"padding": "16px", "background": "#fff"}),
        ],
        style={
            "fontFamily": "system-ui, -apple-system, BlinkMacSystemFont, sans-serif",
            "color": "#111",
            "background": "#fff",
        },
    )

    @app.callback(Output("options-page", "children"), Input("options-url", "pathname"))
    def _route(pathname: str | None):
        route = (pathname or "/options/prices").rstrip("/")
        if route.endswith("/prices"):
            return _prices_page(loader)
        if route.endswith("/smile"):
            return _smile_page(loader)
        if route.endswith("/heatmap"):
            return _heatmap_page(loader)
        if route.endswith("/attribution"):
            return _attribution_page(loader)
        if route.endswith("/replay"):
            return _replay_page(loader)
        if route.endswith("/unusual"):
            return _unusual_page(loader)
        return _overview_page(loader)

    return app


def _prices_page(loader: OptionsDataLoader):
    from dash import dcc, html

    latest = loader.snapshot_at(loader.timestamps[-1])
    return html.Div(
        [
            html.H2("Prices"),
            dcc.Graph(figure=_underlying_figure(loader.chain_df)),
            dcc.Graph(figure=_option_price_figure(loader.chain_df)),
            html.H3("Latest Chain"),
            _table(_price_columns(latest)),
        ]
    )


def _overview_page(loader: OptionsDataLoader):
    from dash import dcc, html

    chain = loader.chain_df
    opportunities = loader.opportunities()
    alerts = loader.alerts()
    violations = loader.violations()
    session = loader.session_summary()
    latest = loader.snapshot_summary(loader.timestamps[-1])
    cards = _overview_cards(session, latest)
    return html.Div(
        [
            html.H2("Options Overview"),
            _cards(cards),
            dcc.Graph(figure=_underlying_figure(chain)),
            dcc.Graph(figure=_market_quality_figure(loader)),
            html.H3("Top Opportunities"),
            _table(opportunities.head(20)),
            html.H3("Recent Alerts"),
            _table(alerts.tail(20)),
            html.H3("Recent Arbitrage Violations"),
            _table(violations.tail(20)),
        ]
    )


def _smile_page(loader: OptionsDataLoader):
    from dash import dcc, html

    return html.Div(
        [
            html.H2("Smile Evolution"),
            dcc.Graph(figure=_smile_figure(loader.chain_df)),
        ]
    )


def _heatmap_page(loader: OptionsDataLoader):
    from dash import dcc, html

    return html.Div(
        [
            html.H2("Residual Heatmap"),
            dcc.Graph(figure=_residual_heatmap(loader.chain_df)),
        ]
    )


def _attribution_page(loader: OptionsDataLoader):
    from dash import dcc, html

    pnl = loader.pnl_attribution()
    return html.Div(
        [
            html.H2("P&L Attribution"),
            dcc.Graph(figure=_pnl_figure(pnl)),
            _table(pnl.tail(25)),
        ]
    )


def _replay_page(loader: OptionsDataLoader):
    from dash import dcc, html

    timestamp = loader.timestamps[0]
    snap = loader.snapshot_at(timestamp)
    return html.Div(
        [
            html.H2("Replay Snapshot"),
            html.Div(f"timestamp: {timestamp}"),
            dcc.Graph(figure=_snapshot_smile_figure(snap)),
            _table(snap.head(50)),
        ]
    )


def _unusual_page(loader: OptionsDataLoader):
    from dash import html

    alerts = loader.alerts()
    return html.Div(
        [
            html.H2("Unusual Activity"),
            _table(alerts),
        ]
    )


def _overview_cards(session: dict[str, object], latest: dict[str, object]):
    return [
        ("Ticks", session.get("ticks")),
        ("Chain rows", session.get("chain_rows")),
        ("Strikes", session.get("strikes")),
        ("Latest underlying", latest.get("underlying")),
        ("ATM IV", latest.get("atm_iv")),
        ("Avg spread", latest.get("avg_spread")),
        ("Spread bps", latest.get("avg_spread_bps")),
        ("Total depth", latest.get("total_depth")),
        ("Fit R2", latest.get("fit_r2")),
        ("Fit RMSE", latest.get("fit_rmse")),
        ("Alerts", session.get("alerts")),
        ("Arb violations", session.get("arb_violations")),
        ("Option fills", session.get("option_fills")),
        ("Filled qty", session.get("filled_qty")),
        ("Net delta", latest.get("net_delta")),
        ("Gross position", latest.get("gross_position")),
    ]


def _cards(items: list[tuple[str, object]]):
    from dash import html

    return html.Div(
        [
            html.Div(
                [html.Div(label), html.Strong(_format_metric(label, value))],
                style={
                    "border": "1px solid #c8d2dc",
                    "borderRadius": "6px",
                    "padding": "9px 11px",
                    "minWidth": "140px",
                    "background": "#f7f9fb",
                },
            )
            for label, value in items
        ],
        style={"display": "flex", "gap": "10px", "flexWrap": "wrap"},
    )


def _table(df: pd.DataFrame):
    from dash import html

    if df.empty:
        return html.Div("No rows", style={"color": "#666", "padding": "8px 0"})
    display = df.copy()
    for col in display.columns:
        display[col] = display[col].map(_format_cell)
    header = html.Tr(
        [
            html.Th(
                col,
                style={
                    "textAlign": "left",
                    "padding": "6px 8px",
                    "borderBottom": "1px solid #c8d2dc",
                    "background": "#eef3f8",
                },
            )
            for col in display.columns
        ]
    )
    rows = [
        html.Tr(
            [
                html.Td(
                    row[col],
                    style={
                        "padding": "5px 8px",
                        "borderBottom": "1px solid #eef3f8",
                        "fontSize": "12px",
                    },
                )
                for col in display.columns
            ]
        )
        for _, row in display.iterrows()
    ]
    return html.Table(
        [html.Thead(header), html.Tbody(rows)],
        style={
            "borderCollapse": "collapse",
            "width": "100%",
            "border": "1px solid #d9e1e8",
        },
    )


def _underlying_figure(chain: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if {"timestamp", "underlying_mid"} <= set(chain.columns):
        series = (
            chain.groupby("timestamp", as_index=False)["underlying_mid"]
            .first()
            .sort_values("timestamp")
        )
        fig.add_trace(
            go.Scatter(
                x=series["timestamp"],
                y=series["underlying_mid"],
                mode="lines",
                name="underlying",
            )
        )
    fig.update_layout(template="plotly_white", height=320, margin=dict(l=40, r=20, t=30, b=40))
    return fig


def _option_price_figure(chain: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if not {"timestamp", "strike", "mid"} <= set(chain.columns):
        return fig
    for strike, frame in chain.groupby("strike"):
        frame = frame[["timestamp", "mid"]].dropna().sort_values("timestamp")
        if frame.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=frame["timestamp"],
                y=frame["mid"],
                mode="lines",
                name=str(int(strike)),
                line={"width": 1.8},
            )
        )
    fig.update_layout(
        template="plotly_white",
        height=460,
        title="Option Mid Prices",
        xaxis_title="timestamp",
        yaxis_title="mid price",
        margin=dict(l=40, r=20, t=45, b=40),
    )
    return fig


def _price_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "strike",
        "side",
        "bid",
        "ask",
        "mid",
        "spread",
        "underlying_mid",
        "last_trade_price",
        "last_trade_qty",
        "last_trade_side",
    ]
    return df[[col for col in cols if col in df.columns]].sort_values("strike")


def _market_quality_figure(loader: OptionsDataLoader) -> go.Figure:
    chain = loader.chain_df
    fig = go.Figure()
    required = {"timestamp", "spread", "depth_bid", "depth_ask"}
    if required <= set(chain.columns):
        quality = chain.copy()
        quality["depth"] = quality["depth_bid"].fillna(0) + quality["depth_ask"].fillna(0)
        quality = (
            quality.groupby("timestamp", as_index=False)
            .agg(avg_spread=("spread", "mean"), median_depth=("depth", "median"))
            .sort_values("timestamp")
        )
        fig.add_trace(
            go.Scatter(
                x=quality["timestamp"],
                y=quality["avg_spread"],
                mode="lines",
                name="avg spread",
                line={"color": "#c62828", "width": 2},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=quality["timestamp"],
                y=quality["median_depth"],
                mode="lines",
                name="median depth",
                yaxis="y2",
                line={"color": "#1565c0", "width": 2},
            )
        )
    fit = loader.fit_quality_df
    if fit is not None and not fit.empty and {"timestamp", "r2"} <= set(fit.columns):
        fig.add_trace(
            go.Scatter(
                x=fit["timestamp"],
                y=fit["r2"],
                mode="lines",
                name="fit R2",
                yaxis="y3",
                line={"color": "#2e7d32", "width": 2},
            )
        )
    fig.update_layout(
        template="plotly_white",
        height=360,
        title="Market Quality",
        margin=dict(l=40, r=70, t=45, b=40),
        yaxis={"title": "avg spread"},
        yaxis2={
            "title": "median depth",
            "overlaying": "y",
            "side": "right",
            "showgrid": False,
        },
        yaxis3={
            "title": "fit R2",
            "overlaying": "y",
            "side": "right",
            "anchor": "free",
            "position": 0.97,
            "showgrid": False,
        },
        legend={"orientation": "h", "y": 1.12},
    )
    return fig


def _smile_figure(chain: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if not {"timestamp", "strike", "iv"} <= set(chain.columns):
        return fig
    timestamps = sorted(chain["timestamp"].dropna().unique().tolist())
    if not timestamps:
        return fig
    selected = [timestamps[0], timestamps[len(timestamps) // 2], timestamps[-1]]
    for timestamp in dict.fromkeys(selected):
        snap = chain[chain["timestamp"] == timestamp].sort_values("strike")
        fig.add_trace(
            go.Scatter(
                x=snap["strike"],
                y=snap["iv"],
                mode="lines+markers",
                name=f"t={timestamp}",
            )
        )
    fig.update_layout(template="plotly_white", height=420, xaxis_title="strike", yaxis_title="IV")
    return fig


def _snapshot_smile_figure(snap: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if {"strike", "iv"} <= set(snap.columns):
        fig.add_trace(
            go.Scatter(
                x=snap["strike"],
                y=snap["iv"],
                mode="markers",
                marker={"color": snap.get("smile_residual", pd.Series(0, index=snap.index))},
                name="IV",
            )
        )
    fig.update_layout(template="plotly_white", height=360, xaxis_title="strike", yaxis_title="IV")
    return fig


def _residual_heatmap(chain: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    required = {"timestamp", "strike", "smile_residual"}
    if required <= set(chain.columns):
        pivot = chain.pivot_table(
            index="strike",
            columns="timestamp",
            values="smile_residual",
            aggfunc="mean",
        ).sort_index()
        fig.add_trace(
            go.Heatmap(
                z=pivot.to_numpy(),
                x=pivot.columns.tolist(),
                y=pivot.index.tolist(),
                colorscale="RdYlGn_r",
                zmid=0,
            )
        )
    fig.update_layout(template="plotly_white", height=520, xaxis_title="timestamp")
    return fig


def _pnl_figure(pnl: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    components = ["delta_pnl", "gamma_pnl", "theta_pnl", "vega_pnl", "residual_pnl"]
    if not pnl.empty:
        totals = {col: float(pnl[col].sum()) for col in components if col in pnl.columns}
        fig.add_trace(go.Bar(x=list(totals.keys()), y=list(totals.values()), name="P&L"))
    fig.update_layout(template="plotly_white", height=360, yaxis_title="P&L")
    return fig


def _format_cell(value) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, (list, tuple, dict)):
        return str(value)
    if hasattr(value, "tolist"):
        return str(value.tolist())
    return str(value)


def _format_metric(label: str, value: object) -> str:
    if value is None:
        return "—"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if "IV" in label:
        return f"{numeric * 100.0:.1f}%"
    if "R2" in label:
        return f"{numeric:.3f}"
    if "RMSE" in label:
        return f"{numeric:.4f}"
    if "bps" in label.lower():
        return f"{numeric:,.1f}"
    if "spread" in label.lower() or "delta" in label.lower():
        return f"{numeric:,.2f}"
    return f"{numeric:,.0f}"


def main(argv: list[str] | None = None) -> int:
    from src.dashboard.app import find_open_port

    args = argv if argv is not None else sys.argv[1:]
    if not args:
        print("usage: python -m src.dashboard.options_app <run_dir>", file=sys.stderr)
        return 2
    run_dir = Path(args[0])
    if not run_dir.is_dir():
        print(f"error: run_dir not a directory: {run_dir}", file=sys.stderr)
        return 2
    app = create_app(run_dir)
    port = find_open_port(8050)
    print(f"Options report running at http://127.0.0.1:{port}/options/prices")
    app.run(debug=False, port=port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
