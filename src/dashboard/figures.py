"""Plotly figure builders for the backtest dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# Consistent color palette for products
PRODUCT_COLORS = [
    "#636EFA", "#EF553B", "#00CC96", "#AB63FA",
    "#FFA15A", "#19D3F3", "#FF6692", "#B6E880",
]


def _product_color(product: str, products: list[str]) -> str:
    idx = products.index(product) if product in products else 0
    return PRODUCT_COLORS[idx % len(PRODUCT_COLORS)]


def make_pnl_fig(df: pd.DataFrame) -> go.Figure:
    """Cumulative PnL line chart, one trace per product."""
    fig = go.Figure()
    products = sorted(df["product"].unique())

    for product in products:
        pdf = df[df["product"] == product].sort_values("timestamp")
        fig.add_trace(go.Scatter(
            x=pdf["timestamp"],
            y=pdf["pnl"],
            name=product,
            mode="lines",
            line=dict(color=_product_color(product, products), width=2),
            hovertemplate=f"{product}<br>t=%{{x}}<br>PnL=%{{y:+.2f}}<extra></extra>",
        ))

    fig.update_layout(
        title="Cumulative PnL",
        xaxis_title="Timestamp",
        yaxis_title="PnL (seashells)",
        hovermode="x unified",
        height=350,
        margin=dict(l=60, r=20, t=40, b=30),
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def make_position_fig(
    df: pd.DataFrame,
    limits: dict[str, int] | None = None,
) -> go.Figure:
    """Position over time step chart with limit bands."""
    fig = go.Figure()
    products = sorted(df["product"].unique())
    default_limit = 50

    for product in products:
        pdf = df[df["product"] == product].sort_values("timestamp")
        fig.add_trace(go.Scatter(
            x=pdf["timestamp"],
            y=pdf["position"],
            name=product,
            mode="lines",
            line=dict(
                color=_product_color(product, products),
                width=2,
                shape="hv",  # step interpolation
            ),
            hovertemplate=f"{product}<br>t=%{{x}}<br>pos=%{{y}}<extra></extra>",
        ))

    # Add limit bands (use max limit across products)
    limit = default_limit
    if limits:
        limit = max(limits.values()) if limits else default_limit

    ts_range = [df["timestamp"].min(), df["timestamp"].max()]
    for lim_val, dash_style in [(limit, "dash"), (-limit, "dash")]:
        fig.add_trace(go.Scatter(
            x=ts_range, y=[lim_val, lim_val],
            mode="lines",
            line=dict(color="rgba(255,0,0,0.3)", width=1, dash=dash_style),
            showlegend=False,
            hoverinfo="skip",
        ))

    fig.update_layout(
        title="Position",
        xaxis_title="Timestamp",
        yaxis_title="Position (units)",
        hovermode="x unified",
        height=300,
        margin=dict(l=60, r=20, t=40, b=30),
        legend=dict(orientation="h", y=1.15),
    )
    return fig


def make_trades_fig(
    fills: list[dict],
    df: pd.DataFrame,
) -> go.Figure:
    """Mid-price line with buy/sell fill markers overlaid."""
    fig = go.Figure()
    products = sorted(df["product"].unique())

    # We don't have mid_price in the events df, so we skip the price line
    # and just show fills positioned by price. If we add mid_price later,
    # we can overlay it.

    # Group fills by product
    fills_by_product: dict[str, list[dict]] = {}
    for f in fills:
        fills_by_product.setdefault(f["symbol"], []).append(f)

    for product in products:
        pf = fills_by_product.get(product, [])
        if not pf:
            continue

        buys = [f for f in pf if f["side"] == "BUY"]
        sells = [f for f in pf if f["side"] == "SELL"]

        if buys:
            fig.add_trace(go.Scatter(
                x=[f["timestamp"] for f in buys],
                y=[f["price"] for f in buys],
                name=f"{product} BUY",
                mode="markers",
                marker=dict(
                    symbol="triangle-up",
                    size=8,
                    color="green",
                    line=dict(width=1, color="darkgreen"),
                ),
                hovertemplate=(
                    f"{product} BUY<br>t=%{{x}}<br>"
                    "price=%{y}<br>"
                    f"qty=%{{text}}<extra></extra>"
                ),
                text=[f["quantity"] for f in buys],
            ))

        if sells:
            fig.add_trace(go.Scatter(
                x=[f["timestamp"] for f in sells],
                y=[f["price"] for f in sells],
                name=f"{product} SELL",
                mode="markers",
                marker=dict(
                    symbol="triangle-down",
                    size=8,
                    color="red",
                    line=dict(width=1, color="darkred"),
                ),
                hovertemplate=(
                    f"{product} SELL<br>t=%{{x}}<br>"
                    "price=%{y}<br>"
                    f"qty=%{{text}}<extra></extra>"
                ),
                text=[f["quantity"] for f in sells],
            ))

    fig.update_layout(
        title="Trades",
        xaxis_title="Timestamp",
        yaxis_title="Price",
        hovermode="x unified",
        height=350,
        margin=dict(l=60, r=20, t=40, b=30),
        legend=dict(orientation="h", y=1.15),
    )
    return fig


def make_dashboard_figures(
    df: pd.DataFrame,
    fills: list[dict],
    limits: dict[str, int] | None = None,
) -> tuple[go.Figure, go.Figure, go.Figure]:
    """Build all three dashboard figures."""
    return (
        make_pnl_fig(df),
        make_position_fig(df, limits),
        make_trades_fig(fills, df),
    )
