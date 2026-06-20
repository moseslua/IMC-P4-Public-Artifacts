"""Tab 1: Market View — price/spread, depth, and trade figures."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


def make_price_spread_fig(
    prices_df: pd.DataFrame,
    trades_df: pd.DataFrame | None,
    product: str,
) -> go.Figure:
    """Price chart with bid/ask L1–L3, shaded spread, and trade markers."""
    fig = go.Figure()
    pdf = prices_df[prices_df["product"] == product].sort_values("timestamp")

    if pdf.empty:
        fig.update_layout(title=f"{product} — No price data")
        return fig

    ts = pdf["timestamp"]

    # Bid levels (blue shades, darkest = L1)
    bid_colors = ["rgba(55, 83, 205, 0.9)", "rgba(55, 83, 205, 0.5)", "rgba(55, 83, 205, 0.25)"]
    ask_colors = ["rgba(228, 62, 62, 0.9)", "rgba(228, 62, 62, 0.5)", "rgba(228, 62, 62, 0.25)"]

    for i in range(1, 4):
        bp = f"bid_price_{i}"
        ap = f"ask_price_{i}"
        if bp in pdf.columns and pdf[bp].notna().any():
            fig.add_trace(go.Scattergl(
                x=ts, y=pdf[bp], name=f"Bid L{i}",
                mode="lines", line=dict(color=bid_colors[i - 1], width=1),
                hovertemplate=f"Bid L{i}: %{{y}}<extra></extra>",
            ))
        if ap in pdf.columns and pdf[ap].notna().any():
            fig.add_trace(go.Scattergl(
                x=ts, y=pdf[ap], name=f"Ask L{i}",
                mode="lines", line=dict(color=ask_colors[i - 1], width=1),
                hovertemplate=f"Ask L{i}: %{{y}}<extra></extra>",
            ))

    # Shaded spread band between best bid and best ask
    if "bid_price_1" in pdf.columns and "ask_price_1" in pdf.columns:
        bid1 = pdf["bid_price_1"].dropna()
        ask1 = pdf["ask_price_1"].dropna()
        common = bid1.index.intersection(ask1.index)
        if len(common) > 0:
            fig.add_trace(go.Scattergl(
                x=pdf.loc[common, "timestamp"],
                y=pdf.loc[common, "ask_price_1"],
                mode="lines", line=dict(width=0), showlegend=False,
                hoverinfo="skip",
            ))
            fig.add_trace(go.Scattergl(
                x=pdf.loc[common, "timestamp"],
                y=pdf.loc[common, "bid_price_1"],
                mode="lines", line=dict(width=0), showlegend=False,
                fill="tonexty", fillcolor="rgba(200, 200, 200, 0.2)",
                hoverinfo="skip",
            ))

    # Mid price dashed
    if "mid_price" in pdf.columns:
        fig.add_trace(go.Scattergl(
            x=ts, y=pdf["mid_price"], name="Mid",
            mode="lines", line=dict(color="gray", width=1, dash="dash"),
            hovertemplate="Mid: %{y}<extra></extra>",
        ))

    # Trade markers
    if trades_df is not None:
        tdf = trades_df[trades_df["symbol"] == product] if "symbol" in trades_df.columns else pd.DataFrame()
        if not tdf.empty:
            fig.add_trace(go.Scattergl(
                x=tdf["timestamp"], y=tdf["price"],
                name="Trades", mode="markers",
                marker=dict(
                    symbol="diamond", size=7,
                    color="orange",
                    line=dict(width=1, color="darkorange"),
                ),
                text=[f"qty={q}" for q in tdf["quantity"]],
                hovertemplate="Trade: %{y} × %{text}<br>t=%{x}<extra></extra>",
            ))

    fig.update_layout(
        title=f"{product} — Price & Spread",
        xaxis_title="Timestamp",
        yaxis_title="Price",
        hovermode="x unified",
        height=450,
        margin=dict(l=60, r=20, t=40, b=30),
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def make_depth_fig(prices_df: pd.DataFrame, product: str) -> go.Figure:
    """Depth at each level over time — bid volumes as negative, ask as positive.

    Uses Scattergl with step interpolation and stacked fills for performance
    (handles 10K+ timestamps without lag, unlike go.Bar).
    """
    fig = go.Figure()
    pdf = prices_df[prices_df["product"] == product].sort_values("timestamp")

    if pdf.empty:
        fig.update_layout(title=f"{product} — No depth data")
        return fig

    ts = pdf["timestamp"]
    # L1 most opaque, L3 faintest. Render L3 first (back) to L1 last (front).
    bid_fills = ["rgba(55, 83, 205, 0.7)", "rgba(55, 83, 205, 0.5)", "rgba(55, 83, 205, 0.3)"]
    bid_lines = ["rgba(55, 83, 205, 0.9)", "rgba(55, 83, 205, 0.7)", "rgba(55, 83, 205, 0.5)"]
    ask_fills = ["rgba(228, 62, 62, 0.7)", "rgba(228, 62, 62, 0.5)", "rgba(228, 62, 62, 0.3)"]
    ask_lines = ["rgba(228, 62, 62, 0.9)", "rgba(228, 62, 62, 0.7)", "rgba(228, 62, 62, 0.5)"]

    # Render back-to-front (L3, L2, L1) so L1 is most visible on top
    for i in reversed(range(1, 4)):
        bv = f"bid_volume_{i}"
        av = f"ask_volume_{i}"
        if bv in pdf.columns and pdf[bv].notna().any():
            fig.add_trace(go.Scattergl(
                x=ts, y=-pdf[bv].abs(), name=f"Bid Vol L{i}",
                mode="lines",
                line=dict(shape="hv", width=0.5, color=bid_lines[i - 1]),
                fill="tozeroy", fillcolor=bid_fills[i - 1],
                hovertemplate=f"Bid L{i}: %{{customdata}}<extra></extra>",
                customdata=pdf[bv].abs(),
            ))
        if av in pdf.columns and pdf[av].notna().any():
            fig.add_trace(go.Scattergl(
                x=ts, y=pdf[av].abs(), name=f"Ask Vol L{i}",
                mode="lines",
                line=dict(shape="hv", width=0.5, color=ask_lines[i - 1]),
                fill="tozeroy", fillcolor=ask_fills[i - 1],
                hovertemplate=f"Ask L{i}: %{{y}}<extra></extra>",
            ))

    fig.update_layout(
        title=f"{product} — Depth",
        xaxis_title="Timestamp",
        yaxis_title="Volume (bid ↓ / ask ↑)",
        hovermode="x unified",
        height=250,
        margin=dict(l=60, r=20, t=40, b=30),
        legend=dict(orientation="h", y=1.15),
    )
    return fig


def make_trade_histogram(
    trades_df: pd.DataFrame | None,
    product: str,
) -> go.Figure:
    """Horizontal histogram of total trade volume at each distinct price."""
    fig = go.Figure()

    if trades_df is None or trades_df.empty:
        fig.update_layout(title=f"{product} — No trades")
        return fig

    tdf = trades_df[trades_df["symbol"] == product] if "symbol" in trades_df.columns else pd.DataFrame()
    if tdf.empty:
        fig.update_layout(title=f"{product} — No trades")
        return fig

    vol_by_price = tdf.groupby("price")["quantity"].sum().sort_index()

    fig.add_trace(go.Bar(
        y=vol_by_price.index.astype(str),
        x=vol_by_price.values,
        orientation="h",
        marker_color="orange",
        text=vol_by_price.values,
        textposition="auto",
        hovertemplate="Price %{y}: %{x} units<extra></extra>",
    ))

    fig.update_layout(
        title=f"{product} — Trade Volume by Price",
        xaxis_title="Total Volume",
        yaxis_title="Price",
        height=300,
        margin=dict(l=80, r=20, t=40, b=30),
    )
    return fig
