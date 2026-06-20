"""Tab 3: Actor Patterns — visualizations for detector results."""

from __future__ import annotations

import plotly.graph_objects as go

from src.analyzer import detectors


def make_iso_size_fig(result: dict) -> go.Figure:
    """Trade size distribution with spikes highlighted."""
    fig = go.Figure()
    dist = result.get("size_distribution", {})
    if not dist:
        fig.update_layout(title="No trade data")
        return fig

    spike_qtys = {s["qty"] for s in result.get("spikes", [])}
    qtys = sorted(dist.keys())
    counts = [dist[q] for q in qtys]
    colors = ["red" if q in spike_qtys else "steelblue" for q in qtys]

    fig.add_trace(go.Bar(
        x=[str(q) for q in qtys], y=counts,
        marker_color=colors,
        text=counts, textposition="auto",
        hovertemplate="Qty %{x}: %{y} trades<extra></extra>",
    ))

    fig.update_layout(
        title="Trade Size Distribution",
        xaxis_title="Quantity", yaxis_title="Count",
        height=350, margin=dict(l=60, r=20, t=40, b=30),
    )
    return fig


def make_iso_interval_fig(result: dict) -> go.Figure:
    """Autocorrelation of inter-arrival times."""
    fig = go.Figure()
    autocorr = result.get("autocorrelation", [])
    if not autocorr:
        fig.update_layout(title="Insufficient trade data for autocorrelation")
        return fig

    n = len(result.get("inter_arrival_times", []))
    threshold = 2.0 / (n ** 0.5) if n > 0 else 0

    fig.add_trace(go.Bar(
        x=list(range(len(autocorr))), y=autocorr,
        marker_color="steelblue", name="Autocorrelation",
        hovertemplate="Lag %{x}: %{y:.3f}<extra></extra>",
    ))

    # Significance threshold
    if threshold > 0:
        fig.add_hline(y=threshold, line_dash="dash", line_color="red",
                      annotation_text=f"95% threshold ({threshold:.3f})")
        fig.add_hline(y=-threshold, line_dash="dash", line_color="red")

    fig.update_layout(
        title="Trade Inter-Arrival Autocorrelation",
        xaxis_title="Lag", yaxis_title="Autocorrelation",
        height=350, margin=dict(l=60, r=20, t=40, b=30),
    )
    return fig


def make_iso_time_fig(result: dict) -> go.Figure:
    """Heatmap of trade activity within a period."""
    fig = go.Figure()
    bins = result.get("bins", {})
    if not bins:
        fig.update_layout(title="No trade data")
        return fig

    offsets = sorted(bins.keys())
    counts = [bins[o] for o in offsets]

    fig.add_trace(go.Bar(
        x=[str(o) for o in offsets], y=counts,
        marker_color="steelblue",
        hovertemplate="Offset %{x}ms: %{y} trades<extra></extra>",
    ))

    period = result.get("period", 0)
    score = result.get("concentration_score", 0)
    fig.update_layout(
        title=f"Trade Activity within {period}ms period (concentration: {score:.3f})",
        xaxis_title=f"Offset within {period}ms", yaxis_title="Trade Count",
        height=350, margin=dict(l=60, r=20, t=40, b=30),
    )
    return fig


def make_extrema_fig(
    result: dict,
    prices_df,
    trades_df,
    product: str,
) -> go.Figure:
    """Price chart with extrema points and nearby trades highlighted."""
    import pandas as pd

    fig = go.Figure()
    pdf = prices_df[prices_df["product"] == product].sort_values("timestamp")

    if pdf.empty:
        fig.update_layout(title="No price data")
        return fig

    # Price line
    if "mid_price" in pdf.columns:
        fig.add_trace(go.Scattergl(
            x=pdf["timestamp"], y=pdf["mid_price"],
            name="Mid Price", mode="lines",
            line=dict(color="gray", width=1),
        ))

    # Extrema points
    extrema = result.get("extrema_points", [])
    mins = [e for e in extrema if e["type"] == "min"]
    maxs = [e for e in extrema if e["type"] == "max"]

    if mins:
        fig.add_trace(go.Scatter(
            x=[e["timestamp"] for e in mins],
            y=[e["price"] for e in mins],
            name="Local Min", mode="markers",
            marker=dict(symbol="triangle-down", size=8, color="blue"),
        ))
    if maxs:
        fig.add_trace(go.Scatter(
            x=[e["timestamp"] for e in maxs],
            y=[e["price"] for e in maxs],
            name="Local Max", mode="markers",
            marker=dict(symbol="triangle-up", size=8, color="red"),
        ))

    # Trades
    if trades_df is not None:
        col = "symbol" if "symbol" in trades_df.columns else "product"
        tdf = trades_df[trades_df[col] == product]
        if not tdf.empty:
            fig.add_trace(go.Scatter(
                x=tdf["timestamp"], y=tdf["price"],
                name="Trades", mode="markers",
                marker=dict(symbol="diamond", size=6, color="orange"),
            ))

    min_r = result.get("min_ratio", 0)
    max_r = result.get("max_ratio", 0)
    fig.update_layout(
        title=f"Extrema Reactivity — {min_r:.0%} trades near min, {max_r:.0%} near max",
        xaxis_title="Timestamp", yaxis_title="Price",
        height=400, margin=dict(l=60, r=20, t=40, b=30),
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def make_twap_fig(result: dict) -> go.Figure:
    """Summary of detected TWAP-like sequences."""
    fig = go.Figure()
    seqs = result.get("sequences", [])
    if not seqs:
        fig.update_layout(title="No TWAP-like sequences detected")
        return fig

    fig.add_trace(go.Bar(
        x=[f"Seq {i+1}" for i in range(len(seqs))],
        y=[s["regularity_score"] for s in seqs],
        text=[f"n={s['count']}, avg_int={s['avg_interval']:.0f}ms, avg_sz={s['avg_size']:.0f}"
              for s in seqs],
        textposition="auto",
        marker_color="steelblue",
    ))

    fig.update_layout(
        title="TWAP-Like Sequences (by regularity score)",
        xaxis_title="Sequence", yaxis_title="Regularity Score",
        height=350, margin=dict(l=60, r=20, t=40, b=30),
    )
    return fig


def make_vwap_fig(result: dict) -> go.Figure:
    """Scatter of trade size vs depth at trade price."""
    fig = go.Figure()
    pairs = result.get("pairs", [])
    if not pairs:
        fig.update_layout(title="Insufficient data for VWAP analysis")
        return fig

    fig.add_trace(go.Scatter(
        x=[p["depth_at_price"] for p in pairs],
        y=[p["trade_size"] for p in pairs],
        mode="markers",
        marker=dict(color="steelblue", size=8, opacity=0.6),
        hovertemplate="Depth: %{x}<br>Trade Size: %{y}<extra></extra>",
    ))

    corr = result.get("correlation", 0)
    fig.update_layout(
        title=f"Trade Size vs Depth at Price (correlation: {corr:.3f})",
        xaxis_title="Depth at Trade Price", yaxis_title="Trade Size",
        height=350, margin=dict(l=60, r=20, t=40, b=30),
    )
    return fig


def make_spike_fig(
    spike_result: dict,
    prices_df,
    product: str,
) -> go.Figure:
    """Spread timeline with spike events color-coded by type."""
    fig = go.Figure()
    pdf = prices_df[prices_df["product"] == product].sort_values(["day", "timestamp"])

    if pdf.empty:
        fig.update_layout(title="No price data")
        return fig

    spread = pdf["ask_price_1"] - pdf["bid_price_1"]
    fig.add_trace(go.Scattergl(
        x=pdf["timestamp"], y=spread,
        name="Spread", mode="lines",
        line=dict(color="gray", width=1),
        hovertemplate="Spread: %{y}<extra></extra>",
    ))

    spikes = spike_result.get("spikes", [])
    type_colors = {"bid_up": "rgba(55, 83, 205, 0.8)", "ask_down": "rgba(228, 62, 62, 0.8)",
                   "both": "rgba(128, 128, 128, 0.8)"}

    for spike_type, color in type_colors.items():
        typed = [s for s in spikes if s["type"] == spike_type]
        if typed:
            fig.add_trace(go.Scattergl(
                x=[s["timestamp"] for s in typed],
                y=[s["spread"] for s in typed],
                name=spike_type,
                mode="markers",
                marker=dict(size=5, color=color),
                hovertemplate=f"{spike_type}: spread=%{{y}}, bid=%{{customdata[0]}}, ask=%{{customdata[1]}}<extra></extra>",
                customdata=[[s["bid"], s["ask"]] for s in typed],
            ))

    typical = spike_result.get("typical_spread", 0)
    n_spikes = len(spikes)
    types = spike_result.get("spike_types", {})
    fig.update_layout(
        title=f"Orderbook Spikes — {n_spikes} events (typical spread: {typical:.0f}, types: {types})",
        xaxis_title="Timestamp", yaxis_title="Spread",
        height=400, margin=dict(l=60, r=20, t=50, b=30),
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def make_aggressive_trades_fig(agg_result: dict) -> go.Figure:
    """Volume breakdown by side plus cumulative imbalance."""
    import numpy as np

    fig = go.Figure()
    summary = agg_result.get("summary", {})
    trades = agg_result.get("trades", [])

    if not summary:
        fig.update_layout(title="No trade data")
        return fig

    # Volume bars
    sides = ["AGG_BUY", "AGG_SELL", "PASSIVE"]
    colors = ["rgba(34, 139, 34, 0.8)", "rgba(228, 62, 62, 0.8)", "rgba(150, 150, 150, 0.6)"]
    volumes = [summary.get(s, {}).get("volume", 0) for s in sides]
    counts = [summary.get(s, {}).get("count", 0) for s in sides]

    fig.add_trace(go.Bar(
        x=sides, y=volumes,
        marker_color=colors,
        text=[f"{v} vol ({c} trades)" for v, c in zip(volumes, counts)],
        textposition="auto",
        hovertemplate="%{x}: %{y} volume<extra></extra>",
    ))

    buy_vol = summary.get("AGG_BUY", {}).get("volume", 0)
    sell_vol = summary.get("AGG_SELL", {}).get("volume", 0)
    total = buy_vol + sell_vol
    ratio = f"{sell_vol/buy_vol:.1f}:1 sell" if buy_vol > 0 else "no buys"

    fig.update_layout(
        title=f"Aggressive Trade Breakdown — {ratio} imbalance ({total} total aggressive vol)",
        xaxis_title="Side", yaxis_title="Volume",
        height=350, margin=dict(l=60, r=20, t=50, b=30),
    )
    return fig
