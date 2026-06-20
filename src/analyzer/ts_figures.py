"""Plotly figure builders for timeseries analysis results."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go


def make_acf_fig(acf_result: dict) -> go.Figure:
    """Bar chart of autocorrelation with significance threshold."""
    fig = go.Figure()

    lags = acf_result.get("lags", [])
    acf = acf_result.get("acf", [])
    sig = acf_result.get("significance", 0)

    if not lags:
        fig.update_layout(title="ACF — No data")
        return fig

    # Interpret
    acf1 = acf[0] if acf else 0
    if acf1 < -sig:
        interpretation = "Mean-Reverting"
    elif acf1 > sig:
        interpretation = "Trending"
    else:
        interpretation = "Random Walk"

    colors = ["rgba(228, 62, 62, 0.8)" if abs(a) > sig else "rgba(150, 150, 150, 0.6)" for a in acf]

    fig.add_trace(go.Bar(
        x=lags, y=acf, name="ACF",
        marker_color=colors,
        hovertemplate="Lag %{x}: %{y:.4f}<extra></extra>",
    ))

    # Significance bands
    fig.add_hline(y=sig, line_dash="dash", line_color="blue", annotation_text=f"+{sig:.4f}")
    fig.add_hline(y=-sig, line_dash="dash", line_color="blue", annotation_text=f"-{sig:.4f}")
    fig.add_hline(y=0, line_color="black", line_width=0.5)

    n_sig = len(acf_result.get("significant_lags", []))
    fig.update_layout(
        title=f"Return Autocorrelation — {interpretation} (lag-1: {acf1:+.4f}, {n_sig} significant lags)",
        xaxis_title="Lag",
        yaxis_title="ACF",
        height=350,
        margin=dict(l=60, r=20, t=50, b=30),
    )
    return fig


def make_variance_ratio_fig(vr_result: dict) -> go.Figure:
    """Bar chart of variance ratios with VR=1 reference line."""
    fig = go.Figure()

    periods = vr_result.get("periods", [])
    vr = vr_result.get("vr", [])

    if not periods:
        fig.update_layout(title="Variance Ratio — No data")
        return fig

    colors = ["rgba(55, 83, 205, 0.8)" if v < 1 else "rgba(228, 62, 62, 0.8)" for v in vr]

    fig.add_trace(go.Bar(
        x=[str(p) for p in periods], y=vr, name="VR(k)",
        marker_color=colors,
        hovertemplate="VR(%{x}) = %{y:.4f}<extra></extra>",
    ))

    fig.add_hline(y=1.0, line_dash="dash", line_color="black",
                  annotation_text="Random Walk (VR=1)")

    fig.update_layout(
        title="Variance Ratio Test — VR < 1: mean-reverting, VR > 1: trending",
        xaxis_title="Period (k)",
        yaxis_title="VR(k)",
        height=350,
        margin=dict(l=60, r=20, t=50, b=30),
    )
    return fig


def make_hurst_fig(hurst_result: dict) -> go.Figure:
    """Log-log R/S plot with fitted slope."""
    fig = go.Figure()

    bs = hurst_result.get("block_sizes", [])
    rs = hurst_result.get("rs_values", [])
    H = hurst_result.get("H", float("nan"))

    if not bs:
        fig.update_layout(title="Hurst Exponent — No data")
        return fig

    log_n = np.log(bs)
    log_rs = np.log(rs)

    fig.add_trace(go.Scatter(
        x=log_n.tolist(), y=log_rs.tolist(), name="R/S data",
        mode="markers",
        marker=dict(size=10, color="rgba(55, 83, 205, 0.9)"),
        hovertemplate="n=%{customdata}: log(R/S)=%{y:.3f}<extra></extra>",
        customdata=bs,
    ))

    # Fitted line
    if len(log_n) >= 2:
        coeffs = np.polyfit(log_n, log_rs, 1)
        fit_y = np.polyval(coeffs, log_n)
        fig.add_trace(go.Scatter(
            x=log_n.tolist(), y=fit_y.tolist(), name=f"H = {H:.4f}",
            mode="lines",
            line=dict(color="rgba(228, 62, 62, 0.8)", dash="dash"),
        ))

    interpretation = "Mean-Reverting" if H < 0.5 else ("Trending" if H > 0.5 else "Random Walk")
    fig.update_layout(
        title=f"Hurst Exponent (R/S method) — H = {H:.4f} ({interpretation})",
        xaxis_title="log(block size)",
        yaxis_title="log(R/S)",
        height=350,
        margin=dict(l=60, r=20, t=50, b=30),
    )
    return fig


def make_sweep_fig(sweep_result: dict) -> go.Figure:
    """Heatmap of PnL across (window, threshold) parameter grid."""
    fig = go.Figure()

    results = sweep_result.get("results", [])
    best = sweep_result.get("best", {})

    if not results:
        fig.update_layout(title="Mean-Reversion Sweep — No data")
        return fig

    # Build grid
    windows = sorted(set(r["window"] for r in results))
    thresholds = sorted(set(r["threshold"] for r in results))
    pnl_grid = np.full((len(thresholds), len(windows)), float("nan"))

    w_idx = {w: i for i, w in enumerate(windows)}
    t_idx = {t: i for i, t in enumerate(thresholds)}

    for r in results:
        pnl_grid[t_idx[r["threshold"]], w_idx[r["window"]]] = r["pnl"]

    fig.add_trace(go.Heatmap(
        z=pnl_grid,
        x=[str(w) for w in windows],
        y=[str(t) for t in thresholds],
        colorscale="RdYlGn",
        hovertemplate="W=%{x}, T=%{y}<br>PnL=%{z:.0f}<extra></extra>",
        colorbar=dict(title="PnL"),
    ))

    best_pnl = best.get("pnl", 0)
    best_w = best.get("window", 0)
    best_t = best.get("threshold", 0)

    fig.update_layout(
        title=f"Mean-Reversion Sweep — Best: W={best_w}, T={best_t}, PnL={best_pnl:.0f}",
        xaxis_title="Window",
        yaxis_title="Threshold",
        height=400,
        margin=dict(l=60, r=20, t=50, b=30),
    )
    return fig
