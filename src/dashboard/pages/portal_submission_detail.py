"""Per-submission detail page.

Loads one `timeseries.parquet` and renders:
  (a) Cumulative PnL curve per product
  (b) Stacked flow-vs-fills panel (bot aggressive flow stacked above our
      fills, segmented by source/side)
  (c) Sticky-vs-fresh market-trade overlay — visible only when the
      submission's `timeseries.json` indicates a v2 Logger was used
      (marker "v2:fresh_mt" present)

For pre-v2 submissions, panel (c) is replaced with an explanatory note.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


def load_submission_parquet(parquet_path: str | Path) -> pd.DataFrame:
    """Load the parquet and return a pandas DataFrame."""
    return pq.read_table(str(parquet_path)).to_pandas()


def load_submission_summary(json_path: str | Path) -> dict:
    """Load the JSON summary document."""
    with open(json_path) as f:
        return json.load(f)


def _is_v2_log(summary: dict) -> bool:
    """A v2 log is one whose source lambdaLog carried the `v2:fresh_mt`
    marker. The exporter doesn't currently propagate this into the summary
    JSON — so for now we heuristically check `builder_version` and
    indirectly via the presence of `fills_by_source` with non-trivial
    breakdown. Future: add a `schema_version` field to timeseries.json."""
    # Placeholder — refine once schema_version is added to summary
    return False


def _pnl_curve_figure(df: pd.DataFrame):
    """Cumulative PnL curve per product."""
    import plotly.graph_objects as go
    fig = go.Figure()
    for product, sub in df.groupby("product"):
        sub = sub.sort_values("timestamp")
        fig.add_trace(go.Scatter(
            x=sub["timestamp"], y=sub["pnl_portal"],
            name=product, mode="lines",
        ))
    fig.update_layout(
        title="Cumulative PnL (portal)",
        xaxis_title="timestamp",
        yaxis_title="PnL",
        height=300,
    )
    return fig


def _flow_vs_fills_figure(df: pd.DataFrame):
    """Stacked bot aggressive flow vs our fills."""
    import plotly.graph_objects as go
    fig = go.Figure()
    # Bot flow (aggressor)
    for product, sub in df.groupby("product"):
        sub = sub.sort_values("timestamp")
        fig.add_trace(go.Bar(
            x=sub["timestamp"], y=sub["bot_sell_flow_qty"] + sub["bot_buy_flow_qty"],
            name=f"{product} bot flow", opacity=0.4,
        ))
        our_fills = (
            sub["fill_qty_intercept_buy"]
            + sub["fill_qty_intercept_sell"]
            + sub["fill_qty_depth_buy"]
            + sub["fill_qty_depth_sell"]
        )
        fig.add_trace(go.Scatter(
            x=sub["timestamp"], y=our_fills,
            name=f"{product} our fills", mode="lines",
        ))
    fig.update_layout(
        title="Aggressive bot flow vs our fills",
        xaxis_title="timestamp",
        yaxis_title="qty",
        height=280,
        barmode="stack",
    )
    return fig


def _sticky_vs_fresh_note():
    """Placeholder note for pre-v2 logs."""
    from dash import html
    return html.Div([
        html.H3("Sticky vs Fresh market_trades"),
        html.P(
            "This submission predates the v2 Logger (`v2:fresh_mt` marker). "
            "Sticky-vs-fresh overlay is only available for v2 submissions. "
            "See `docs/reference/ours-logger-contract.md` for details.",
            style={"color": "#999", "fontStyle": "italic"},
        ),
    ])


def build_layout(parquet_path: str | Path, json_path: str | Path):
    """Build the Dash layout for the per-submission detail page."""
    from dash import html, dcc

    df = load_submission_parquet(parquet_path)
    summary = load_submission_summary(json_path)
    sub_id = summary.get("submission_id", "?")
    round_num = summary.get("round", "?")
    variant = summary.get("variant_id", "")
    total_pnl = summary.get("total_pnl", 0.0)
    tier1 = summary.get("reconcile_tier1_rate", 0.0) * 100
    fill_ratio = summary.get("fill_ratio", 0.0)
    drift = summary.get("cash_drift", 0.0)

    header = html.Div([
        html.H2(f"Submission {sub_id} — R{round_num}"),
        html.P(
            f"Variant: {variant} · Total PnL: {total_pnl:+,.2f} · "
            f"Tier-1: {tier1:.2f}% · Fill ratio: {fill_ratio:.4f} · "
            f"Cash drift: {drift:+.2f}",
            style={"color": "#444"},
        ),
    ])

    panels = [
        header,
        dcc.Graph(figure=_pnl_curve_figure(df)),
        dcc.Graph(figure=_flow_vs_fills_figure(df)),
    ]

    if _is_v2_log(summary):
        # Future: render sticky-vs-fresh overlay for v2 logs.
        panels.append(_sticky_vs_fresh_note())
    else:
        panels.append(_sticky_vs_fresh_note())

    return html.Div(panels, style={"fontFamily": "system-ui, sans-serif",
                                    "padding": "10px 20px"})
