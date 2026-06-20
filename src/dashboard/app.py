"""Dash application for backtest result visualization."""

from __future__ import annotations

import socket

from dash import Dash, html, dcc

from src.persistence import load_run
from src.dashboard.figures import make_dashboard_figures


def find_open_port(start: int = 8050, end: int = 8060) -> int:
    """Find the first open port in range [start, end]."""
    for port in range(start, end + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"No open port found in range {start}-{end}")


def create_app(run_dir: str) -> Dash:
    """Create a Dash app displaying results from a run directory.

    Args:
        run_dir: Path to a persisted run directory containing
                 meta.json, events.parquet/csv, and fills.json.

    Returns:
        Configured Dash app ready to .run().
    """
    df, fills, meta = load_run(run_dir)

    strategy = meta.get("strategy_name", "unknown")
    round_num = meta.get("round", "?")
    day = meta.get("day", "?")
    git_hash = meta.get("git_hash", "?")
    total_pnl = meta.get("total_pnl", {})
    pnl_summary = " | ".join(
        f"{p}: {v:+.2f}" for p, v in sorted(total_pnl.items())
    )

    pnl_fig, pos_fig, trades_fig = make_dashboard_figures(df, fills)

    # Synchronize x-axes across all three charts
    for fig in [pnl_fig, pos_fig, trades_fig]:
        fig.update_layout(xaxis=dict(matches="x"))

    app = Dash(
        __name__,
        title=f"{strategy} R{round_num}D{day}",
    )

    app.layout = html.Div([
        # Header
        html.Div([
            html.H2(
                f"{strategy} — Round {round_num} Day {day}",
                style={"margin": "0", "display": "inline-block"},
            ),
            html.Span(
                f"  git: {git_hash}  |  {pnl_summary}",
                style={
                    "marginLeft": "20px",
                    "color": "#666",
                    "fontSize": "14px",
                },
            ),
        ], style={"padding": "10px 20px", "borderBottom": "1px solid #ddd"}),

        # Charts
        dcc.Graph(id="pnl-chart", figure=pnl_fig),
        dcc.Graph(id="position-chart", figure=pos_fig),
        dcc.Graph(id="trades-chart", figure=trades_fig),
    ], style={"fontFamily": "system-ui, sans-serif"})

    return app
