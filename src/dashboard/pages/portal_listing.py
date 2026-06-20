"""Portal-submission listing page.

Loads every `timeseries.json` under `backtests/portal/**/<id>/` into a
sortable Dash DataTable, with click-through to the per-submission
detail page.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


PORTAL_ROOT = Path("backtests/portal")


def load_listing(portal_root: Path | None = None) -> pd.DataFrame:
    """Return a DataFrame of one row per discovered timeseries.json."""
    root = Path(portal_root) if portal_root else PORTAL_ROOT
    rows: list[dict] = []
    for json_path in root.rglob("timeseries.json"):
        try:
            summary = json.loads(json_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        # Flatten pnl_by_product into a stringified column for table display
        pnl_per = summary.get("pnl_by_product") or {}
        rows.append({
            "submission_id": summary.get("submission_id", json_path.parent.name),
            "round": summary.get("round", 0),
            "variant_id": summary.get("variant_id", ""),
            "day_range": ", ".join(str(d) for d in summary.get("day_range", [])),
            "total_pnl": summary.get("total_pnl", 0.0),
            "pnl_detail": " / ".join(
                f"{p}: {v:+.0f}" for p, v in sorted(pnl_per.items())
            ),
            "tier1_rate": summary.get("reconcile_tier1_rate", 0.0),
            "fill_ratio": summary.get("fill_ratio", 0.0),
            "cash_drift": summary.get("cash_drift", 0.0),
            "fills_total": summary.get("fills_total", 0),
            "built_at": summary.get("built_at", ""),
            "parquet_path": str(json_path.parent / "timeseries.parquet"),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["round", "submission_id"], ascending=[False, True]).reset_index(drop=True)


def build_layout(portal_root: Path | None = None):
    """Build the Dash layout for the listing page."""
    # Lazy import so unit tests don't require Dash
    from dash import html, dcc, dash_table

    df = load_listing(portal_root)
    if df.empty:
        return html.Div([
            html.H2("Portal submissions"),
            html.P(
                "No `timeseries.json` found under `backtests/portal/`. "
                "Run `python scripts/portal_rich_export.py --all` to backfill.",
                style={"color": "#b00"},
            ),
        ])

    # Keep raw numerics (for sort) alongside formatted strings (for display).
    # Dash DataTable with type="numeric" uses the raw number for sort and
    # applies `format.specifier` (d3-format syntax) for display.
    df_display = df.copy()
    # submission_id is a string like "7914"; coerce to int for numeric sort.
    # Falls back to 0 for non-numeric IDs (shouldn't happen for portal IDs).
    df_display["submission_id"] = df_display["submission_id"].map(
        lambda s: int(s) if str(s).isdigit() else 0
    )
    df_display["tier1_pct"] = df_display["tier1_rate"] * 100
    df_display["fill_ratio_num"] = df_display["fill_ratio"]
    df_display["total_pnl_num"] = df_display["total_pnl"]
    df_display["cash_drift_num"] = df_display["cash_drift"]

    # Portal submission IDs are integers stored as strings (e.g. "7914",
    # "282720"). Tag as numeric so the DataTable sorts 7914 BEFORE 10197
    # BEFORE 282720 — not lexicographically (which would put 7914 last
    # because "7" > "1" > "2" as characters). Same treatment for total_pnl
    # and cash_drift (displayed as formatted strings; sort needs numeric).
    columns = [
        {"name": "Sub ID", "id": "submission_id", "type": "numeric"},
        {"name": "R", "id": "round", "type": "numeric"},
        {"name": "Variant", "id": "variant_id"},
        {"name": "Days", "id": "day_range"},
        {"name": "Total PnL", "id": "total_pnl_num", "type": "numeric",
         "format": {"specifier": "+,.0f"}},
        {"name": "PnL by Product", "id": "pnl_detail"},
        {"name": "Tier-1 %", "id": "tier1_pct", "type": "numeric",
         "format": {"specifier": ".2f"}},
        {"name": "Fill Ratio", "id": "fill_ratio_num", "type": "numeric",
         "format": {"specifier": ".4f"}},
        {"name": "Drift", "id": "cash_drift_num", "type": "numeric",
         "format": {"specifier": "+.2f"}},
        {"name": "Fills", "id": "fills_total", "type": "numeric"},
        {"name": "Built", "id": "built_at"},
    ]

    return html.Div([
        html.H2("Portal submissions"),
        html.P(
            f"{len(df)} submissions with timeseries artifacts. "
            f"Click a row to view detail.",
            style={"color": "#666"},
        ),
        dash_table.DataTable(
            id="portal-listing-table",
            data=df_display.to_dict("records"),
            columns=columns,
            sort_action="native",
            filter_action="native",
            page_size=30,
            style_cell={
                "fontFamily": "ui-monospace, monospace",
                "fontSize": "13px",
                "padding": "4px 8px",
                "textAlign": "right",
            },
            style_cell_conditional=[
                {"if": {"column_id": col}, "textAlign": "left"}
                for col in ("submission_id", "variant_id", "day_range",
                            "pnl_detail", "built_at")
            ],
            style_header={
                "fontWeight": "bold",
                "backgroundColor": "#f4f4f4",
            },
            row_selectable="single",
        ),
        dcc.Store(id="portal-listing-raw", data=df.to_dict("records")),
    ])
