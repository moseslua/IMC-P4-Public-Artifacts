"""Dash app for browsing portal-submission timeseries artifacts.

Separate entry point from `src/dashboard/app.py` (which is a per-run
backtest viewer). This app drives the listing + per-submission detail
pages produced by `scripts/portal_rich_export.py`.

Usage:
    python -m src.dashboard.portal_app                 # listing view
    python -m src.dashboard.portal_app --submission 282720  # detail view
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dash import Dash, html

from src.dashboard.app import find_open_port
from src.dashboard.pages import portal_listing, portal_submission_detail


REPO = Path(__file__).resolve().parents[2]
PORTAL_ROOT = REPO / "backtests" / "portal"


def _find_submission_paths(submission_id: str) -> tuple[Path, Path]:
    """Locate the parquet + json for `submission_id` under PORTAL_ROOT."""
    for parquet_path in PORTAL_ROOT.rglob("timeseries.parquet"):
        if parquet_path.parent.name == submission_id:
            json_path = parquet_path.parent / "timeseries.json"
            if json_path.is_file():
                return parquet_path, json_path
    raise FileNotFoundError(
        f"no timeseries artifacts found for submission {submission_id!r}. "
        f"Run `python scripts/portal_rich_export.py --submission {submission_id}` "
        f"to generate."
    )


def create_app(submission_id: str | None = None) -> Dash:
    """Create a Dash app.

    - submission_id=None → listing page
    - submission_id="<id>" → per-submission detail page
    """
    app = Dash(__name__, title="Portal submissions")
    if submission_id:
        pq_path, json_path = _find_submission_paths(submission_id)
        app.layout = portal_submission_detail.build_layout(pq_path, json_path)
    else:
        app.layout = html.Div(
            portal_listing.build_layout(PORTAL_ROOT).children,
            style={"fontFamily": "system-ui, sans-serif",
                   "padding": "10px 20px"},
        )
    return app


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--submission", help="Submission id for detail view "
                   "(omit for listing)")
    p.add_argument("--port", type=int, default=None,
                   help="Port (default: first open in 8050-8060)")
    args = p.parse_args()
    try:
        app = create_app(args.submission)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        return 1
    port = args.port or find_open_port()
    print(f"Portal dashboard → http://127.0.0.1:{port}/")
    app.run(debug=False, port=port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
