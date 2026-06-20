"""Portal-replay reconciliation harness.

Forced-replay against a portal download: parse the portal's JSON log,
feed its own submitted orders through our fill model, and diff the
resulting fills / position / cash / mid / pnl against the portal's
ground-truth tradeHistory and activitiesLog.

Entry points:
    portal_mid(od)              - shared mid-price rule (matches portal)
    parse_portal_log(path)      - portal download -> PortalRun
    replay_portal_run(run, ...) -> ReplayResult
    write_run_report(...)       - emit summary.md / tick_diffs.csv / .jsonl
    write_report(mode, ...)     - unified scorecard writer ("per_run" | "parity")

Legacy scorecard entry points `write_scorecard` and `write_engine_parity_scorecard`
remain available for one release cycle — prefer `write_report`.
"""

from src.backtester.reconcile.mid_rules import portal_mid
from src.backtester.reconcile.diff_types import (
    PortalRun,
    PortalTick,
    TickDiff,
    ReplayResult,
    RunMetadata,
)
from src.backtester.reconcile.portal_reader import parse_portal_log
from src.backtester.reconcile.replay_runner import replay_portal_run
from src.backtester.reconcile.report import (
    write_run_report,
    write_report,
    write_scorecard,
    write_engine_parity_scorecard,
)

__all__ = [
    "portal_mid",
    "PortalRun",
    "PortalTick",
    "TickDiff",
    "ReplayResult",
    "RunMetadata",
    "parse_portal_log",
    "replay_portal_run",
    "write_run_report",
    "write_report",
    "write_scorecard",
    "write_engine_parity_scorecard",
]
