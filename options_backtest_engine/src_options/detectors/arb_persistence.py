"""Arbitrage persistence detector — no-arb violation stays open for > N ticks."""

from __future__ import annotations

import pandas as pd

from src.options.arb_scanner import scan_arbitrage
from src.options.schema import UnusualActivity
from src.options.detectors._base import _severity_from_z


def detect(chain_df: pd.DataFrame, *, min_ticks: int = 5) -> list[UnusualActivity]:
    """Flag arbitrage violations that persist across *min_ticks* consecutive timestamps.

    Uses ``scan_arbitrage`` to find violations per timestamp, then
    checks for consecutive runs of the same violation signature.
    """
    if chain_df.empty:
        return []

    violations = scan_arbitrage(chain_df)
    if not violations:
        return []

    # Build DataFrame of violations
    rows = []
    for v in violations:
        rows.append(
            {
                "timestamp": v.timestamp,
                "violation_type": v.violation_type,
                "strikes": tuple(v.strikes),
                "sides": tuple(v.sides),
            }
        )
    vdf = pd.DataFrame(rows)

    alerts: list[UnusualActivity] = []
    for (vtype, strikes, sides), grp in vdf.groupby(
        ["violation_type", "strikes", "sides"], sort=False
    ):
        grp = grp.sort_values("timestamp").reset_index(drop=True)
        if len(grp) < min_ticks:
            continue

        # Find consecutive runs
        timestamps = grp["timestamp"].tolist()
        run_start = 0
        for i in range(1, len(timestamps)):
            if timestamps[i] != timestamps[i - 1] + 1:
                run_len = i - run_start
                if run_len >= min_ticks:
                    z = run_len / min_ticks
                    alerts.append(
                        UnusualActivity(
                            timestamp=timestamps[i - 1],
                            alert_type="arb_persistence",
                            severity=_severity_from_z(z),
                            strikes=list(strikes),
                            sides=list(sides),
                            description=(
                                f"Arb violation '{vtype}' persisted for {run_len} "
                                f"consecutive ticks ({strikes} {sides})"
                            ),
                            metrics={
                                "run_length": run_len,
                                "violation_type": vtype,
                                "start_ts": timestamps[run_start],
                            },
                            related_opportunities=[],
                        )
                    )
                run_start = i

        # Tail run
        run_len = len(timestamps) - run_start
        if run_len >= min_ticks:
            z = run_len / min_ticks
            alerts.append(
                UnusualActivity(
                    timestamp=timestamps[-1],
                    alert_type="arb_persistence",
                    severity=_severity_from_z(z),
                    strikes=list(strikes),
                    sides=list(sides),
                    description=(
                        f"Arb violation '{vtype}' persisted for {run_len} "
                        f"consecutive ticks ({strikes} {sides})"
                    ),
                    metrics={
                        "run_length": run_len,
                        "violation_type": vtype,
                        "start_ts": timestamps[run_start],
                    },
                    related_opportunities=[],
                )
            )

    return alerts
