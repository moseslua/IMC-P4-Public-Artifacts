"""Flash event detector — underlying moves > X std in Y consecutive ticks."""

from __future__ import annotations

import pandas as pd

from src.options.schema import UnusualActivity
from src.options.detectors._base import _severity_from_z


def detect(
    chain_df: pd.DataFrame,
    *,
    std_threshold: float = 3.0,
    consecutive_ticks: int = 3,
) -> list[UnusualActivity]:
    """Flag periods where the underlying moves abnormally for *consecutive_ticks* ticks."""
    if chain_df.empty or "underlying_mid" not in chain_df.columns:
        return []

    # One underlying price per timestamp
    ts_df = (
        chain_df.groupby("timestamp", sort=True)["underlying_mid"]
        .first()
        .reset_index()
    )
    if len(ts_df) < consecutive_ticks + 1:
        return []

    ts_df["return"] = ts_df["underlying_mid"].pct_change()
    roll_std = ts_df["return"].rolling(window=20, min_periods=5).std()
    ts_df["z"] = ts_df["return"].abs() / (roll_std + 1e-12)
    ts_df["flag"] = ts_df["z"] > std_threshold

    # Find runs of flagged ticks
    alerts: list[UnusualActivity] = []
    in_run = False
    run_start = 0
    for i, flagged in enumerate(ts_df["flag"]):
        if flagged and not in_run:
            in_run = True
            run_start = i
        elif not flagged and in_run:
            run_len = i - run_start
            if run_len >= consecutive_ticks:
                sub = ts_df.iloc[run_start:i]
                max_z = float(sub["z"].max())
                alerts.append(
                    UnusualActivity(
                        timestamp=int(sub["timestamp"].iloc[-1]),
                        alert_type="flash_event",
                        severity=_severity_from_z(max_z),
                        strikes=[],
                        sides=[],
                        description=(
                            f"Flash event: underlying moved >{std_threshold}σ "
                            f"for {run_len} consecutive ticks "
                            f"(max z={max_z:.2f})"
                        ),
                        metrics={
                            "max_z": max_z,
                            "run_length": run_len,
                            "start_ts": int(sub["timestamp"].iloc[0]),
                        },
                        related_opportunities=[],
                    )
                )
            in_run = False

    if in_run:
        run_len = len(ts_df) - run_start
        if run_len >= consecutive_ticks:
            sub = ts_df.iloc[run_start:]
            max_z = float(sub["z"].max())
            alerts.append(
                UnusualActivity(
                    timestamp=int(sub["timestamp"].iloc[-1]),
                    alert_type="flash_event",
                    severity=_severity_from_z(max_z),
                    strikes=[],
                    sides=[],
                    description=(
                        f"Flash event: underlying moved >{std_threshold}σ "
                        f"for {run_len} consecutive ticks "
                        f"(max z={max_z:.2f})"
                    ),
                    metrics={
                        "max_z": max_z,
                        "run_length": run_len,
                        "start_ts": int(sub["timestamp"].iloc[0]),
                    },
                    related_opportunities=[],
                )
            )

    return alerts
