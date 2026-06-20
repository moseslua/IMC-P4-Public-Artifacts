"""IV jump detector — flags per-strike IV changes exceeding a threshold."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.options.schema import UnusualActivity
from src.options.detectors._base import _severity_from_z


def detect(chain_df: pd.DataFrame, *, iv_threshold: float = 0.05) -> list[UnusualActivity]:
    """Flag IV changes > *iv_threshold* in a single tick.

    Distinguishes underlying-driven moves (most strikes shift
    similarly) from strike-specific jumps.
    """
    if chain_df.empty or "iv" not in chain_df.columns:
        return []

    df = chain_df[["timestamp", "strike", "side", "iv"]].copy()
    df["iv"] = pd.to_numeric(df["iv"], errors="coerce")
    df = df.dropna(subset=["iv"])
    if df.empty:
        return []

    alerts: list[UnusualActivity] = []

    # Per-strike IV diffs
    for (strike, side), grp in df.groupby(["strike", "side"], sort=False):
        grp = grp.sort_values("timestamp").reset_index(drop=True)
        grp["iv_diff"] = grp["iv"].diff().abs()
        flagged = grp[grp["iv_diff"] > iv_threshold]
        for _, row in flagged.iterrows():
            alerts.append(
                {
                    "timestamp": int(row["timestamp"]),
                    "strike": int(strike),
                    "side": side,
                    "iv_diff": float(row["iv_diff"]),
                    "iv": float(row["iv"]),
                }
            )

    if not alerts:
        return []

    # Build a quick lookup of per-timestamp mean IV jump to classify driver
    alert_df = pd.DataFrame(alerts)
    ts_mean_jump = (
        alert_df.groupby("timestamp")["iv_diff"]
        .mean()
        .to_dict()
    )

    results: list[UnusualActivity] = []
    for _, row in alert_df.iterrows():
        ts = int(row["timestamp"])
        mean_jump = ts_mean_jump.get(ts, 0.0)
        iv_diff = float(row["iv_diff"])
        # If this strike's jump is within 2x the timestamp mean, treat as underlying-driven
        driver = "underlying" if iv_diff <= 2.0 * mean_jump else "strike_specific"
        z = iv_diff / (iv_threshold + 1e-12)
        results.append(
            UnusualActivity(
                timestamp=ts,
                alert_type="iv_jump",
                severity=_severity_from_z(z),
                strikes=[int(row["strike"])],
                sides=[row["side"]],
                description=(
                    f"IV jump {driver} at strike {row['strike']} {row['side']}: "
                    f"|ΔIV|={iv_diff:.4f}"
                ),
                metrics={"iv_diff": iv_diff, "driver": driver, "iv": float(row["iv"])},
                related_opportunities=[],
            )
        )
    return results
