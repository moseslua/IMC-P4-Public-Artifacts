"""Depth anomaly detector — sudden disappearance of depth at strikes."""

from __future__ import annotations

import pandas as pd

from src.options.schema import UnusualActivity
from src.options.detectors._base import _severity_from_z


def detect(chain_df: pd.DataFrame, *, drop_threshold: float = 0.5) -> list[UnusualActivity]:
    """Flag strikes where total depth drops by > *drop_threshold* from the prior tick."""
    if (
        chain_df.empty
        or "depth_bid" not in chain_df.columns
        or "depth_ask" not in chain_df.columns
    ):
        return []

    df = chain_df[["timestamp", "strike", "side", "depth_bid", "depth_ask"]].copy()
    df["total_depth"] = df["depth_bid"] + df["depth_ask"]

    alerts: list[UnusualActivity] = []
    for (strike, side), grp in df.groupby(["strike", "side"], sort=False):
        grp = grp.sort_values("timestamp").reset_index(drop=True)
        if len(grp) < 2:
            continue
        grp["prev_depth"] = grp["total_depth"].shift(1)
        grp["drop"] = (grp["prev_depth"] - grp["total_depth"]) / (
            grp["prev_depth"] + 1e-12
        )
        flagged = grp[grp["drop"] > drop_threshold]
        for _, row in flagged.iterrows():
            drop = float(row["drop"])
            z = drop / (drop_threshold + 1e-12)
            alerts.append(
                UnusualActivity(
                    timestamp=int(row["timestamp"]),
                    alert_type="depth_anomaly",
                    severity=_severity_from_z(z),
                    strikes=[int(strike)],
                    sides=[side],
                    description=(
                        f"Depth anomaly at strike {strike} {side}: "
                        f"depth dropped {drop:.1%} "
                        f"({row['prev_depth']:.0f} → {row['total_depth']:.0f})"
                    ),
                    metrics={
                        "drop": drop,
                        "prev_depth": float(row["prev_depth"]),
                        "curr_depth": float(row["total_depth"]),
                    },
                    related_opportunities=[],
                )
            )
    return alerts
