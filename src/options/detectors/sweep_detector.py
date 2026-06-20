"""Sweep detector — large market orders walking multiple levels.

In options, a sweep is approximated by ``last_trade_qty`` substantially
exceeding the average depth at that strike.
"""

from __future__ import annotations

import pandas as pd

from src.options.schema import UnusualActivity
from src.options.detectors._base import _severity_from_z


def detect(chain_df: pd.DataFrame, *, qty_multiplier: float = 3.0) -> list[UnusualActivity]:
    """Flag rows where ``last_trade_qty`` > *qty_multiplier* × mean depth."""
    if (
        chain_df.empty
        or "last_trade_qty" not in chain_df.columns
        or "depth_bid" not in chain_df.columns
        or "depth_ask" not in chain_df.columns
    ):
        return []

    df = chain_df[
        ["timestamp", "strike", "side", "depth_bid", "depth_ask", "last_trade_qty"]
    ].copy()
    df["last_trade_qty"] = pd.to_numeric(df["last_trade_qty"], errors="coerce")
    df = df.dropna(subset=["last_trade_qty"])
    if df.empty:
        return []

    df["mean_depth"] = (df["depth_bid"] + df["depth_ask"]) / 2.0
    df["ratio"] = df["last_trade_qty"] / (df["mean_depth"] + 1e-12)
    flagged = df[df["ratio"] > qty_multiplier]

    alerts: list[UnusualActivity] = []
    for _, row in flagged.iterrows():
        ratio = float(row["ratio"])
        z = ratio / (qty_multiplier + 1e-12)
        alerts.append(
            UnusualActivity(
                timestamp=int(row["timestamp"]),
                alert_type="sweep",
                severity=_severity_from_z(z),
                strikes=[int(row["strike"])],
                sides=[row["side"]],
                description=(
                    f"Sweep at strike {row['strike']} {row['side']}: "
                    f"qty={row['last_trade_qty']:.0f} vs mean_depth={row['mean_depth']:.1f} "
                    f"(×{ratio:.1f})"
                ),
                metrics={
                    "qty": float(row["last_trade_qty"]),
                    "mean_depth": float(row["mean_depth"]),
                    "ratio": ratio,
                },
                related_opportunities=[],
            )
        )
    return alerts
