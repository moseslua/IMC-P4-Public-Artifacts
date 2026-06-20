"""Smile anomaly detector — sudden kink or discontinuity in fitted smile."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.options.schema import UnusualActivity
from src.options.detectors._base import _severity_from_z


def detect(chain_df: pd.DataFrame, *, residual_threshold: float = 0.10) -> list[UnusualActivity]:
    """Flag timestamps where the max absolute smile residual exceeds threshold."""
    if chain_df.empty or "smile_residual" not in chain_df.columns:
        return []

    df = chain_df[["timestamp", "smile_residual"]].copy()
    df["smile_residual"] = pd.to_numeric(df["smile_residual"], errors="coerce")
    df = df.dropna(subset=["smile_residual"])
    if df.empty:
        return []

    max_res = (
        df.groupby("timestamp", sort=False)["smile_residual"]
        .apply(lambda x: float(np.max(np.abs(x))))
        .reset_index()
        .rename(columns={"smile_residual": "max_residual"})
    )

    flagged = max_res[max_res["max_residual"] > residual_threshold]
    alerts: list[UnusualActivity] = []
    for _, row in flagged.iterrows():
        val = float(row["max_residual"])
        z = val / (residual_threshold + 1e-12)
        alerts.append(
            UnusualActivity(
                timestamp=int(row["timestamp"]),
                alert_type="smile_anomaly",
                severity=_severity_from_z(z),
                strikes=[],
                sides=[],
                description=(
                    f"Smile anomaly: max |residual|={val:.4f} "
                    f"(threshold {residual_threshold})"
                ),
                metrics={"max_residual": val, "threshold": residual_threshold},
                related_opportunities=[],
            )
        )
    return alerts
