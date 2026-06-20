"""Term structure dislocation detector — calendar spread blows out."""

from __future__ import annotations

import pandas as pd

from src.options.schema import UnusualActivity
from src.options.detectors._base import _severity_from_z


def detect(chain_df: pd.DataFrame, *, z_threshold: float = 2.0) -> list[UnusualActivity]:
    """Flag timestamps where the IV spread across tenors exceeds historical norms.

    Skips when the chain contains only a single expiry (one unique
    ``tte`` value).
    """
    if chain_df.empty or "tte" not in chain_df.columns or "iv" not in chain_df.columns:
        return []

    df = chain_df[["timestamp", "tte", "iv"]].copy()
    df["iv"] = pd.to_numeric(df["iv"], errors="coerce")
    df = df.dropna(subset=["iv"])

    if df["tte"].nunique() < 2:
        return []

    # Per-timestamp mean IV per tenor, then spread (max - min mean IV)
    tenor_iv = (
        df.groupby(["timestamp", "tte"], sort=False)["iv"]
        .mean()
        .reset_index()
        .rename(columns={"iv": "mean_iv"})
    )
    spreads = (
        tenor_iv.groupby("timestamp", sort=False)["mean_iv"]
        .agg(lambda x: float(x.max() - x.min()))
        .reset_index()
        .rename(columns={"mean_iv": "spread"})
    )

    if len(spreads) < 2:
        return []

    mean_spread = float(spreads["spread"].mean())
    std_spread = float(spreads["spread"].std())
    if std_spread <= 1e-12:
        return []

    spreads["z"] = (spreads["spread"] - mean_spread) / std_spread
    flagged = spreads[spreads["z"] > z_threshold]

    alerts: list[UnusualActivity] = []
    for _, row in flagged.iterrows():
        z = float(row["z"])
        alerts.append(
            UnusualActivity(
                timestamp=int(row["timestamp"]),
                alert_type="term_dislocation",
                severity=_severity_from_z(z),
                strikes=[],
                sides=[],
                description=(
                    f"Term structure dislocation: IV spread={row['spread']:.4f} "
                    f"(z={z:.2f})"
                ),
                metrics={"spread": float(row["spread"]), "mean_spread": mean_spread, "z": z},
                related_opportunities=[],
            )
        )
    return alerts
