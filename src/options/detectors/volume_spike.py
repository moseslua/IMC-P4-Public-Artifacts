"""Volume spike detector — flags strikes where volume exceeds rolling mean + N std."""

from __future__ import annotations

import pandas as pd

from src.options.schema import UnusualActivity
from src.options.detectors._base import _severity_from_z


def detect(chain_df: pd.DataFrame, *, z_threshold: float = 2.0, window: int = 20) -> list[UnusualActivity]:
    """Flag strikes with volume significantly above rolling mean.

    Volume is approximated by ``last_trade_qty`` summed per
    (timestamp, strike, side).  Requires at least *window* + 1
    distinct timestamps per strike-side to produce a rolling
    estimate.
    """
    if chain_df.empty or "last_trade_qty" not in chain_df.columns:
        return []

    df = chain_df.copy()
    df["last_trade_qty"] = pd.to_numeric(df["last_trade_qty"], errors="coerce").fillna(0)

    # Aggregate volume per timestamp / strike / side
    vol = (
        df.groupby(["timestamp", "strike", "side"], sort=False)["last_trade_qty"]
        .sum()
        .reset_index()
        .rename(columns={"last_trade_qty": "volume"})
    )

    alerts: list[UnusualActivity] = []
    for (strike, side), grp in vol.groupby(["strike", "side"], sort=False):
        grp = grp.sort_values("timestamp").reset_index(drop=True)
        if len(grp) < window + 1:
            continue
        grp["roll_mean"] = grp["volume"].rolling(window=window, min_periods=window).mean()
        grp["roll_std"] = grp["volume"].rolling(window=window, min_periods=window).std()
        grp["z"] = (grp["volume"] - grp["roll_mean"]) / (grp["roll_std"] + 1e-12)

        flagged = grp[grp["z"] > z_threshold]
        for _, row in flagged.iterrows():
            z = float(row["z"])
            alerts.append(
                UnusualActivity(
                    timestamp=int(row["timestamp"]),
                    alert_type="volume_spike",
                    severity=_severity_from_z(z),
                    strikes=[int(strike)],
                    sides=[side],
                    description=(
                        f"Volume spike at strike {strike} {side}: "
                        f"volume={row['volume']:.0f} vs rolling_mean={row['roll_mean']:.1f} (z={z:.2f})"
                    ),
                    metrics={"volume": float(row["volume"]), "roll_mean": float(row["roll_mean"]), "z": z},
                    related_opportunities=[],
                )
            )
    return alerts
