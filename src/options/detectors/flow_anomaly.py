"""Flow anomaly detector — anomalous put/call ratios and strike clustering."""

from __future__ import annotations

import pandas as pd

from src.options.schema import UnusualActivity
from src.options.detectors._base import _severity_from_z


def detect(chain_df: pd.DataFrame, *, pc_ratio_threshold: float = 2.0) -> list[UnusualActivity]:
    """Detect anomalous put/call volume ratios per timestamp.

    Also flags timestamps where trade flow is clustered in an
    unusually large number of distinct strikes.
    """
    if chain_df.empty or "last_trade_qty" not in chain_df.columns:
        return []

    df = chain_df.copy()
    df["last_trade_qty"] = pd.to_numeric(df["last_trade_qty"], errors="coerce").fillna(0)

    alerts: list[UnusualActivity] = []

    for ts, grp in df.groupby("timestamp", sort=False):
        call_vol = grp.loc[grp["side"] == "C", "last_trade_qty"].sum()
        put_vol = grp.loc[grp["side"] == "P", "last_trade_qty"].sum()
        pc_ratio = put_vol / (call_vol + 1e-12)

        if pc_ratio > pc_ratio_threshold:
            z = pc_ratio / (pc_ratio_threshold + 1e-12)
            alerts.append(
                UnusualActivity(
                    timestamp=int(ts),
                    alert_type="flow_anomaly",
                    severity=_severity_from_z(z),
                    strikes=[],
                    sides=[],
                    description=(
                        f"Put/Call ratio {pc_ratio:.2f} exceeds threshold {pc_ratio_threshold} "
                        f"(put_vol={put_vol:.0f}, call_vol={call_vol:.0f})"
                    ),
                    metrics={"pc_ratio": float(pc_ratio), "put_vol": float(put_vol), "call_vol": float(call_vol)},
                    related_opportunities=[],
                )
            )

        # Strike clustering: many distinct strikes with non-zero volume on same side
        active = grp[grp["last_trade_qty"] > 0]
        for side in ("C", "P"):
            side_active = active[active["side"] == side]
            n_strikes = side_active["strike"].nunique()
            total_strikes = grp[grp["side"] == side]["strike"].nunique()
            if total_strikes > 0 and n_strikes / total_strikes > 0.75 and n_strikes >= 3:
                z = n_strikes / 3.0
                alerts.append(
                    UnusualActivity(
                        timestamp=int(ts),
                        alert_type="flow_anomaly",
                        severity=_severity_from_z(z),
                        strikes=side_active["strike"].unique().astype(int).tolist(),
                        sides=[side],
                        description=(
                            f"Unusual {side} strike clustering: {n_strikes}/{total_strikes} "
                            f"strikes traded at t={ts}"
                        ),
                        metrics={"n_strikes": int(n_strikes), "total_strikes": int(total_strikes)},
                        related_opportunities=[],
                    )
                )

    return alerts
