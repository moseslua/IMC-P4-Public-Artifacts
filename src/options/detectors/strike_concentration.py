"""Strike concentration detector — sudden flow in OTM puts/calls."""

from __future__ import annotations

import pandas as pd

from src.options.schema import UnusualActivity
from src.options.detectors._base import _severity_from_z


def detect(
    chain_df: pd.DataFrame,
    *,
    min_strikes: int = 3,
    otm_threshold: float = 0.05,
) -> list[UnusualActivity]:
    """Flag timestamps with concentrated flow in OTM options.

    OTM is defined by ``moneyness`` < -otm_threshold for puts and
    > +otm_threshold for calls.
    """
    if chain_df.empty or "moneyness" not in chain_df.columns or "last_trade_qty" not in chain_df.columns:
        return []

    df = chain_df.copy()
    df["last_trade_qty"] = pd.to_numeric(df["last_trade_qty"], errors="coerce").fillna(0)

    alerts: list[UnusualActivity] = []
    for ts, grp in df.groupby("timestamp", sort=False):
        for side, otm_sign in (("C", 1), ("P", -1)):
            side_grp = grp[grp["side"] == side]
            if side_grp.empty:
                continue
            # OTM: moneyness > otm_threshold for calls, < -otm_threshold for puts
            if side == "C":
                otm = side_grp[side_grp["moneyness"] > otm_threshold]
            else:
                otm = side_grp[side_grp["moneyness"] < -otm_threshold]

            active = otm[otm["last_trade_qty"] > 0]
            n = active["strike"].nunique()
            if n >= min_strikes:
                z = n / min_strikes
                alerts.append(
                    UnusualActivity(
                        timestamp=int(ts),
                        alert_type="strike_concentration",
                        severity=_severity_from_z(z),
                        strikes=active["strike"].unique().astype(int).tolist(),
                        sides=[side],
                        description=(
                            f"OTM {side} concentration: {n} strikes traded "
                            f"(threshold {min_strikes}) at t={ts}"
                        ),
                        metrics={"n_strikes": int(n), "otm_threshold": otm_threshold},
                        related_opportunities=[],
                    )
                )
    return alerts
