"""Cross-expiry volatility arbitrage scanner — options-todolist.md item #5.

Identifies calendar spread mispricings across tenors by comparing term-structure
residuals net of carry cost and fees.
"""

from __future__ import annotations

import pandas as pd

from src.options.schema import ArbViolation
from src.options.term_structure import analyze_term_structure


def scan_cross_expiry_arb(
    chain_df: pd.DataFrame,
    threshold: float = 2.0,
    fee_per_leg: float = 1.0,
) -> list[ArbViolation]:
    """Returns list of ArbViolation for calendar spread mispricings.

    For each timestamp with multiple tenors:

    1. Fit the ATM IV term structure via ``analyze_term_structure``.
    2. For every pair of tenors compute the calendar spread residual as
       ``|residual_i - residual_j|``.
    3. Subtract carry cost (``r = 0``) and two-way fees.
    4. Flag when net edge exceeds ``threshold``.

    Parameters
    ----------
    chain_df:
        Normalized option chain. Must contain ``timestamp``,
        ``underlying_mid``, ``strike``, ``tte``, and ``iv``.
    threshold:
        Minimum net edge required to flag a violation.
    fee_per_leg:
        Transaction cost per leg. A calendar spread has two legs.

    Returns
    -------
    list[ArbViolation]
        One violation per flagged tenor pair, ordered by timestamp.
    """
    if chain_df.empty:
        return []

    ts_df = analyze_term_structure(chain_df)
    if ts_df.empty:
        return []

    violations: list[ArbViolation] = []

    # Grab the first underlying_mid seen per timestamp for carry-cost calc.
    underlying_by_ts = (
        chain_df.groupby("timestamp", sort=False)["underlying_mid"]
        .first()
        .to_dict()
    )

    risk_free_rate = 0.0
    total_fees = 2 * fee_per_leg

    for ts, grp in ts_df.groupby("timestamp", sort=False):
        grp = grp.sort_values("tte").reset_index(drop=True)
        n = len(grp)
        if n < 2:
            continue

        underlying = float(underlying_by_ts.get(ts, 0.0))

        for i in range(n):
            for j in range(i + 1, n):
                residual_i = float(grp.loc[i, "residual"])
                residual_j = float(grp.loc[j, "residual"])
                tte_i = float(grp.loc[i, "tte"])
                tte_j = float(grp.loc[j, "tte"])

                residual_diff = abs(residual_i - residual_j)
                carry_cost = abs(tte_i - tte_j) * risk_free_rate * underlying
                net_edge = residual_diff - carry_cost - total_fees

                if net_edge > threshold:
                    violations.append(
                        ArbViolation(
                            timestamp=int(ts),
                            violation_type="calendar_spread",
                            strikes=[],
                            sides=[],
                            description=(
                                f"Calendar spread mispricing between "
                                f"TTE={tte_i:.4f} and TTE={tte_j:.4f} "
                                f"(net_edge={net_edge:.4f})"
                            ),
                            metrics={
                                "residual_diff": residual_diff,
                                "carry_cost": carry_cost,
                                "fee_total": total_fees,
                                "net_edge": net_edge,
                                "tte_i": tte_i,
                                "tte_j": tte_j,
                            },
                        )
                    )

    return violations
