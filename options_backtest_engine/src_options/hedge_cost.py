"""Hedge-cost attribution tool per options-todolist.md item #17.

Compare unhedged, threshold-hedged, periodic-hedged, and fully delta-neutral
policies; report spread paid, slippage, variance reduced, and net P&L.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compare_hedge_policies(
    chain_df: pd.DataFrame,
    positions_df: pd.DataFrame,
    greeks_df: pd.DataFrame,
    delta_threshold: float = 5.0,
    hedge_period: int = 10,
    underlying_spread: float = 2.0,
) -> pd.DataFrame:
    """Compare four hedging policies and return attribution metrics.

    Parameters
    ----------
    chain_df:
        Option chain with at least ``timestamp`` and ``underlying_mid``.
    positions_df:
        Positions over time (unused — *greeks_df* already contains
        position-scaled deltas).
    greeks_df:
        Portfolio greeks with at least ``timestamp`` and ``delta``.
        May be per-strike (aggregated internally) or already aggregated.
    delta_threshold:
        Absolute delta threshold that triggers a hedge under the
        *threshold* policy.
    hedge_period:
        Hedge every N ticks under the *periodic* policy.
    underlying_spread:
        Half the bid–ask spread of the underlying (cost per unit traded).

    Returns
    -------
    DataFrame with columns
    ``policy, total_hedge_trades, total_spread_paid, slippage,
    variance_reduced, net_pnl``.
    """
    cols = [
        "policy",
        "total_hedge_trades",
        "total_spread_paid",
        "slippage",
        "variance_reduced",
        "net_pnl",
    ]

    if chain_df.empty or greeks_df.empty:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in cols})

    # Underlying price per timestamp (chain may contain multiple strikes)
    prices = chain_df.groupby("timestamp")["underlying_mid"].first().sort_index()

    # Portfolio delta per timestamp — aggregate if greeks are per-strike
    deltas = (
        greeks_df.groupby("timestamp")["delta"]
        .sum()
        .reindex(prices.index, fill_value=0.0)
    )

    # Number of transitions (periods)
    n = len(prices)
    if n < 2:
        # Single timestamp → no price transitions, zero metrics for every policy
        return pd.DataFrame(
            {
                "policy": ["unhedged", "threshold", "periodic", "full"],
                "total_hedge_trades": [0, 0, 0, 0],
                "total_spread_paid": [0.0, 0.0, 0.0, 0.0],
                "slippage": [0.0, 0.0, 0.0, 0.0],
                "variance_reduced": [0.0, 0.0, 0.0, 0.0],
                "net_pnl": [0.0, 0.0, 0.0, 0.0],
            }
        )[cols]

    # Price changes S[t+1] - S[t] for each period
    price_changes = prices.values[1:] - prices.values[:-1]

    # Deltas that apply to each period (last timestamp has no next price)
    delta_series = deltas.values[:-1]
    n_periods = len(delta_series)

    # Unhedged P&L per period
    unhedged_pnl = delta_series * price_changes

    def _policy_metrics(hedge_mask: np.ndarray) -> dict:
        """Compute metrics given a boolean mask of hedge-at-period decisions."""
        effective_delta = np.where(hedge_mask, 0.0, delta_series)
        hedged_pnl = effective_delta * price_changes

        hedge_qtys = np.abs(delta_series[hedge_mask])
        total_trades = int((hedge_qtys > 0).sum())
        total_spread = float(hedge_qtys.sum() * underlying_spread / 2)

        if len(unhedged_pnl) >= 2:
            var_unhedged = float(np.var(unhedged_pnl, ddof=0))
            var_hedged = float(np.var(hedged_pnl, ddof=0))
        else:
            var_unhedged = 0.0
            var_hedged = 0.0

        return {
            "total_hedge_trades": total_trades,
            "total_spread_paid": total_spread,
            "slippage": 0.0,
            "variance_reduced": var_unhedged - var_hedged,
            "net_pnl": float(hedged_pnl.sum() - total_spread),
        }

    # 1. Unhedged — never hedge
    unhedged_mask = np.zeros(n_periods, dtype=bool)
    unhedged = _policy_metrics(unhedged_mask)
    unhedged["policy"] = "unhedged"

    # 2. Threshold — hedge when |delta| exceeds threshold
    threshold_mask = np.abs(delta_series) > delta_threshold
    threshold = _policy_metrics(threshold_mask)
    threshold["policy"] = "threshold"

    # 3. Periodic — hedge every hedge_period ticks
    periodic_mask = np.zeros(n_periods, dtype=bool)
    periodic_mask[np.arange(n_periods) % hedge_period == 0] = True
    periodic = _policy_metrics(periodic_mask)
    periodic["policy"] = "periodic"

    # 4. Fully delta-neutral — hedge every tick
    full_mask = np.ones(n_periods, dtype=bool)
    full = _policy_metrics(full_mask)
    full["policy"] = "full"

    result = pd.DataFrame([unhedged, threshold, periodic, full])[cols]
    return result
