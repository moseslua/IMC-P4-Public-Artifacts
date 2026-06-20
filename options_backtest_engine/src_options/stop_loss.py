"""Stop-loss and forced-exit analyzer per options-todolist.md item #16.

Simulates hard, trailing, and Greek-based stop policies on a cumulative P&L path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# Columns returned by analyze_stop_policies
STOP_POLICY_COLUMNS = [
    "policy",
    "exit_timestamp",
    "exit_pnl",
    "regret",
    "post_exit_sharpe",
    "triggered",
]


def analyze_stop_policies(
    pnl_series: pd.Series,
    greeks_df: pd.DataFrame | None = None,
    hard_stop_loss: float = -1000.0,
    trailing_stop_pct: float = 0.05,
    delta_stop_threshold: float = 20.0,
) -> pd.DataFrame:
    """Simulate stop policies on a cumulative P&L path.

    Parameters
    ----------
    pnl_series :
        Cumulative portfolio P&L indexed by timestamp.
    greeks_df :
        Optional DataFrame with portfolio greeks (must contain at least
        ``timestamp``, ``delta``, and ``gamma`` columns).  If ``None`` the
        Greek-based stop is treated as *never triggered*.
    hard_stop_loss :
        Exit when cumulative P&L drops below this value.
    trailing_stop_pct :
        Exit when P&L falls by this fraction from the running maximum.
    delta_stop_threshold :
        Exit when portfolio ``|delta|`` or ``|gamma|`` exceeds this value.

    Returns
    -------
    pd.DataFrame
        One row per policy with columns:
        ``policy``, ``exit_timestamp``, ``exit_pnl``, ``regret``,
        ``post_exit_sharpe``, ``triggered``.
    """
    if pnl_series.empty:
        return pd.DataFrame({col: pd.Series(dtype=object) for col in STOP_POLICY_COLUMNS})

    idx = pnl_series.index
    vals = pnl_series.values
    n = len(vals)

    # ------------------------------------------------------------------
    # Hard stop
    # ------------------------------------------------------------------
    hard_idx = _first_below(vals, hard_stop_loss)
    hard_triggered = hard_idx is not None
    hard_exit_idx = hard_idx if hard_triggered else n - 1

    # ------------------------------------------------------------------
    # Trailing stop
    # ------------------------------------------------------------------
    trail_idx = _first_trailing_drawdown(vals, trailing_stop_pct)
    trail_triggered = trail_idx is not None
    trail_exit_idx = trail_idx if trail_triggered else n - 1

    # ------------------------------------------------------------------
    # Greek-based stop
    # ------------------------------------------------------------------
    greek_idx = None
    greek_triggered = False
    if greeks_df is not None and not greeks_df.empty:
        greek_idx = _first_greek_breach(greeks_df, delta_stop_threshold, idx)
        greek_triggered = greek_idx is not None
    greek_exit_idx = greek_idx if greek_triggered else n - 1

    # ------------------------------------------------------------------
    # Assemble results
    # ------------------------------------------------------------------
    rows = []
    for policy, exit_idx, triggered in [
        ("hard", hard_exit_idx, hard_triggered),
        ("trailing", trail_exit_idx, trail_triggered),
        ("greek", greek_exit_idx, greek_triggered),
    ]:
        exit_ts = idx[exit_idx]
        exit_pnl = float(vals[exit_idx])

        # Regret: max future P&L minus exit P&L (0 if at the end)
        if exit_idx < n - 1:
            max_future = float(vals[exit_idx + 1 :].max())
            regret = max_future - exit_pnl
        else:
            regret = 0.0

        # Post-exit Sharpe on the *remaining* P&L differences
        post_returns = pnl_series.iloc[exit_idx + 1 :].diff().dropna()
        if len(post_returns) >= 2:
            std = post_returns.std()
            sharpe = float(post_returns.mean() / std) if std and std != 0 else np.nan
        else:
            sharpe = np.nan

        rows.append({
            "policy": policy,
            "exit_timestamp": exit_ts,
            "exit_pnl": exit_pnl,
            "regret": regret,
            "post_exit_sharpe": sharpe,
            "triggered": bool(triggered),
        })

    return pd.DataFrame(rows, columns=STOP_POLICY_COLUMNS)


def _first_below(vals: np.ndarray, threshold: float) -> int | None:
    """Return the first index where ``vals[i] < threshold``, or *None*."""
    mask = vals < threshold
    if mask.any():
        return int(mask.argmax())
    return None


def _first_trailing_drawdown(vals: np.ndarray, pct: float) -> int | None:
    """Return the first index where P&L drops ``pct`` from the running max."""
    running_max = np.maximum.accumulate(vals)
    # Avoid division by zero / negative running max issues by using absolute
    # drawdown in dollar terms:  threshold = running_max * (1 - pct)
    threshold = running_max * (1.0 - pct)
    mask = vals < threshold
    if mask.any():
        return int(mask.argmax())
    return None


def _first_greek_breach(
    greeks_df: pd.DataFrame,
    threshold: float,
    pnl_index: pd.Index,
) -> int | None:
    """Return the first P&L index where aggregated |delta| or |gamma| exceeds threshold."""
    # Portfolio-level greeks per timestamp
    agg = greeks_df.groupby("timestamp")[["delta", "gamma"]].sum()
    breached = (agg["delta"].abs() > threshold) | (agg["gamma"].abs() > threshold)
    if not breached.any():
        return None

    # Map back to position in pnl_index
    first_ts = breached[breached].index[0]
    # If the timestamp exists in the P&L series, use that index;
    # otherwise use the first P&L index >= the breach timestamp.
    try:
        return int(pnl_index.get_loc(first_ts))
    except KeyError:
        # Find first pnl_index value >= first_ts
        pos = pnl_index.searchsorted(first_ts, side="left")
        if pos < len(pnl_index):
            return int(pos)
        return None
