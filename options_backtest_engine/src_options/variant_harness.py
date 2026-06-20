"""Strategy variant backtest harness — options-todolist.md item #26."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.options.opportunities import rank_opportunities
from src.options.parameters import derive_parameters


def run_variant_harness(
    chain_df: pd.DataFrame,
    variants: list[dict],
    baseline_params: dict | None = None,
) -> pd.DataFrame:
    """
    A/B framework to compare trading strategy variants with identical data.

    Parameters
    ----------
    chain_df:
        Normalized option chain.  Must contain columns required by
        ``rank_opportunities`` (timestamp, strike, side, spread, depth_bid,
        depth_ask, smile_residual, iv).
    variants:
        List of variant dicts.  Each dict must contain a ``"name"`` key and
        strategy parameters recognised by ``_simulate_variant`` (position_limit,
        min_confidence, top_n, max_position_per_strike, …).
    baseline_params:
        Optional baseline parameter dict.  If ``None``, parameters are derived
        automatically from ``chain_df`` via ``derive_parameters``.

    Returns
    -------
    pd.DataFrame
        Comparison table with columns:
        ``variant_name``, ``total_pnl``, ``sharpe``, ``max_drawdown``,
        ``win_rate``, ``n_trades``, ``p_value_vs_baseline``.
    """
    if chain_df.empty or not variants:
        return _empty_results_df()

    if baseline_params is None:
        baseline_params = derive_parameters(chain_df)

    baseline_pnl, _baseline_trades = _simulate_variant(chain_df, baseline_params)
    baseline_returns = _compute_returns(baseline_pnl)

    rows: list[dict[str, Any]] = []
    for variant in variants:
        name = variant.get("name", "unnamed")
        pnl_path, trades = _simulate_variant(chain_df, variant)
        total_pnl, sharpe, max_dd, win_rate = _compute_metrics(pnl_path)
        returns = _compute_returns(pnl_path)
        p_value = _ttest_pvalue(returns, baseline_returns)
        rows.append(
            {
                "variant_name": name,
                "total_pnl": total_pnl,
                "sharpe": sharpe,
                "max_drawdown": max_dd,
                "win_rate": win_rate,
                "n_trades": trades,
                "p_value_vs_baseline": p_value,
            }
        )

    return pd.DataFrame(rows)


def _simulate_variant(
    chain_df: pd.DataFrame, params: dict
) -> tuple[list[float], int]:
    """Run a simplified backtest for a single parameter set.

    Returns the P&L path (cash + mark-to-market at each timestamp) and the
    number of trades executed.
    """
    positions: dict[tuple[Any, Any], int] = {}
    cash = 0.0
    pnl_path: list[float] = []
    trades = 0

    rank_kwargs = {
        "position_limit": params.get("position_limit", 80),
        "min_confidence": params.get("min_confidence", 0.3),
        "top_n": params.get("top_n", 10),
    }
    max_pos = params.get("max_position_per_strike", 16)

    for _ts, grp in chain_df.groupby("timestamp"):
        opps = rank_opportunities(grp, **rank_kwargs)

        # Build a lookup from (strike, side) -> smile_residual sign for this tick.
        residual_lookup: dict[tuple[Any, Any], float] = {}
        for _, r in grp.iterrows():
            if pd.notna(r.get("smile_residual")):
                residual_lookup[(r["strike"], r["side"])] = float(r["smile_residual"])

        for _, opp in opps.iterrows():
            key = (opp["strikes"][0], opp["sides"][0])
            if abs(positions.get(key, 0)) < max_pos:
                residual = residual_lookup.get(key, 0.0)
                if residual > 0:
                    sign = 1
                elif residual < 0:
                    sign = -1
                else:
                    continue
                positions[key] = positions.get(key, 0) + sign
                cash -= float(opp["spread_cost"])
                trades += 1

        # Mark-to-market using current mid prices.
        mtom = 0.0
        for _, r in grp.iterrows():
            pos = positions.get((r["strike"], r["side"]), 0)
            if pos != 0 and pd.notna(r.get("mid")):
                mtom += pos * float(r["mid"])
        pnl_path.append(cash + mtom)

    return pnl_path, trades


def _compute_metrics(pnl_path: list[float]) -> tuple[float, float, float, float]:
    """Compute backtest metrics from a P&L path."""
    if not pnl_path or len(pnl_path) < 2:
        return 0.0, 0.0, 0.0, 0.0

    total_pnl = pnl_path[-1] - pnl_path[0]
    returns = np.diff(pnl_path)

    if len(returns) <= 1:
        sharpe = 0.0
    else:
        std = returns.std(ddof=1)
        if std == 0 or np.isnan(std):
            sharpe = 0.0
        else:
            sharpe = float(returns.mean() / std)

    # Max drawdown
    peak = pnl_path[0]
    max_dd = 0.0
    for val in pnl_path:
        if val > peak:
            peak = val
        dd = peak - val
        if dd > max_dd:
            max_dd = dd

    win_rate = (
        float((returns > 0).sum() / len(returns)) if len(returns) > 0 else 0.0
    )

    return total_pnl, sharpe, max_dd, win_rate


def _compute_returns(pnl_path: list[float]) -> np.ndarray:
    """Compute period-to-period returns from a P&L path."""
    if len(pnl_path) < 2:
        return np.array([])
    return np.diff(pnl_path)


def _ttest_pvalue(
    variant_returns: np.ndarray, baseline_returns: np.ndarray
) -> float:
    """Welch's t-test p-value between two return series."""
    if len(variant_returns) < 2 or len(baseline_returns) < 2:
        return math.nan

    # Avoid scipy/numpy warnings for zero-variance or identical series.
    if (
        np.std(variant_returns, ddof=1) == 0
        and np.std(baseline_returns, ddof=1) == 0
    ):
        return 1.0 if np.isclose(variant_returns.mean(), baseline_returns.mean()) else 0.0

    try:
        from scipy import stats

        _, pvalue = stats.ttest_ind(
            variant_returns, baseline_returns, equal_var=False
        )
        return float(pvalue) if not np.isnan(pvalue) else math.nan
    except Exception:
        return math.nan


def _empty_results_df() -> pd.DataFrame:
    """Return an empty comparison DataFrame with the correct schema."""
    return pd.DataFrame(
        columns=[
            "variant_name",
            "total_pnl",
            "sharpe",
            "max_drawdown",
            "win_rate",
            "n_trades",
            "p_value_vs_baseline",
        ]
    )
