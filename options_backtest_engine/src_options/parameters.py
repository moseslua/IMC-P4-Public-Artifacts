"""Parameter derivation pipeline — options-todolist.md item #25."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.options.mean_reversion import compute_residual_stats
from src.options.smile import fit_smiles

_DEFAULTS = {
    "open_threshold": 0.05,
    "close_threshold": 0.01,
    "warmup_ticks": 50,
    "min_fit_quality": 0.70,
    "max_position_per_strike": 16,
    "delta_hedge_threshold": 3.0,
}


def derive_parameters(
    chain_df: pd.DataFrame,
    stats_df: pd.DataFrame | None = None,
    fit_quality_df: pd.DataFrame | None = None,
    position_limit: int = 80,
) -> dict:
    """Automatically derive strategy parameters from the data.

    Parameters
    ----------
    chain_df:
        Normalized option chain.  Must contain ``smile_residual`` for
        threshold derivation.
    stats_df:
        Optional pre-computed per-strike residual stats with a
        ``half_life`` column.  If ``None`` it is computed internally via
        ``src.options.mean_reversion.compute_residual_stats``.
    fit_quality_df:
        Optional pre-computed smile fit quality with an ``r2`` column.
        If ``None`` it is computed internally via
        ``src.options.smile.fit_smiles``.
    position_limit:
        Global position limit used to cap per-strike exposure.

    Returns
    -------
    dict
        Derived parameters:
        ``open_threshold``, ``close_threshold``, ``warmup_ticks``,
        ``min_fit_quality``, ``max_position_per_strike``,
        ``delta_hedge_threshold``.
    """
    # --- sensible defaults when nothing can be derived ---------------------
    if chain_df.empty:
        out = _DEFAULTS.copy()
        out["max_position_per_strike"] = position_limit // 5
        return out

    if "smile_residual" not in chain_df.columns:
        out = _DEFAULTS.copy()
        out["max_position_per_strike"] = position_limit // 5
        return out

    residuals = chain_df["smile_residual"].dropna()
    if residuals.empty:
        out = _DEFAULTS.copy()
        out["max_position_per_strike"] = position_limit // 5
        return out

    # --- thresholds from residual distribution -----------------------------
    abs_residuals = residuals.abs()
    mean_abs = float(abs_residuals.mean())
    std_abs = float(abs_residuals.std(ddof=1)) if len(abs_residuals) > 1 else 0.0

    open_threshold = mean_abs + 0.5 * std_abs
    close_threshold = mean_abs * 0.3

    # --- warmup from half-life ---------------------------------------------
    if stats_df is None:
        stats_df = compute_residual_stats(chain_df)

    if stats_df.empty or "half_life" not in stats_df.columns:
        warmup_ticks = _DEFAULTS["warmup_ticks"]
    else:
        hl = stats_df["half_life"].replace([np.inf, -np.inf], np.nan).dropna()
        if hl.empty:
            warmup_ticks = _DEFAULTS["warmup_ticks"]
        else:
            median_hl = float(np.median(hl))
            warmup_ticks = max(50, int(round(2 * median_hl)))

    # --- fit quality from R² -----------------------------------------------
    if fit_quality_df is None:
        _, fit_quality_df = fit_smiles(chain_df)

    if fit_quality_df.empty or "r2" not in fit_quality_df.columns:
        min_fit_quality = _DEFAULTS["min_fit_quality"]
    else:
        r2_vals = fit_quality_df["r2"].dropna()
        if r2_vals.empty:
            min_fit_quality = _DEFAULTS["min_fit_quality"]
        else:
            median_r2 = float(r2_vals.median())
            min_fit_quality = max(0.70, median_r2 - 0.1)

    # --- position sizing ---------------------------------------------------
    max_position_per_strike = position_limit // 5

    # --- delta hedge threshold ---------------------------------------------
    portfolio_delta = 0.0
    if "delta" in chain_df.columns:
        portfolio_delta = float(chain_df["delta"].sum())
    delta_hedge_threshold = max(3.0, abs(portfolio_delta) * 0.2)

    return {
        "open_threshold": open_threshold,
        "close_threshold": close_threshold,
        "warmup_ticks": warmup_ticks,
        "min_fit_quality": min_fit_quality,
        "max_position_per_strike": max_position_per_strike,
        "delta_hedge_threshold": delta_hedge_threshold,
    }
