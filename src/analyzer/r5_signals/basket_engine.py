"""PEBBLES basket engine (Phase 2A).

PEBBLES has a near-exact basket identity: sum(mid_prices) ≈ 50000.
This module:
  - Computes per-tick basket residual
  - Z-scores the residual for mean-reversion signals
  - Estimates half-life and Hurst exponent
  - Validates day-stability
  - Runs simple backtest of residual-reversion strategy
  - Falls back to spectral analysis if σ > 5 (demotion to T2)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .families import FAMILIES
from .structural import subsampled_adf, _hurst_rs, SubsampledTestResult

# PEBBLES basket: 5 equally-weighted legs, sum ≈ 50000
BASKET_TARGET = 50000.0
DEFAULT_ZSCORE_WINDOW = 200
DEFAULT_POSITION_LIMIT = 80  # per leg


@dataclass
class BasketResult:
    """Complete PEBBLES basket analysis result."""
    residual: np.ndarray = field(default_factory=lambda: np.array([]))
    zscore: np.ndarray = field(default_factory=lambda: np.array([]))
    residual_std: float = 0.0
    residual_mean: float = 0.0
    half_life: float = float("inf")
    hurst: float = float("nan")
    adf_result: SubsampledTestResult | None = None
    day_stats: dict[int, dict[str, float]] = field(default_factory=dict)
    basket_intact: bool = False
    backtest: dict[str, Any] = field(default_factory=dict)
    fair_values: dict[str, np.ndarray] = field(default_factory=dict)


def compute_basket_residual(wide: pd.DataFrame) -> pd.Series:
    """Compute per-tick PEBBLES basket residual: sum(mid_i) - 50000."""
    pebbles = FAMILIES["PEBBLES"].products
    mid_cols = [f"{p}_mid" for p in pebbles]
    available = [c for c in mid_cols if c in wide.columns]
    if len(available) < len(pebbles):
        raise ValueError(
            f"Missing PEBBLES mid-price columns: "
            f"{set(mid_cols) - set(available)}"
        )
    return wide[available].sum(axis=1) - BASKET_TARGET


def compute_zscore(
    residual: np.ndarray,
    window: int = DEFAULT_ZSCORE_WINDOW,
) -> np.ndarray:
    """Rolling z-score of basket residual."""
    s = np.asarray(residual, dtype=float)
    n = len(s)
    out = np.full(n, np.nan)

    if n < window:
        return out

    cs = np.concatenate(([0.0], np.cumsum(s)))
    cs2 = np.concatenate(([0.0], np.cumsum(s * s)))
    w_sum = cs[window:] - cs[:-window]
    w_sum2 = cs2[window:] - cs2[:-window]
    mean = w_sum / window
    var = w_sum2 / window - mean * mean
    std = np.sqrt(np.maximum(var, 0.0))
    z = np.where(std > 0, (s[window - 1:] - mean) / std, np.nan)
    out[window - 1:] = z
    return out


def compute_half_life(residual: np.ndarray) -> float:
    """Estimate AR(1) half-life of basket residual.

    Fits: x_{t+1} - μ = φ(x_t - μ) + ε
    Half-life = -log(2) / log(|φ|)
    Returns +inf if not mean-reverting.
    """
    s = np.asarray(residual, dtype=float)
    s = s[~np.isnan(s)]
    if len(s) < 20:
        return float("inf")
    mu = s.mean()
    x = s[:-1] - mu
    y = s[1:] - mu
    denom = (x * x).sum()
    if denom <= 0:
        return float("inf")
    phi = float((x * y).sum() / denom)
    if phi <= 0 or phi >= 1:
        return float("inf")
    return float(-np.log(2) / np.log(phi))


def compute_implied_fair_values(
    wide: pd.DataFrame,
    residual: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute implied fair value per PEBBLES leg.

    FV_i = mid_i - residual * w_i  (equal weight: w_i = 1/5)
    If residual > 0 (basket overvalued), each leg's FV is below its mid,
    suggesting legs are overpriced.
    """
    pebbles = FAMILIES["PEBBLES"].products
    fvs = {}
    for i, prod in enumerate(pebbles):
        mid_col = f"{prod}_mid"
        if mid_col in wide.columns:
            fvs[prod] = wide[mid_col].values - residual * 0.2
    return fvs


def validate_day_stability(
    wide: pd.DataFrame,
    residual: pd.Series,
) -> dict[int, dict[str, float]]:
    """Compute per-day residual statistics."""
    day_stats = {}
    days = wide.index.get_level_values("day").unique()

    for day in days:
        day_resid = residual.xs(day, level="day")
        day_stats[int(day)] = {
            "mean": float(day_resid.mean()),
            "std": float(day_resid.std()),
            "min": float(day_resid.min()),
            "max": float(day_resid.max()),
        }

    return day_stats


def backtest_residual_reversion(
    residual: np.ndarray,
    zscore: np.ndarray,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    position_limit: int = DEFAULT_POSITION_LIMIT,
) -> dict[str, Any]:
    """Simple backtest of PEBBLES basket residual reversion.

    Strategy:
      - Enter short when z > entry_z (basket overvalued)
      - Enter long when z < -entry_z (basket undervalued)
      - Exit when |z| < exit_z
      - Position sizing: min(|z|, position_limit) scaled

    Returns dict with PnL curve, final PnL, Sharpe, max drawdown.
    """
    n = len(residual)
    position = np.zeros(n)
    pnl = np.zeros(n)

    current_pos = 0.0
    for t in range(1, n):
        z = zscore[t]
        if np.isnan(z):
            position[t] = current_pos
            pnl[t] = pnl[t - 1]
            continue

        # Signal
        if z > entry_z:
            target = -min(abs(z), position_limit)
        elif z < -entry_z:
            target = min(abs(z), position_limit)
        elif abs(z) < exit_z:
            target = 0.0
        else:
            target = current_pos  # hold

        # PnL from position change (simplified: residual change * position)
        delta_residual = residual[t] - residual[t - 1]
        pnl[t] = pnl[t - 1] + current_pos * delta_residual * 0.001  # scaled
        current_pos = target
        position[t] = current_pos

    # Metrics
    daily_pnl = pnl
    sharpe = 0.0
    if len(daily_pnl) > 1 and np.std(daily_pnl) > 0:
        sharpe = float(np.mean(daily_pnl) / np.std(daily_pnl) * np.sqrt(252))

    # Max drawdown
    cummax = np.maximum.accumulate(pnl)
    drawdown = cummax - pnl
    max_dd = float(drawdown.max())

    return {
        "pnl_curve": pnl,
        "final_pnl": float(pnl[-1]),
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "entry_z": entry_z,
        "exit_z": exit_z,
    }


def run_pebbles_engine(
    wide: pd.DataFrame,
    zscore_window: int = DEFAULT_ZSCORE_WINDOW,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
) -> BasketResult:
    """Run full PEBBLES basket analysis pipeline."""
    result = BasketResult()

    # Residual
    residual = compute_basket_residual(wide)
    result.residual = residual.values
    result.residual_mean = float(residual.mean())
    result.residual_std = float(residual.std())

    # Z-score
    result.zscore = compute_zscore(residual.values, zscore_window)

    # Half-life
    result.half_life = compute_half_life(residual.values)

    # Hurst
    result.hurst = _hurst_rs(residual.values)

    # ADF
    result.adf_result = subsampled_adf(residual.values)
    result.adf_result.product = "PEBBLES_BASKET_RESIDUAL"

    # Day stability
    result.day_stats = validate_day_stability(wide, residual)

    # Fair values
    result.fair_values = compute_implied_fair_values(wide, result.residual)

    # Basket intact check
    result.basket_intact = (
        result.residual_std < 5.0
        and result.adf_result.passes_ac_bar
    )

    # Backtest
    result.backtest = backtest_residual_reversion(
        result.residual, result.zscore, entry_z, exit_z,
    )

    return result
