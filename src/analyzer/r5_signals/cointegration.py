"""SNACKPACK cointegration engine (Phase 2B).

SNACKPACK has strong return correlations (CHOCOLATE/VANILLA ≈ -0.92,
PISTACHIO/STRAWBERRY ≈ 0.91). This module:
  - Runs Engle-Granger cointegration tests (subsampled) on all 10 pairs
  - Runs Johansen system test on the 5-product system
  - Computes rolling OLS hedge ratios
  - Estimates spread z-score and half-life
  - Backtests pairs-trading on validated cointegrated spreads
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .families import FAMILIES
from .structural import SUBSAMPLE_SIZES, SubsampledTestResult

SNACKPACK_PRODUCTS = FAMILIES["SNACKPACK"].products
DEFAULT_HEDGE_WINDOW = 200


@dataclass
class CointPairResult:
    """Result for a single cointegration test on a pair."""
    y_product: str
    x_product: str
    engle_granger: SubsampledTestResult | None = None
    hedge_ratio: float = 0.0
    spread: np.ndarray = field(default_factory=lambda: np.array([]))
    spread_zscore: np.ndarray = field(default_factory=lambda: np.array([]))
    half_life: float = float("inf")
    is_cointegrated: bool = False


@dataclass
class SnackpackResult:
    """Complete SNACKPACK cointegration analysis result."""
    pair_results: dict[str, CointPairResult] = field(default_factory=dict)
    johansen_rank: int = 0
    johansen_eigenvalues: list[float] = field(default_factory=list)
    cointegrated_pairs: list[str] = field(default_factory=list)
    backtest: dict[str, Any] = field(default_factory=dict)


# ── Engle-Granger cointegration ────────────────────────────────────────────

def engle_granger_test(
    y: np.ndarray,
    x: np.ndarray,
    subsample_sizes: tuple[int, ...] = SUBSAMPLE_SIZES,
) -> SubsampledTestResult:
    """Run Engle-Granger cointegration test at multiple subsample sizes.

    Step 1: OLS regression y = α + β·x + ε
    Step 2: ADF test on residuals ε
    """
    from statsmodels.tsa.stattools import adfuller

    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)

    # Align: drop NaN in either
    mask = ~(np.isnan(y) | np.isnan(x))
    y_clean = y[mask]
    x_clean = x[mask]
    n_total = len(y_clean)

    result = SubsampledTestResult(test_name="Engle-Granger", product="")

    for n in subsample_sizes:
        if n > n_total:
            continue

        rng = np.random.default_rng(42)
        start = int(rng.integers(0, n_total - n + 1))
        y_sub = y_clean[start:start + n]
        x_sub = x_clean[start:start + n]

        # OLS: y = α + β·x  (filter NaN/inf from subsample)
        valid = np.isfinite(y_sub) & np.isfinite(x_sub)
        if valid.sum() < max(50, n // 2):
            result.results[n] = {"p_value": 1.0, "error": "insufficient valid obs"}
            continue
        y_v = y_sub[valid]
        x_v = x_sub[valid]
        X = np.column_stack([np.ones(len(y_v)), x_v])
        beta, *_ = np.linalg.lstsq(X, y_v, rcond=None)
        resid = y_v - X @ beta

        try:
            stat, pval, _, _, crit, _ = adfuller(resid, autolag="AIC")
            result.results[n] = {
                "p_value": float(pval),
                "statistic": float(stat),
                "hedge_ratio": float(beta[1]),
                "intercept": float(beta[0]),
                "critical_values": {k: float(v) for k, v in crit.items()},
            }
        except Exception as e:
            result.results[n] = {"p_value": 1.0, "error": str(e)}

    return result


# ── Johansen test ──────────────────────────────────────────────────────────

def johansen_test(
    data_matrix: np.ndarray,
    det_order: int = 0,
) -> dict[str, Any]:
    """Run Johansen cointegration test on a multi-product system.

    Returns cointegration rank, eigenvalues, and trace statistics.
    """
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    data = np.asarray(data_matrix, dtype=float)
    mask = ~np.isnan(data).any(axis=1)
    data = data[mask]

    if len(data) < 100:
        return {"error": "insufficient data", "rank": 0, "eigenvalues": []}

    try:
        result = coint_johansen(data, det_order, 3)
        eigenvalues = result.eig
        trace_stats = result.lr1
        crit_trace = result.cvt

        # Determine rank: count trace_stats > 95% critical value
        rank = int(np.sum(trace_stats > crit_trace[:, 1]))

        return {
            "rank": rank,
            "eigenvalues": [float(e) for e in eigenvalues],
            "trace_stats": [float(t) for t in trace_stats],
            "critical_values_90": [float(c[0]) for c in crit_trace],
            "critical_values_95": [float(c[1]) for c in crit_trace],
            "critical_values_99": [float(c[2]) for c in crit_trace],
        }
    except Exception as e:
        return {"error": str(e), "rank": 0, "eigenvalues": []}


# ── Rolling OLS hedge ratios ──────────────────────────────────────────────

def rolling_ols_hedge(
    y: np.ndarray,
    x: np.ndarray,
    window: int = DEFAULT_HEDGE_WINDOW,
) -> np.ndarray:
    """Compute rolling OLS hedge ratio β for y = α + β·x.

    Returns array of hedge ratios (NaN before window fills).
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    n = len(y)
    out = np.full(n, np.nan)

    if n < window:
        return out

    for t in range(window - 1, n):
        y_w = y[t - window + 1:t + 1]
        x_w = x[t - window + 1:t + 1]
        mask = ~(np.isnan(y_w) | np.isnan(x_w))
        if mask.sum() < window * 0.8:
            continue
        X = np.column_stack([np.ones(mask.sum()), x_w[mask]])
        beta, *_ = np.linalg.lstsq(X, y_w[mask], rcond=None)
        out[t] = beta[1]

    return out


def compute_spread(
    y: np.ndarray,
    x: np.ndarray,
    hedge_ratio: np.ndarray,
) -> np.ndarray:
    """Compute cointegration spread: y - β·x."""
    return y - hedge_ratio * x


def compute_spread_zscore(
    spread: np.ndarray,
    window: int = DEFAULT_HEDGE_WINDOW,
) -> np.ndarray:
    """Rolling z-score of spread."""
    s = np.asarray(spread, dtype=float)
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


def compute_half_life(spread: np.ndarray) -> float:
    """Estimate AR(1) half-life of spread."""
    s = np.asarray(spread, dtype=float)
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


# ── Pairs backtest ─────────────────────────────────────────────────────────

def backtest_pairs(
    spread: np.ndarray,
    zscore: np.ndarray,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    position_limit: int = 80,
) -> dict[str, Any]:
    """Backtest pairs-trading on a cointegrated spread.

    Strategy:
      - Short spread when z > entry_z
      - Long spread when z < -entry_z
      - Exit when |z| < exit_z

    Returns dict with PnL curve, Sharpe, max drawdown.
    """
    n = len(spread)
    pnl = np.zeros(n)
    current_pos = 0.0

    for t in range(1, n):
        z = zscore[t]
        if np.isnan(z):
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
            target = current_pos

        # PnL
        delta_spread = spread[t] - spread[t - 1]
        pnl[t] = pnl[t - 1] + current_pos * delta_spread * 0.001
        current_pos = target

    sharpe = 0.0
    if len(pnl) > 1 and np.std(pnl) > 0:
        sharpe = float(np.mean(pnl) / np.std(pnl) * np.sqrt(252))

    cummax = np.maximum.accumulate(pnl)
    drawdown = cummax - pnl
    max_dd = float(drawdown.max())

    return {
        "pnl_curve": pnl,
        "final_pnl": float(pnl[-1]),
        "sharpe": sharpe,
        "max_drawdown": max_dd,
    }


# ── Full SNACKPACK pipeline ───────────────────────────────────────────────

def run_snackpack_engine(
    wide: pd.DataFrame,
    log_returns: pd.DataFrame,
) -> SnackpackResult:
    """Run full SNACKPACK cointegration analysis pipeline."""
    result = SnackpackResult()

    prods = SNACKPACK_PRODUCTS
    mid_cols = [f"{p}_mid" for p in prods]
    available = [c for c in mid_cols if c in wide.columns]

    if len(available) < 2:
        return result

    # All pairs
    for i, prod_y in enumerate(prods):
        for j, prod_x in enumerate(prods):
            if j <= i:
                continue
            y_col = f"{prod_y}_mid"
            x_col = f"{prod_x}_mid"
            if y_col not in wide.columns or x_col not in wide.columns:
                continue

            y = wide[y_col].values
            x = wide[x_col].values

            # Engle-Granger
            eg_result = engle_granger_test(y, x)
            eg_result.product = f"{prod_y}/{prod_x}"

            # Full-sample OLS for hedge ratio
            mask = np.isfinite(y) & np.isfinite(x) & (y != 0) & (x != 0)
            X = np.column_stack([np.ones(mask.sum()), x[mask]])
            if mask.sum() < 50:
                continue
            beta, *_ = np.linalg.lstsq(X, y[mask], rcond=None)
            hedge = beta[1]

            # Spread and z-score
            spread = compute_spread(y, x, np.full(len(y), hedge))
            zscore = compute_spread_zscore(spread)

            pair_result = CointPairResult(
                y_product=prod_y,
                x_product=prod_x,
                engle_granger=eg_result,
                hedge_ratio=float(hedge),
                spread=spread,
                spread_zscore=zscore,
                half_life=compute_half_life(spread),
                is_cointegrated=eg_result.passes_ac_bar,
            )
            pair_key = f"{prod_y}/{prod_x}"
            result.pair_results[pair_key] = pair_result

            if pair_result.is_cointegrated:
                result.cointegrated_pairs.append(pair_key)

    # Johansen system test
    if len(available) >= 2:
        johansen_data = wide[available].dropna().values
        johansen_res = johansen_test(johansen_data)
        result.johansen_rank = johansen_res.get("rank", 0)
        result.johansen_eigenvalues = johansen_res.get("eigenvalues", [])

    return result
