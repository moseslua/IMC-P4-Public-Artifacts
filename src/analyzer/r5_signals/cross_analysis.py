"""Cross-spectral & correlation analysis for Tier 2 families (Phase 3B).

Implements the full correlation suite:
1. Pearson + Spearman on returns
2. Distance correlation (captures nonlinear)
3. Rolling CCF (lags -50 to +50)
4. Granger causality (lag 1-10)
5. Cointegration (Engle-Granger with subsample calibration)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .families import FAMILIES, families_in_tier
from .cointegration import engle_granger_test
from .structural import SubsampledTestResult


# ── Distance correlation ───────────────────────────────────────────────────

def distance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Compute distance correlation (captures nonlinear dependence).

    Based on Székely et al. (2007). Returns value in [0, 1].
    0 = independence, 1 = perfect dependence.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    n = len(x)

    if n < 10:
        return 0.0

    # Double-centered distance matrices
    a = np.abs(x[:, None] - x[None, :])
    b = np.abs(y[:, None] - y[None, :])

    a_mean = a.mean()
    a_row_mean = a.mean(axis=1, keepdims=True)
    a_col_mean = a.mean(axis=0, keepdims=True)
    A = a - a_row_mean - a_col_mean + a_mean

    b_mean = b.mean()
    b_row_mean = b.mean(axis=1, keepdims=True)
    b_col_mean = b.mean(axis=0, keepdims=True)
    B = b - b_row_mean - b_col_mean + b_mean

    # dCov²
    dcov2 = np.sqrt(np.sum(A * B)) / (n * n)
    dvar_x = np.sqrt(np.sum(A * A)) / (n * n)
    dvar_y = np.sqrt(np.sum(B * B)) / (n * n)

    if dvar_x > 0 and dvar_y > 0:
        dcor = np.sqrt(dcov2 / np.sqrt(dvar_x * dvar_y))
    else:
        dcor = 0.0

    return float(min(dcor, 1.0))


# ── Rolling CCF ────────────────────────────────────────────────────────────

def rolling_ccf(
    y: np.ndarray,
    x: np.ndarray,
    max_lag: int = 50,
    window: int = 1000,
) -> dict[str, Any]:
    """Compute rolling cross-correlation function.

    Returns:
      lags: list of lag values
      ccf_at_each_lag: dict lag → array of rolling CCF values
      mean_ccf: dict lag → mean CCF across windows
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)

    mask = np.isfinite(y) & np.isfinite(x)
    y = y[mask]
    x = x[mask]

    n = len(y)
    if n < window:
        return {"lags": [], "mean_ccf": {}}

    lags = list(range(-max_lag, max_lag + 1))
    rolling_ccfs = {lag: [] for lag in lags}

    for start in range(0, n - window + 1, window // 2):
        y_w = y[start:start + window]
        x_w = x[start:start + window]

        # Normalize
        y_w = (y_w - y_w.mean()) / (y_w.std() + 1e-10)
        x_w = (x_w - x_w.mean()) / (x_w.std() + 1e-10)

        for lag in lags:
            if lag >= 0:
                c = np.correlate(y_w[lag:], x_w[:window - lag])[0] / window
            else:
                c = np.correlate(y_w[:window + lag], x_w[-lag:])[0] / window
            rolling_ccfs[lag].append(float(c))

    mean_ccf = {lag: float(np.mean(vals)) for lag, vals in rolling_ccfs.items()}

    return {
        "lags": lags,
        "mean_ccf": mean_ccf,
        "peak_lag": int(max(mean_ccf, key=lambda k: abs(mean_ccf[k]))),
        "peak_value": float(max(mean_ccf.values(), key=abs)),
    }


# ── Granger causality ──────────────────────────────────────────────────────

def granger_causality(
    y: np.ndarray,
    x: np.ndarray,
    max_lag: int = 10,
) -> dict[int, dict[str, float]]:
    """Test if x Granger-causes y at lags 1..max_lag.

    Returns dict: lag → {ssr_ftest_p, ssr_chi2test_p}.
    """
    from statsmodels.tsa.stattools import grangercausalitytests

    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)

    mask = np.isfinite(y) & np.isfinite(x)
    y = y[mask]
    x = x[mask]

    if len(y) < 100:
        return {}

    data = np.column_stack([y, x])
    results = {}

    try:
        gt = grangercausalitytests(data, maxlag=max_lag, verbose=False)
        for lag, res in gt.items():
            results[lag] = {
                "ssr_ftest_p": float(res[0]["ssr_ftest"][1]),
                "ssr_chi2test_p": float(res[0]["ssr_chi2test"][1]),
            }
    except Exception as e:
        results[0] = {"error": str(e)}

    return results


# ── Full correlation suite ──────────────────────────────────────────────────

@dataclass
class CrossAnalysisResult:
    """Cross-analysis result for a family."""
    family: str
    pearson_matrix: pd.DataFrame | None = None
    spearman_matrix: pd.DataFrame | None = None
    distance_corr_pairs: dict[str, float] = field(default_factory=dict)
    rolling_ccf_results: dict[str, dict] = field(default_factory=dict)
    granger_results: dict[str, dict] = field(default_factory=dict)
    cointegration_results: dict[str, SubsampledTestResult] = field(default_factory=dict)


def run_cross_analysis(
    log_returns: pd.DataFrame,
    wide: pd.DataFrame,
) -> dict[str, CrossAnalysisResult]:
    """Run full correlation suite for all Tier 2 families.

    Returns dict: family_name → CrossAnalysisResult
    """
    tier2_families = families_in_tier(2)
    all_results = {}

    for fam_name in tier2_families:
        fam = FAMILIES[fam_name]
        result = CrossAnalysisResult(family=fam_name)

        ret_cols = [f"{p}_logret" for p in fam.products]
        available = [c for c in ret_cols if c in log_returns.columns]

        if len(available) < 2:
            continue

        fam_rets = log_returns[available].dropna()

        # 1. Pearson + Spearman
        result.pearson_matrix = fam_rets.corr(method="pearson")
        result.spearman_matrix = fam_rets.corr(method="spearman")

        # 2. Distance correlation
        for i, col_i in enumerate(available):
            for j, col_j in enumerate(available):
                if j <= i:
                    continue
                pair_key = f"{col_i}/{col_j}"
                dcor = distance_correlation(
                    fam_rets[col_i].values, fam_rets[col_j].values,
                )
                result.distance_corr_pairs[pair_key] = dcor

        # 3. Rolling CCF (sample: first 3 pairs per family)
        pairs_done = 0
        for i, col_i in enumerate(available):
            for j, col_j in enumerate(available):
                if j <= i:
                    continue
                if pairs_done >= 3:
                    break
                pair_key = f"{col_i}/{col_j}"
                ccf = rolling_ccf(
                    fam_rets[col_i].values,
                    fam_rets[col_j].values,
                )
                result.rolling_ccf_results[pair_key] = ccf
                pairs_done += 1
            if pairs_done >= 3:
                break

        # 4. Granger causality (first 2 pairs per family)
        pairs_done = 0
        for i, col_i in enumerate(available):
            for j, col_j in enumerate(available):
                if j <= i:
                    continue
                if pairs_done >= 2:
                    break
                pair_key = f"{col_i}←{col_j}"
                try:
                    gr = granger_causality(
                        fam_rets[col_i].values,
                        fam_rets[col_j].values,
                    )
                    result.granger_results[pair_key] = gr
                except Exception:
                    pass
                pairs_done += 1
            if pairs_done >= 2:
                break

        # 5. Cointegration (Engle-Granger with subsample calibration)
        for i, prod_y in enumerate(fam.products):
            for j, prod_x in enumerate(fam.products):
                if j <= i:
                    continue
                y_col = f"{prod_y}_mid"
                x_col = f"{prod_x}_mid"
                if y_col not in wide.columns or x_col not in wide.columns:
                    continue
                y = wide[y_col].values
                x = wide[x_col].values
                pair_key = f"{prod_y}/{prod_x}"
                eg = engle_granger_test(y, x)
                eg.product = pair_key
                result.cointegration_results[pair_key] = eg

        all_results[fam_name] = result

    return all_results
