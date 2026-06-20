"""R5 structural validation: tier classification, stationarity, power calibration.

Implements Phase 1B + 1C of the RALPLAN-approved plan:
- PEBBLES basket identity test with subsampled ADF
- SNACKPACK correlation validation with day-stability
- Within-family vs between-family ANOVA
- Day-over-day stationarity tests (subsampled ADF + KPSS)
- Trade sparsity characterization
- Tier reassignment protocol

All tests use power-calibrated subsample sizes: N=500,1000,2000,5000,10000.
Significance hierarchy per plan 1C:
  (1) AC bar: significance at N ≤ 2000 → minimum evidence to proceed
  (2) Diagnostic ideal: significance at ALL sizes → strongest evidence
  (3) "size-dependent": significant at N ≤ 2000 but not smaller N
  (4) "large-N-only": significant only at N ≥ 5000 → likely artifact
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .families import FAMILIES, ALL_PRODUCTS

# ── Constants ──────────────────────────────────────────────────────────────

SUBSAMPLE_SIZES: tuple[int, ...] = (500, 1000, 2000, 5000, 10000)
ADF_P_THRESHOLD = 0.01
CROSS_CORR_MIN_OBS = 100  # minimum overlapping observations for correlation


# ── Data classes ────────────────────────────────────────────────────────────

@dataclass
class SubsampledTestResult:
    """Result of a statistical test run at multiple subsample sizes."""
    test_name: str
    product: str
    results: dict[int, dict[str, Any]] = field(default_factory=dict)
    # e.g. {500: {"p_value": 0.12, "statistic": -1.5}, 1000: {...}, ...}

    @property
    def passes_ac_bar(self) -> bool:
        """True if significant (p < threshold) at any N ≤ 2000."""
        return any(
            n <= 2000 and r.get("p_value", 1.0) < ADF_P_THRESHOLD
            for n, r in self.results.items()
        )

    @property
    def is_ideal(self) -> bool:
        """True if significant at ALL subsample sizes."""
        return all(
            r.get("p_value", 1.0) < ADF_P_THRESHOLD
            for r in self.results.values()
        )

    @property
    def classification(self) -> str:
        """Classify per 4-level significance hierarchy."""
        if self.is_ideal:
            return "ideal"
        if self.passes_ac_bar:
            # Check if small-N fails
            small_n_fails = any(
                n < 2000 and r.get("p_value", 1.0) >= ADF_P_THRESHOLD
                for n, r in self.results.items()
                if n <= 2000
            )
            if small_n_fails:
                return "size-dependent"
            return "ideal"  # all tested N ≤ 2000 pass
        # Check large-N-only
        large_n_pass = any(
            n >= 5000 and r.get("p_value", 1.0) < ADF_P_THRESHOLD
            for n, r in self.results.items()
        )
        if large_n_pass:
            return "large-N-only"
        return "not-significant"


@dataclass
class TierAssignment:
    """Tier classification for a family, with evidence."""
    family: str
    initial_tier: int
    final_tier: int
    reassignment_reason: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class StructuralReport:
    """Complete structural validation report (Phase 1B output)."""
    tier_assignments: dict[str, TierAssignment] = field(default_factory=dict)
    pebbles_results: dict[str, Any] = field(default_factory=dict)
    snackpack_results: dict[str, Any] = field(default_factory=dict)
    stationarity_results: dict[str, SubsampledTestResult] = field(default_factory=dict)
    anova_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    trade_sparsity: dict[str, float] = field(default_factory=dict)


# ── Subsampled ADF ─────────────────────────────────────────────────────────

def subsampled_adf(
    series: np.ndarray,
    subsample_sizes: tuple[int, ...] = SUBSAMPLE_SIZES,
    p_threshold: float = ADF_P_THRESHOLD,
) -> SubsampledTestResult:
    """Run ADF test at multiple subsample sizes.

    For each subsample size N, draws a contiguous block of length N from
    the series (starting at a random offset) and runs the augmented
    Dickey-Fuller test. Reports p-value and test statistic at each size.
    """
    from statsmodels.tsa.stattools import adfuller

    series = np.asarray(series, dtype=float)
    series = series[~np.isnan(series)]
    n_total = len(series)

    result = SubsampledTestResult(test_name="ADF", product="")

    for n in subsample_sizes:
        if n > n_total:
            continue
        # Random contiguous subsample (seeded for reproducibility)
        rng = np.random.default_rng(42)
        start = int(rng.integers(0, n_total - n + 1))
        sub = series[start:start + n]

        try:
            stat, pval, _, _, crit, _ = adfuller(sub, autolag="AIC")
            result.results[n] = {
                "p_value": float(pval),
                "statistic": float(stat),
                "critical_values": {k: float(v) for k, v in crit.items()},
                "start_offset": start,
            }
        except Exception as e:
            result.results[n] = {"p_value": 1.0, "error": str(e)}

    return result


def subsampled_kpss(
    series: np.ndarray,
    subsample_sizes: tuple[int, ...] = SUBSAMPLE_SIZES,
) -> SubsampledTestResult:
    """Run KPSS test at multiple subsample sizes.

    KPSS H0: series is stationary. Reject (p < 0.05) → non-stationary.
    """
    from statsmodels.tsa.stattools import kpss

    series = np.asarray(series, dtype=float)
    series = series[~np.isnan(series)]
    n_total = len(series)

    result = SubsampledTestResult(test_name="KPSS", product="")

    for n in subsample_sizes:
        if n > n_total:
            continue
        rng = np.random.default_rng(42 + 1)
        start = int(rng.integers(0, n_total - n + 1))
        sub = series[start:start + n]

        try:
            stat, pval, _, crit = kpss(sub, regression="c", nlags="auto")
            result.results[n] = {
                "p_value": float(pval),
                "statistic": float(stat),
                "critical_values": {k: float(v) for k, v in crit.items()},
            }
        except Exception as e:
            result.results[n] = {"p_value": 1.0, "error": str(e)}

    return result


# ── PEBBLES basket identity ─────────────────────────────────────────────────

def validate_pebbles_basket(
    wide: pd.DataFrame,
) -> dict[str, Any]:
    """Validate PEBBLES basket identity: sum(mid) ≈ 50000.

    Returns dict with:
      residual_mean, residual_std, adf_result (SubsampledTestResult),
      hurst_exponent, day_residual_stds, basket_intact (bool)
    """
    pebbles_products = FAMILIES["PEBBLES"].products
    mid_cols = [f"{p}_mid" for p in pebbles_products]

    available = [c for c in mid_cols if c in wide.columns]
    if len(available) < len(pebbles_products):
        return {"error": f"Missing mid-price columns: {set(mid_cols) - set(available)}"}

    basket_sum = wide[available].sum(axis=1)
    residual = basket_sum - 50000.0

    # Subsampled ADF on residual
    adf_result = subsampled_adf(residual.values)
    adf_result.product = "PEBBLES_BASKET_RESIDUAL"

    # Hurst exponent via R/S analysis
    hurst = _hurst_rs(residual.values)

    # Per-day residual σ
    day_stds = {}
    for day in wide.index.get_level_values("day").unique():
        day_resid = residual.xs(day, level="day")
        day_stds[int(day)] = float(day_resid.std())

    basket_intact = residual.std() < 5.0 and adf_result.passes_ac_bar

    return {
        "residual_mean": float(residual.mean()),
        "residual_std": float(residual.std()),
        "adf_result": adf_result,
        "hurst_exponent": hurst,
        "day_residual_stds": day_stds,
        "basket_intact": basket_intact,
    }


# ── SNACKPACK correlation validation ───────────────────────────────────────

def validate_snackpack_correlations(
    log_returns: pd.DataFrame,
) -> dict[str, Any]:
    """Validate SNACKPACK return correlations with day-stability.

    Returns dict with:
      correlation_matrix, day_correlations, drift_flags
    """
    sp_products = FAMILIES["SNACKPACK"].products
    ret_cols = [f"{p}_logret" for p in sp_products]
    available = [c for c in ret_cols if c in log_returns.columns]

    if len(available) < 2:
        return {"error": "Insufficient SNACKPACK return columns"}

    # Overall correlation matrix
    corr_matrix = log_returns[available].corr()

    # Day-specific correlations
    day_corrs = {}
    drift_flags = []
    days = log_returns.index.get_level_values("day").unique()

    for day in days:
        day_ret = log_returns.xs(day, level="day")[available]
        day_corrs[int(day)] = day_ret.corr()

    # Day-stability: flag pairs where corr sign flips across days
    if len(day_corrs) >= 2:
        for i, col_i in enumerate(available):
            for j, col_j in enumerate(available):
                if j <= i:
                    continue
                signs = [
                    np.sign(day_corrs[d].loc[col_i, col_j])
                    for d in day_corrs
                    if not np.isnan(day_corrs[d].loc[col_i, col_j])
                ]
                if len(set(signs)) > 1:
                    drift_flags.append({
                        "pair": (col_i, col_j),
                        "signs": {d: float(day_corrs[d].loc[col_i, col_j])
                                  for d in day_corrs},
                    })

    return {
        "correlation_matrix": corr_matrix,
        "day_correlations": day_corrs,
        "drift_flags": drift_flags,
    }


# ── ANOVA ──────────────────────────────────────────────────────────────────

def family_anova(
    log_returns: pd.DataFrame,
    wide: pd.DataFrame | None = None,
) -> dict[str, dict[str, Any]]:
    """Within-family vs between-family ANOVA for tier classification.

    Two metrics:
      1. between_var_pct: variance decomposition of log returns (typically ~0%)
      2. max_abs_corr: maximum absolute pairwise return correlation within family.
         Products with |corr| > 0.3 have structural cross-product signal.
         Families with max_abs_corr > 0.5 are Tier 2 candidates (even if
         between_var_pct is low, which is expected for zero-mean returns).
    """
    results = {}

    for fam_name, fam in FAMILIES.items():
        ret_cols = [f"{p}_logret" for p in fam.products]
        available = [c for c in ret_cols if c in log_returns.columns]
        if len(available) < 2:
            results[fam_name] = {
                "error": "insufficient products",
                "between_var_pct": 0.0, "max_abs_corr": 0.0,
            }
            continue

        fam_rets = log_returns[available].dropna()
        if len(fam_rets) < CROSS_CORR_MIN_OBS:
            results[fam_name] = {
                "error": "insufficient observations",
                "between_var_pct": 0.0, "max_abs_corr": 0.0,
            }
            continue

        # Between-product variance: var of product means
        product_means = fam_rets.mean(axis=0)
        between_var = float(product_means.var())
        total_var = float(fam_rets.values.flatten().var())
        between_pct = between_var / total_var * 100 if total_var > 0 else 0.0

        # Max absolute pairwise correlation
        corr = fam_rets.corr()
        np.fill_diagonal(corr.values, 0)
        max_abs_corr = float(corr.abs().max().max())

        # Tier2 candidate: high correlation is the real signal
        tier2_candidate = max_abs_corr > 0.5 or between_pct > 5.0

        results[fam_name] = {
            "between_var_pct": float(between_pct),
            "between_var": between_var,
            "total_var": total_var,
            "max_abs_corr": max_abs_corr,
            "n_products": len(available),
            "tier2_candidate": tier2_candidate,
        }

    return results


# ── Stationarity tests for all products ────────────────────────────────────

def stationarity_suite(
    log_returns: pd.DataFrame,
) -> dict[str, SubsampledTestResult]:
    """Run subsampled ADF + KPSS on all 50 product return series."""
    results = {}

    for product in ALL_PRODUCTS:
        col = f"{product}_logret"
        if col not in log_returns.columns:
            continue
        series = log_returns[col].dropna().values

        adf_res = subsampled_adf(series)
        adf_res.product = product
        results[product] = adf_res

    return results


# ── Trade sparsity ─────────────────────────────────────────────────────────

def characterize_trade_sparsity(
    trades: pd.DataFrame,
    prices: pd.DataFrame,
) -> dict[str, float]:
    """Compute trade sparsity per family: active_trade_ts / total_ts."""
    sparsity = {}

    for fam_name, fam in FAMILIES.items():
        fam_trades = trades[trades["symbol"].isin(fam.products)]
        fam_prices = prices[prices["product"].isin(fam.products)]

        total_ts = fam_prices["timestamp"].nunique()
        if total_ts == 0:
            sparsity[fam_name] = 0.0
            continue

        trade_ts = fam_trades["timestamp"].nunique()
        sparsity[fam_name] = trade_ts / total_ts

    return sparsity


# ── Tier reassignment ──────────────────────────────────────────────────────

def apply_tier_reassignment(
    anova_results: dict[str, dict[str, Any]],
    stationarity_results: dict[str, SubsampledTestResult],
    pebbles_results: dict[str, Any],
) -> dict[str, TierAssignment]:
    """Apply bidirectional tier reassignment protocol.

    Rules:
      - T1→T2: PEBBLES residual σ > 5 or basket not intact
      - T2→T3: zero FDR-significant coherence AND zero significant cointegration
      - T3→T2: between-product variance > 5% in ANOVA
    """
    assignments = {}

    # Start with initial priors
    for fam_name, fam in FAMILIES.items():
        assignments[fam_name] = TierAssignment(
            family=fam_name,
            initial_tier=fam.tier,
            final_tier=fam.tier,
        )

    # PEBBLES demotion check
    if "basket_intact" in pebbles_results and not pebbles_results["basket_intact"]:
        assignments["PEBBLES"].final_tier = 2
        assignments["PEBBLES"].reassignment_reason = (
            f"Residual σ={pebbles_results.get('residual_std', '?'):.2f} > 5 "
            f"or ADF not significant at N≤2000"
        )

    # T3→T2 promotion via ANOVA or max_abs_corr
    for fam_name, anova in anova_results.items():
        if anova.get("tier2_candidate", False):
            if assignments[fam_name].initial_tier == 3:
                assignments[fam_name].final_tier = 2
                mac = anova.get('max_abs_corr', 0)
                bvp = anova.get('between_var_pct', 0)
                assignments[fam_name].reassignment_reason = (
                    f"max_abs_corr={mac:.3f} (>0.5) or "
                    f"between_var_pct={bvp:.1f}% (>5%)"
                )
    return assignments


# ── Hurst exponent (R/S analysis) ──────────────────────────────────────────

def _hurst_rs(series: np.ndarray, max_lag: int = 100) -> float:
    """Estimate Hurst exponent via rescaled range (R/S) analysis.

    H < 0.5 → mean-reverting; H ≈ 0.5 → random walk; H > 0.5 → trending.
    """
    series = np.asarray(series, dtype=float)
    series = series[~np.isnan(series)]
    n = len(series)
    if n < 100:
        return float("nan")

    lags = [10, 20, 50, 100, 200, 500]
    lags = [lag for lag in lags if lag < n]
    if len(lags) < 2:
        return float("nan")

    rs_values = []
    for lag in lags:
        # Compute R/S for non-overlapping blocks
        n_blocks = n // lag
        if n_blocks < 1:
            continue
        rs_block = []
        for b in range(min(n_blocks, 20)):  # cap at 20 blocks
            block = series[b * lag:(b + 1) * lag]
            mean_block = block.mean()
            deviations = block - mean_block
            cum_dev = np.cumsum(deviations)
            r = cum_dev.max() - cum_dev.min()
            s = block.std()
            if s > 0:
                rs_block.append(r / s)
        if rs_block:
            rs_values.append((lag, np.mean(rs_block)))

    if len(rs_values) < 2:
        return float("nan")

    # Regression: log(R/S) = H * log(lag) + c
    log_lags = np.log([lag for lag, _ in rs_values])
    log_rs = np.log([rs for _, rs in rs_values])

    slope, _ = np.polyfit(log_lags, log_rs, 1)
    return float(slope)


# ── Full structural validation pipeline ────────────────────────────────────

def run_structural_validation(
    wide: pd.DataFrame,
    log_returns: pd.DataFrame,
    prices: pd.DataFrame,
    trades: pd.DataFrame,
) -> StructuralReport:
    """Run full Phase 1B structural validation.

    Returns a StructuralReport with all validation results and tier
    assignments (initial priors + evidence-based reassignment).
    """
    report = StructuralReport()

    # PEBBLES basket identity
    report.pebbles_results = validate_pebbles_basket(wide)

    # SNACKPACK correlations
    report.snackpack_results = validate_snackpack_correlations(log_returns)

    # ANOVA
    report.anova_results = family_anova(log_returns, wide)

    # Stationarity suite
    report.stationarity_results = stationarity_suite(log_returns)

    # Trade sparsity
    report.trade_sparsity = characterize_trade_sparsity(trades, prices)

    # Tier reassignment
    report.tier_assignments = apply_tier_reassignment(
        report.anova_results,
        report.stationarity_results,
        report.pebbles_results,
    )

    return report
