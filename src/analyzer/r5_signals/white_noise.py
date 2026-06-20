"""White noise classification for R5 return series.

Replaces spectral entropy as the primary Tier 2 triage. Spectral entropy ≈ 1.0
confirms flat power spectra (no periodic structure), but cannot distinguish:
  - IID Gaussian white noise (no edge beyond MM spread)
  - Leptokurtic white noise with mean-reversion (contrarian signal)
  - GARCH white noise (volatility clustering, direction unpredictable)
  - Mildly autocorrelated white noise (small contrarian overlay)

This module runs the full test suite:
  1. ACF at lags 1-10 (direction predictability)
  2. Ljung-Box test at lag 10 (joint autocorrelation)
  3. ARCH-LM test at lag 5 (volatility clustering / GARCH effects)
  4. Jarque-Bera test (Gaussianity)
  5. Skewness / excess kurtosis

And classifies each product into one of five categories:
  - IID_GAUSSIAN: no edge beyond MM spread → pure market-making
  - IID_NON_GAUSSIAN: no autocorrelation or ARCH, but heavy tails → MM with tail risk mgmt
  - ACF_ARCH: significant mean-reversion + volatility clustering → contrarian + GARCH MM
  - ACF_ONLY: significant mean-reversion, no ARCH → MM + small contrarian overlay
  - ARCH_ONLY: no direction signal, but volatility clustering → MM with vol-adapted quoting
  - MARGINAL: borderline results → default to MM
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import jarque_bera, skew, kurtosis

from .families import ALL_PRODUCTS, PRODUCT_TO_FAMILY


# ── Constants ──────────────────────────────────────────────────────────────

LB_LAG = 10
ARCH_LAG = 5
LB_ALPHA = 0.01
ARCH_ALPHA = 0.01
JB_ALPHA = 0.01
ACF_THRESHOLD = 0.05  # |ACF1| above this = significant direction signal
JB_SUBSAMPLE = 5000   # Jarque-Bera is sensitive to N; subsample for stability


# ── Data classes ────────────────────────────────────────────────────────────

@dataclass
class WhiteNoiseResult:
    """White noise classification for a single product."""
    product: str
    family: str
    acf1: float = 0.0
    max_abs_acf: float = 0.0
    acf_1to10: list[float] = field(default_factory=list)
    ljung_box_p10: float = 1.0
    arch_lm_p: float = 1.0
    abs_ret_acf1: float = 0.0
    skewness: float = 0.0
    excess_kurtosis: float = 0.0
    jb_p: float = 1.0
    vol_per_tick: float = 0.0
    classification: str = "UNTESTED"

    @property
    def has_acf(self) -> bool:
        """Significant autocorrelation (direction predictability)."""
        return abs(self.acf1) > ACF_THRESHOLD or self.ljung_box_p10 < LB_ALPHA

    @property
    def has_arch(self) -> bool:
        """Significant volatility clustering."""
        return self.arch_lm_p < ARCH_ALPHA

    @property
    def is_gaussian(self) -> bool:
        """Passes Jarque-Bera Gaussianity test."""
        return self.jb_p > JB_ALPHA

    @property
    def is_iid(self) -> bool:
        """No significant autocorrelation or ARCH effects."""
        return not self.has_acf and not self.has_arch

    @property
    def contrarian_signal_strength(self) -> float:
        """Magnitude of negative ACF1 as a fraction of vol.
        Only meaningful when ACF1 < 0 (mean-reverting)."""
        if self.acf1 >= 0 or self.vol_per_tick <= 0:
            return 0.0
        return abs(self.acf1)  # dimensionless; multiply by vol for price-scale edge

    @property
    def signal_classification(self) -> str:
        """Human-readable signal description."""
        if self.classification == "ACF_ARCH":
            if self.acf1 < -0.1:
                return "strong mean-reversion + GARCH"
            return "mild mean-reversion + GARCH"
        if self.classification == "ACF_ONLY":
            if self.acf1 < -0.05:
                return "moderate mean-reversion"
            return "mild mean-reversion"
        if self.classification == "ARCH_ONLY":
            return "volatility clustering (GARCH), no direction signal"
        if self.classification == "IID_GAUSSIAN":
            return "pure white noise → market-making optimal"
        if self.classification == "IID_NON_GAUSSIAN":
            return "iid with heavy tails → MM with tail risk"
        return "borderline → default to MM"


@dataclass
class WhiteNoiseReport:
    """Complete white noise classification for all products."""
    results: dict[str, WhiteNoiseResult] = field(default_factory=dict)

    @property
    def classification_counts(self) -> dict[str, int]:
        """Count of products by classification."""
        from collections import Counter
        return dict(Counter(r.classification for r in self.results.values()))

    @property
    def non_iid_products(self) -> list[WhiteNoiseResult]:
        """Products with any non-IID behavior, sorted by |ACF1| descending."""
        return sorted(
            [r for r in self.results.values() if not r.is_iid],
            key=lambda r: abs(r.acf1),
            reverse=True,
        )

    @property
    def arch_only_products(self) -> list[WhiteNoiseResult]:
        """Products with ARCH but no ACF (direction unpredictable, vol predictable)."""
        return sorted(
            [r for r in self.results.values()
             if r.has_arch and not r.has_acf],
            key=lambda r: r.arch_lm_p,
        )

    @property
    def contrarian_candidates(self) -> list[WhiteNoiseResult]:
        """Products with negative ACF1 (mean-reverting), strongest first."""
        return sorted(
            [r for r in self.results.values() if r.acf1 < -ACF_THRESHOLD],
            key=lambda r: r.acf1,
        )


# ── Classification logic ───────────────────────────────────────────────────

def _classify(result: WhiteNoiseResult) -> str:
    """Classify a WhiteNoiseResult into one of the five categories."""
    has_acf = result.has_acf
    has_arch = result.has_arch

    if has_acf and has_arch:
        return "ACF_ARCH"
    if has_acf:
        return "ACF_ONLY"
    if has_arch:
        return "ARCH_ONLY"
    # iid — check Gaussianity
    if result.is_gaussian and abs(result.excess_kurtosis) < 1.0 and abs(result.skewness) < 0.1:
        return "IID_GAUSSIAN"
    return "IID_NON_GAUSSIAN"


# ── Per-product analysis ────────────────────────────────────────────────────

def analyze_product(product: str, log_returns: pd.DataFrame) -> WhiteNoiseResult:
    """Run white noise test suite on a single product's log returns."""
    col = f"{product}_logret"
    if col not in log_returns.columns:
        return WhiteNoiseResult(product=product, family=PRODUCT_TO_FAMILY.get(product, ""))

    s = log_returns[col].dropna().values
    n = len(s)
    if n < 100:
        return WhiteNoiseResult(product=product, family=PRODUCT_TO_FAMILY.get(product, ""))

    family = PRODUCT_TO_FAMILY.get(product, "")

    # ACF at lags 1-10
    acf_vals = []
    for lag in range(1, 11):
        if n > lag + 1:
            acf_vals.append(float(np.corrcoef(s[lag:], s[:-lag])[0, 1]))

    max_abs_acf = float(max(abs(v) for v in acf_vals)) if acf_vals else 0.0

    # |returns| autocorrelation at lag 1
    abs_s = np.abs(s)
    abs_acf1 = float(np.corrcoef(abs_s[1:], abs_s[:-1])[0, 1]) if n > 1 else 0.0

    # Ljung-Box at lag 10
    from statsmodels.stats.diagnostic import acorr_ljungbox
    try:
        lb = acorr_ljungbox(s, lags=[LB_LAG], return_df=True)
        lb_p = float(lb["lb_pvalue"].iloc[0])
    except Exception:
        lb_p = 1.0

    # ARCH-LM at lag 5
    from statsmodels.stats.diagnostic import het_arch
    try:
        _, arch_p, _, _ = het_arch(s, nlags=ARCH_LAG)
        arch_p = float(arch_p)
    except Exception:
        arch_p = 1.0

    # Skewness and kurtosis
    sk = float(skew(s))
    kt = float(kurtosis(s))

    # Jarque-Bera (subsampled for stability)
    try:
        sub = s[:JB_SUBSAMPLE] if n > JB_SUBSAMPLE else s
        _, jb_p = jarque_bera(sub)
        jb_p = float(jb_p)
    except Exception:
        jb_p = 1.0

    vol = float(np.std(s))

    result = WhiteNoiseResult(
        product=product,
        family=family,
        acf1=acf_vals[0] if acf_vals else 0.0,
        max_abs_acf=max_abs_acf,
        acf_1to10=acf_vals,
        ljung_box_p10=lb_p,
        arch_lm_p=arch_p,
        abs_ret_acf1=abs_acf1,
        skewness=sk,
        excess_kurtosis=kt,
        jb_p=jb_p,
        vol_per_tick=vol,
    )
    result.classification = _classify(result)
    return result


# ── Full pipeline ──────────────────────────────────────────────────────────

def classify_all(log_returns: pd.DataFrame) -> WhiteNoiseReport:
    """Run white noise classification on all 50 R5 products."""
    report = WhiteNoiseReport()
    for product in ALL_PRODUCTS:
        report.results[product] = analyze_product(product, log_returns)
    return report


# ── MM edge computation ────────────────────────────────────────────────────

def compute_mm_edge(
    wn_report: WhiteNoiseReport,
    spreads: pd.DataFrame,
) -> dict[str, dict[str, float]]:
    """Compute market-making edge metrics for each product.

    For IID products: adverse selection = 0, edge = spread / 2 per fill.
    For ACF products: adverse selection = |ACF1| * vol * mid_price,
    reducing effective edge.
    """
    results = {}
    mid_price_approx = 10000.0  # R5 products are ~10000 mid

    for product, wn in wn_report.results.items():
        spread_col = f"{product}_spread"
        if spread_col not in spreads.columns:
            continue

        avg_spread = float(spreads[spread_col].dropna().mean())
        mm_edge = avg_spread / 2.0  # in price units

        # Adverse selection cost for non-IID products
        adverse_selection = 0.0
        contrarian_edge = 0.0
        if wn.has_acf and wn.acf1 < 0:
            # Negative ACF1 = mean-reverting: if you quote passive, adverse flow
            # costs you |ACF1| * vol * mid_price per tick on average
            adverse_selection = abs(wn.acf1) * wn.vol_per_tick * mid_price_approx
            # But contrarian overlay earns: |ACF1| * vol * mid_price
            contrarian_edge = abs(wn.acf1) * wn.vol_per_tick * mid_price_approx

        net_mm_edge = mm_edge - adverse_selection
        signal_mm_ratio = contrarian_edge / mm_edge if mm_edge > 0 else 0.0

        results[product] = {
            "family": wn.family,
            "classification": wn.classification,
            "avg_spread": avg_spread,
            "mm_edge_half_spread": mm_edge,
            "adverse_selection": adverse_selection,
            "net_mm_edge": net_mm_edge,
            "contrarian_edge": contrarian_edge,
            "signal_mm_ratio": signal_mm_ratio,
        }

    return results
