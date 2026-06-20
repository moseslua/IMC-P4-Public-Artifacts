"""Tier 3 baseline analysis + tier reassignment (Phase 4).

Minimal analysis for Tier 3 families:
- Basic correlation (Pearson only)
- ADF stationarity check (subsampled)
- Spread analysis (bid-ask statistics)
- Market-making baseline parameters

Plus bidirectional tier reassignment protocol.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .families import FAMILIES, families_in_tier
from .structural import subsampled_adf, SubsampledTestResult


@dataclass
class BaselineResult:
    """Minimal Tier 3 analysis result."""
    family: str
    correlations: dict[str, float] = field(default_factory=dict)
    adf_results: dict[str, SubsampledTestResult] = field(default_factory=dict)
    spread_stats: dict[str, dict[str, float]] = field(default_factory=dict)
    mm_parameters: dict[str, Any] = field(default_factory=dict)


def compute_spread_stats(
    spreads: pd.DataFrame,
    products: tuple[str, ...],
) -> dict[str, dict[str, float]]:
    """Compute bid-ask spread statistics per product."""
    stats = {}
    for prod in products:
        col = f"{prod}_spread"
        if col not in spreads.columns:
            continue
        s = spreads[col].dropna()
        if len(s) == 0:
            continue
        stats[prod] = {
            "mean": float(s.mean()),
            "median": float(s.median()),
            "std": float(s.std()),
            "min": float(s.min()),
            "max": float(s.max()),
            "p90": float(s.quantile(0.9)),
        }
    return stats


def estimate_mm_parameters(
    wide: pd.DataFrame,
    spreads: pd.DataFrame,
    products: tuple[str, ...],
) -> dict[str, Any]:
    """Estimate market-making baseline parameters per product.

    Returns average spread, average depth, inventory risk estimate.
    """
    params = {}
    for prod in products:
        mid_col = f"{prod}_mid"
        bv_col = f"{prod}_bv"
        spread_col = f"{prod}_spread"

        p = {}

        # Average spread
        if spread_col in spreads.columns:
            p["avg_spread"] = float(spreads[spread_col].dropna().mean())

        # Average depth (best bid volume)
        if bv_col in wide.columns:
            p["avg_depth"] = float(wide[bv_col].dropna().mean())

        # Mid-price volatility (annualized)
        if mid_col in wide.columns:
            rets = wide[mid_col].pct_change().dropna()
            p["volatility_ann"] = float(rets.std() * np.sqrt(252 * 10000))

        # Inventory risk: σ of position change per tick
        if mid_col in wide.columns:
            mid = wide[mid_col].dropna()
            if len(mid) > 100:
                price_changes = mid.diff().dropna()
                p["inventory_risk_per_tick"] = float(price_changes.std())

        params[prod] = p

    return params


def run_tier3_baseline(
    log_returns: pd.DataFrame,
    spreads: pd.DataFrame,
    wide: pd.DataFrame,
) -> dict[str, BaselineResult]:
    """Run minimal Tier 3 analysis for all T3 families."""
    tier3_families = families_in_tier(3)
    results = {}

    for fam_name in tier3_families:
        fam = FAMILIES[fam_name]
        result = BaselineResult(family=fam_name)

        # Basic correlation
        ret_cols = [f"{p}_logret" for p in fam.products]
        available = [c for c in ret_cols if c in log_returns.columns]
        if len(available) >= 2:
            corr = log_returns[available].dropna().corr()
            for i, col_i in enumerate(available):
                for j, col_j in enumerate(available):
                    if j <= i:
                        continue
                    result.correlations[f"{col_i}/{col_j}"] = float(
                        corr.loc[col_i, col_j]
                    )

        # ADF stationarity check
        for prod in fam.products:
            col = f"{prod}_logret"
            if col in log_returns.columns:
                series = log_returns[col].dropna().values
                adf = subsampled_adf(series)
                adf.product = prod
                result.adf_results[prod] = adf

        # Spread stats
        result.spread_stats = compute_spread_stats(spreads, fam.products)

        # MM parameters
        result.mm_parameters = estimate_mm_parameters(wide, spreads, fam.products)

        results[fam_name] = result

    return results
