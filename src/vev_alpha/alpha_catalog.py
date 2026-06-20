"""Categorized alpha catalogue for the VEV/Hilbert-GKW research stack."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import pandas as pd


@dataclass(frozen=True, slots=True)
class AlphaCategory:
    """A stable high-level alpha family."""

    code: str
    name: str


@dataclass(frozen=True, slots=True)
class AlphaDefinition:
    """One catalogue alpha and the feature column that represents it."""

    alpha_id: int
    slug: str
    name: str
    category: str
    signal_column: str
    role: str


ALPHA_CATEGORIES: tuple[AlphaCategory, ...] = (
    AlphaCategory("A", "Core executable"),
    AlphaCategory("B", "Butterfly and curvature"),
    AlphaCategory("C", "Adjacent spread"),
    AlphaCategory("D", "Cluster residual"),
    AlphaCategory("E", "PCA and Hilbert surface factor"),
    AlphaCategory("F", "Regime and trend"),
    AlphaCategory("G", "HYDROGEL-VELVET driver"),
    AlphaCategory("H", "Probability density and IV proxy"),
    AlphaCategory("I", "No-arb and quality"),
    AlphaCategory("J", "Microstructure and execution"),
    AlphaCategory("K", "Horizon selection"),
    AlphaCategory("L", "Change point and regime break"),
    AlphaCategory("M", "Meta selection and scoring"),
)


def _alpha(alpha_id: int, slug: str, name: str, category: str, role: str) -> AlphaDefinition:
    return AlphaDefinition(
        alpha_id=alpha_id,
        slug=slug,
        name=name,
        category=category,
        signal_column=f"alpha_{alpha_id:03d}_{slug}",
        role=role,
    )


ALPHA_DEFINITIONS: tuple[AlphaDefinition, ...] = (
    _alpha(1, "gkw_curvature_residual_fade", "Hilbert-GKW curvature residual fade", "A", "trade"),
    _alpha(2, "loosened_gkw_probe", "Loosened GKW residual probe", "A", "probe"),
    _alpha(3, "tiered_residual_fade", "Tiered residual-fade", "A", "trade"),
    _alpha(4, "fast_residual_reversal", "Fast residual reversal", "A", "entry"),
    _alpha(5, "fast_residual_deceleration", "Fast residual deceleration", "A", "entry"),
    _alpha(6, "raw_middle_butterfly", "Raw middle butterfly", "B", "trade"),
    _alpha(7, "residualized_middle_butterfly", "Residualized middle butterfly", "B", "trade"),
    _alpha(8, "executable_bid_ask_butterfly", "Executable bid/ask butterfly", "B", "execution"),
    _alpha(9, "center_fly_hilbert_factor", "Center-fly Hilbert factor", "B", "trade"),
    _alpha(10, "hilbert_curvature_factor", "Hilbert curvature factor", "B", "regime"),
    _alpha(11, "lower_convexity_trend", "5100-5200-5300 convexity trend", "B", "trend"),
    _alpha(12, "middle_convexity_mean_reversion", "5200-5300-5400 mean reversion", "B", "trade"),
    _alpha(13, "upper_convexity_migration", "5300-5400-5500 convexity migration", "B", "regime"),
    _alpha(14, "adjacent_5200_5300_rv", "VEV_5200-VEV_5300 adjacent RV", "C", "trade"),
    _alpha(15, "adjacent_5300_5400_rv", "VEV_5300-VEV_5400 wing RV", "C", "trade"),
    _alpha(16, "adjacent_spread_divergence", "Adjacent-spread divergence", "C", "trade"),
    _alpha(
        17,
        "fallback_adjacent_execution",
        "Fallback adjacent-spread execution",
        "C",
        "execution",
    ),
    _alpha(18, "vertical_spread_residual", "Vertical spread residual", "C", "trade"),
    _alpha(19, "common_cluster_residual", "VEV common cluster residual", "D", "trade"),
    _alpha(20, "leave_one_out_residual", "Leave-one-out residual", "D", "trade"),
    _alpha(21, "vev_5300_center_mispricing", "VEV_5300 center mispricing", "D", "trade"),
    _alpha(22, "vev_5400_noisy_wing_residual", "VEV_5400 noisy-wing residual", "D", "trade"),
    _alpha(23, "vev_5100_anchor_deviation", "VEV_5100 anchor deviation", "D", "context"),
    _alpha(24, "pc1_common_surface_trend", "PC1 common-surface trend", "E", "trend"),
    _alpha(25, "pc2_slope_skew_migration", "PC2 slope/skew migration", "E", "regime"),
    _alpha(26, "pc3_curvature", "PC3 curvature", "E", "trade"),
    _alpha(27, "twist_factor", "Twist factor", "E", "experimental"),
    _alpha(28, "surface_manifold_deviation", "Surface manifold deviation", "E", "entry"),
    _alpha(29, "projection_residual_compression", "Projection residual compression", "E", "sizing"),
    _alpha(30, "middle_ladder_trend_follow", "Middle-ladder trend-follow", "F", "trend"),
    _alpha(31, "slow_factor_continuation", "Slow-factor continuation", "F", "trend"),
    _alpha(32, "slow_fast_disagreement", "Slow/fast disagreement", "F", "entry"),
    _alpha(33, "convexity_migration_downward", "Convexity migration downward", "F", "regime"),
    _alpha(34, "upper_middle_decay", "Upper-middle decay", "F", "regime"),
    _alpha(35, "surface_repricing", "Surface repricing", "F", "trend"),
    _alpha(36, "vol_expansion_no_fade", "Volatility expansion / no-fade", "F", "filter"),
    _alpha(37, "hydrogel_velvet_spread_regime", "HYDROGEL-VELVET spread regime", "G", "regime"),
    _alpha(38, "spot_conditioned_butterfly", "Spot-conditioned butterfly", "G", "trade"),
    _alpha(39, "spot_spread_lead_lag", "Spot-spread lead-lag", "G", "entry"),
    _alpha(40, "spot_fly_coherence_phase", "Coherence / phase-lag", "G", "experimental"),
    _alpha(41, "velvet_anchor", "VELVET anchor", "G", "regime"),
    _alpha(42, "probability_slope", "Probability slope", "H", "confirmation"),
    _alpha(43, "probability_curvature", "Probability curvature", "H", "confirmation"),
    _alpha(44, "middle_density_shift", "Middle density shift", "H", "confirmation"),
    _alpha(45, "upper_tail_pressure", "Upper-tail pressure", "H", "regime"),
    _alpha(
        46,
        "probability_band_saturation_filter",
        "Probability band saturation filter",
        "H",
        "filter",
    ),
    _alpha(47, "probability_ordering_noarb", "Probability-ordering no-arb", "H", "diagnostic"),
    _alpha(48, "synthetic_gap_quality", "Synthetic gap quality", "I", "quality"),
    _alpha(49, "time_value_concentration", "Time-value concentration", "I", "quality"),
    _alpha(50, "wing_instability", "Wing instability", "I", "diagnostic"),
    _alpha(51, "noarb_activity_state", "No-arb activity state", "I", "regime"),
    _alpha(52, "microprice_confirmation", "Microprice confirmation", "J", "execution"),
    _alpha(53, "obi_confirmation", "OBI confirmation", "J", "execution"),
    _alpha(54, "obi_non_contradiction", "OBI non-contradiction", "J", "filter"),
    _alpha(55, "spread_percentile", "Spread percentile", "J", "quality"),
    _alpha(56, "trade_count_liquidity_support", "Trade count / liquidity support", "J", "quality"),
    _alpha(
        57,
        "mark_01_mark_22_flow_confirmation",
        "Mark 01 / Mark 22 flow confirmation",
        "J",
        "flow",
    ),
    _alpha(58, "passive_queue", "Passive queue", "J", "execution"),
    _alpha(59, "semi_aggressive_execution", "Semi-aggressive execution", "J", "execution"),
    _alpha(60, "staged_butterfly_execution", "Staged butterfly execution", "J", "execution"),
    _alpha(61, "adjacent_spread_fallback", "Adjacent-spread fallback", "J", "execution"),
    _alpha(62, "microstructure_horizon", "Microstructure horizon", "K", "horizon"),
    _alpha(
        63,
        "butterfly_mean_reversion_horizon",
        "Butterfly mean-reversion horizon",
        "K",
        "horizon",
    ),
    _alpha(64, "surface_repricing_horizon", "Surface repricing horizon", "K", "horizon"),
    _alpha(65, "vol_expansion_horizon", "Volatility expansion horizon", "K", "horizon"),
    _alpha(66, "cusum_regime_break", "CUSUM regime-break", "L", "filter"),
    _alpha(67, "stitched_timestamp_gap_filter", "Stitched timestamp gap filter", "L", "quality"),
    _alpha(68, "slow_curvature_acceleration", "Slow curvature acceleration", "L", "filter"),
    _alpha(69, "residual_persistence", "Residual persistence", "L", "filter"),
    _alpha(70, "alpha_score_composite", "Alpha score composite", "M", "meta"),
    _alpha(71, "execution_score_composite", "Execution score composite", "M", "meta"),
    _alpha(72, "rank_zscore_agreement", "Rank + z-score agreement", "M", "meta"),
    _alpha(73, "vol_normalized_residual", "Vol-normalized residual", "M", "transform"),
    _alpha(74, "residual_closure", "Residual closure", "M", "horizon"),
    _alpha(75, "fill_probability", "Fill-probability", "M", "execution"),
)


def alpha_definitions_by_category(category: str) -> tuple[AlphaDefinition, ...]:
    """Return definitions for a category code."""
    return tuple(alpha for alpha in ALPHA_DEFINITIONS if alpha.category == category)


def alpha_catalog_frame(definitions: Iterable[AlphaDefinition] = ALPHA_DEFINITIONS) -> pd.DataFrame:
    """Return a tabular catalogue for reports and artifact export."""
    categories = {category.code: category.name for category in ALPHA_CATEGORIES}
    rows = []
    for alpha in definitions:
        row = asdict(alpha)
        row["category_name"] = categories.get(alpha.category, alpha.category)
        rows.append(row)
    return pd.DataFrame(rows)


def alpha_signal_columns() -> list[str]:
    """Stable ordered list of alpha signal columns."""
    return [alpha.signal_column for alpha in ALPHA_DEFINITIONS]


__all__ = [
    "ALPHA_CATEGORIES",
    "ALPHA_DEFINITIONS",
    "AlphaCategory",
    "AlphaDefinition",
    "alpha_catalog_frame",
    "alpha_definitions_by_category",
    "alpha_signal_columns",
]
