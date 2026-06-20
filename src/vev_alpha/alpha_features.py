"""Categorized alpha feature materialization for the VEV catalogue."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.vev_alpha.alpha_catalog import ALPHA_CATEGORIES, ALPHA_DEFINITIONS
from src.vev_alpha.config import (
    DEEP_ITM_VEVS,
    HYDROGEL,
    PRIMARY_VEVS,
    STRIKES,
    TRADE_FOCUS,
    VELVET,
    VevAlphaConfig,
)

_ALPHA_BY_ID = {alpha.alpha_id: alpha for alpha in ALPHA_DEFINITIONS}


def add_categorized_alpha_features(
    features: pd.DataFrame,
    config: VevAlphaConfig,
) -> pd.DataFrame:
    """Attach one signal column per catalogue alpha plus category composites.

    The columns are intentionally research features, not independent strategy
    modules.  A positive or negative sign is meaningful inside the feature's
    own family; category composites use clipped standardized values so they are
    stable enough for ablations and model selection.
    """
    out = features.copy()
    if out.empty:
        return out
    out = _add_catalog_helper_features(out, config)
    values = _build_alpha_values(out, config)
    alpha_frame = pd.DataFrame(
        {
            alpha.signal_column: _clean_signal(values.get(alpha.alpha_id), out.index)
            for alpha in ALPHA_DEFINITIONS
        },
        index=out.index,
    )
    out = pd.concat([out, alpha_frame], axis=1)
    out = _add_category_scores(out)
    return out


def _add_catalog_helper_features(out: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    out = _add_adjacent_spread_features(out, config)
    out = _add_leave_one_out_features(out, config)
    out = _add_execution_edge_features(out, config)
    out = _add_probability_catalog_features(out, config)
    out = _add_driver_catalog_features(out, config)
    out = _add_quality_catalog_features(out, config)
    out = _add_horizon_catalog_features(out, config)
    return out


def _build_alpha_values(
    out: pd.DataFrame,
    config: VevAlphaConfig,
) -> dict[int, pd.Series]:
    idx = out.index
    fast_z = _s(out, "gkw_fast_z")
    fast_abs = fast_z.abs()
    fast_slope = _s(out, "gkw_fast_residual_slope")
    fast_accel = _s(out, "gkw_fast_residual_acceleration")
    fly_z = _s(out, "fly_5200_5300_5400_z")
    fly_resid_z = _s(out, "fly_residual_z")
    migration_z = _s(out, "migration_z")
    micro_z = _s(out, "core_microprice_imbalance_z")
    obi_z = _s(out, "core_order_book_imbalance_z")
    liquidity = _s(out, "liquidity_score")
    trend_z = _s(out, "mid_trend_z")
    prob_z = _s(out, "prob_curvature_z")
    spot_z = _s(out, "spot_spread_lead_signal")

    tier = _tier(fast_abs)
    reversal = (
        ((fast_z > 1.8) & (fast_slope < 0.0))
        | ((fast_z < -1.8) & (fast_slope > 0.0))
    )
    deceleration = (
        ((fast_z > 1.8) & (fast_accel < 0.0))
        | ((fast_z < -1.8) & (fast_accel > 0.0))
    )

    values: dict[int, pd.Series] = {
        1: -fast_z,
        2: (-fast_z).where(fast_abs >= 1.25, 0.0),
        3: -fast_z * tier,
        4: (-np.sign(fast_z) * fast_abs).where(reversal, 0.0),
        5: (-np.sign(fast_z) * fast_abs).where(deceleration, 0.0),
        6: -fly_z,
        7: -fly_resid_z,
        8: _s(out, "executable_fly_edge_z") * -np.sign(fly_resid_z),
        9: -_s(out, "hilbert_center_fly_z"),
        10: -_s(out, "hilbert_curvature_z"),
        11: _s(out, "fly_5100_5200_5300_slow_slope_z"),
        12: -fly_z,
        13: migration_z,
        14: -_s(out, "spread_5200_5300_z"),
        15: -_s(out, "spread_5300_5400_z"),
        16: -fly_z,
        17: _s(out, "adjacent_fallback_score"),
        18: -_s(out, "vertical_residual_z"),
        19: -_s(out, "cluster_residual_core_abs_z"),
        20: -_s(out, "leave_one_out_core_abs_z"),
        21: -_s(out, "leave_one_out_VEV_5300_z"),
        22: -_s(out, "leave_one_out_VEV_5400_z") * 0.7,
        23: -_s(out, "leave_one_out_VEV_5100_z") * 0.4,
        24: _s(out, "hilbert_level_slope_z"),
        25: _s(out, "hilbert_slope_slope_z"),
        26: -_s(out, "hilbert_curvature_z"),
        27: -_s(out, "hilbert_twist_z"),
        28: _s(out, "manifold_deviation_z"),
        29: _s(out, "projection_residual_survival_z"),
        30: trend_z.where(_bool(out, "mid_alignment"), 0.0),
        31: _s(out, "slow_factor_continuation_score"),
        32: _s(out, "slow_fast_disagreement_score"),
        33: migration_z,
        34: _s(out, "upper_middle_decay_score"),
        35: _s(out, "surface_repricing_z"),
        36: -_s(out, "vol_expansion_no_fade_score"),
        37: spot_z,
        38: -fly_resid_z,
        39: _s(out, "spot_spread_lead_lag_score"),
        40: _s(out, "spot_fly_coherence_score"),
        41: -_s(out, "velvet_anchor_residual_z"),
        42: _s(out, "prob_slope_5200_5400_z"),
        43: prob_z,
        44: _s(out, "middle_density_shift_z"),
        45: _s(out, "upper_tail_pressure_z"),
        46: _s(out, "probability_band_information_score"),
        47: _s(out, "probability_ordering_distortion_z"),
        48: _s(out, "synthetic_gap_quality_score"),
        49: _s(out, "time_value_concentration_score"),
        50: -_s(out, "wing_instability_z"),
        51: _s(out, "noarb_activity_state"),
        52: micro_z,
        53: obi_z,
        54: _s(out, "obi_non_contradiction_score"),
        55: liquidity,
        56: _s(out, "core_liquidity_support_z"),
        57: _s(out, "mark_01_22_flow_confirmation_z"),
        58: _s(out, "passive_queue_score"),
        59: _s(out, "semi_aggressive_execution_score"),
        60: _s(out, "staged_butterfly_execution_score"),
        61: _s(out, "adjacent_spread_fallback_score"),
        62: _s(out, "microstructure_horizon_score"),
        63: _s(out, "butterfly_horizon_score"),
        64: _s(out, "surface_repricing_horizon_score"),
        65: _s(out, "vol_expansion_horizon_score"),
        66: -_s(out, "cusum_regime_break_score"),
        67: _s(out, "timestamp_gap_clean_score"),
        68: -_s(out, "slow_curvature_acceleration_against_fade"),
        69: _s(out, "residual_persistence_mean_reversion_score"),
        70: _s(out, "alpha_score_composite_raw"),
        71: _s(out, "execution_score_composite_raw"),
        72: _s(out, "rank_zscore_agreement_score"),
        73: -_s(out, "vol_normalized_gkw_z"),
        74: _s(out, "residual_closure_score"),
        75: _s(out, "fill_probability_score"),
    }
    for alpha_id in _ALPHA_BY_ID:
        values.setdefault(alpha_id, pd.Series(np.nan, index=idx, dtype=float))
    return values


def _add_adjacent_spread_features(out: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    pairs = [
        ("VEV_5100", "VEV_5200"),
        ("VEV_5200", "VEV_5300"),
        ("VEV_5300", "VEV_5400"),
        ("VEV_5400", "VEV_5500"),
    ]
    for left, right in pairs:
        left_col = f"{left}_idx"
        right_col = f"{right}_idx"
        if left_col not in out.columns or right_col not in out.columns:
            continue
        suffix = f"{STRIKES[left]}_{STRIKES[right]}"
        out[f"spread_{suffix}"] = out[left_col] - out[right_col]
        out[f"spread_{suffix}_z"] = _group_z(out, f"spread_{suffix}", config)
    if "spread_5200_5300" in out.columns and "spread_5300_5400" in out.columns:
        out["vertical_residual"] = out["spread_5200_5300"] - out["spread_5300_5400"]
        out["vertical_residual_z"] = _group_z(out, "vertical_residual", config)
        bad_5400 = _spread_rank(out, "VEV_5400") > 0.8
        bad_5200 = _spread_rank(out, "VEV_5200") > 0.8
        fallback = _s(out, "spread_5200_5300_z").where(bad_5400, 0.0)
        fallback += _s(out, "spread_5300_5400_z").where(bad_5200, 0.0)
        out["adjacent_fallback_score"] = -fallback
        out["adjacent_spread_fallback_score"] = _s(out, "adjacent_fallback_score")
    return out


def _add_leave_one_out_features(out: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    idx_cols = [f"{product}_idx" for product in PRIMARY_VEVS if f"{product}_idx" in out.columns]
    if len(idx_cols) < 3:
        return out
    matrix = out[idx_cols].astype(float)
    cluster = matrix.mean(axis=1)
    for product in PRIMARY_VEVS:
        idx_col = f"{product}_idx"
        if idx_col not in out.columns:
            continue
        others = [col for col in idx_cols if col != idx_col]
        out[f"cluster_residual_{product}"] = out[idx_col] - cluster
        out[f"cluster_residual_{product}_z"] = _group_z(
            out,
            f"cluster_residual_{product}",
            config,
        )
        out[f"leave_one_out_{product}"] = out[idx_col] - out[others].mean(axis=1)
        out[f"leave_one_out_{product}_z"] = _group_z(out, f"leave_one_out_{product}", config)
    core_cluster_cols = [f"cluster_residual_{product}_z" for product in TRADE_FOCUS]
    core_loo_cols = [f"leave_one_out_{product}_z" for product in TRADE_FOCUS]
    out["cluster_residual_core_abs_z"] = out[core_cluster_cols].abs().mean(axis=1)
    out["leave_one_out_core_abs_z"] = out[core_loo_cols].abs().mean(axis=1)
    return out


def _add_execution_edge_features(out: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    required = [
        "VEV_5200_ask",
        "VEV_5400_ask",
        "VEV_5300_bid",
        "VEV_5200_bid",
        "VEV_5400_bid",
        "VEV_5300_ask",
    ]
    if all(col in out.columns for col in required):
        out["long_fly_cost"] = out["VEV_5200_ask"] + out["VEV_5400_ask"] - 2.0 * out[
            "VEV_5300_bid"
        ]
        out["short_fly_credit"] = out["VEV_5200_bid"] + out["VEV_5400_bid"] - 2.0 * out[
            "VEV_5300_ask"
        ]
        raw_edge = _s(out, "fly_residual").abs()
        spread_cost = (
            _s(out, "VEV_5200_spread")
            + 2.0 * _s(out, "VEV_5300_spread")
            + _s(out, "VEV_5400_spread")
        )
        out["executable_fly_edge"] = raw_edge - spread_cost
        out["executable_fly_edge_z"] = _group_z(out, "executable_fly_edge", config)
    out["passive_queue_score"] = _fill_probability(out)
    out["semi_aggressive_execution_score"] = (
        _s(out, "passive_queue_score") * _s(out, "executable_fly_edge_z").clip(lower=0.0)
    )
    out["staged_butterfly_execution_score"] = (
        _s(out, "executable_fly_edge_z").clip(lower=0.0)
        * _s(out, "liquidity_score").fillna(0.0)
    )
    out["fill_probability_score"] = _s(out, "passive_queue_score")
    return out


def _add_probability_catalog_features(out: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    for col in ("prob_slope_5200_5400", "middle_density_shift", "upper_tail_pressure"):
        if col in out.columns:
            out[f"{col}_z"] = _group_z(out, col, config)
    clean_cols = [
        col
        for col in (
            "clean_prob_5100_5200",
            "clean_prob_5200_5300",
            "clean_prob_5300_5400",
            "clean_prob_5400_5500",
        )
        if col in out.columns
    ]
    if clean_cols:
        diffs = out.groupby("day")[clean_cols].diff()
        same_direction = diffs.gt(0.0).all(axis=1) | diffs.lt(0.0).all(axis=1)
        out["surface_repricing"] = diffs.mean(axis=1).where(same_direction, 0.0)
        out["surface_repricing_z"] = _group_z(out, "surface_repricing", config)
        saturated = out[clean_cols].le(0.05) | out[clean_cols].ge(0.95)
        out["probability_band_information_score"] = 1.0 - saturated.mean(axis=1)
    residual_cols = [col for col in out.columns if col.startswith("residual_prob_")]
    if residual_cols:
        out["probability_ordering_distortion"] = out[residual_cols].abs().sum(axis=1)
        out["probability_ordering_distortion_z"] = _group_z(
            out,
            "probability_ordering_distortion",
            config,
        )
    return out


def _add_driver_catalog_features(out: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    if "fly_residual" in out.columns and "spot_spread_slope" in out.columns:
        fly_change = out.groupby("day")["fly_residual"].diff()
        spot_lead = out.groupby("day")["spot_spread_slope"].shift(1)
        out["spot_spread_lead_lag_score"] = _rolling_corr_by_day(
            out,
            spot_lead,
            fly_change,
            config.rolling_z_window,
        ) * _s(out, "spot_spread_lead_signal")
        out["spot_fly_coherence_score"] = out["spot_spread_lead_lag_score"].abs()
    if "mid_factor" in out.columns and f"{VELVET}_idx" in out.columns:
        out["velvet_anchor_residual"] = out["mid_factor"] - out[f"{VELVET}_idx"]
        out["velvet_anchor_residual_z"] = _group_z(out, "velvet_anchor_residual", config)
    if f"{HYDROGEL}_idx" in out.columns and f"{VELVET}_idx" in out.columns:
        out["hydrogel_velvet_ratio"] = out[f"{HYDROGEL}_idx"] / out[f"{VELVET}_idx"]
    return out


def _add_quality_catalog_features(out: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    deep_gap_cols = [
        f"{product}_synthetic_gap"
        for product in DEEP_ITM_VEVS
        if f"{product}_synthetic_gap" in out.columns
    ]
    if deep_gap_cols:
        deep_gap = out[deep_gap_cols].abs().mean(axis=1)
        out["deep_itm_synthetic_gap_quality_score"] = 1.0 / (1.0 + deep_gap)
        out["deep_itm_synthetic_gap_quality_z"] = _group_z(
            out,
            "deep_itm_synthetic_gap_quality_score",
            config,
        )
    surface_cols = [
        f"{product}_surface_residual"
        for product in TRADE_FOCUS
        if f"{product}_surface_residual" in out.columns
    ]
    if surface_cols:
        gap = out[surface_cols].abs().mean(axis=1)
        out["synthetic_gap_quality_score"] = 1.0 / (1.0 + gap)
        if "deep_itm_synthetic_gap_quality_score" in out.columns:
            out["synthetic_gap_quality_score"] = (
                out["synthetic_gap_quality_score"]
                + out["deep_itm_synthetic_gap_quality_score"]
            ) / 2.0
    elif "deep_itm_synthetic_gap_quality_score" in out.columns:
        out["synthetic_gap_quality_score"] = out["deep_itm_synthetic_gap_quality_score"]
    if surface_cols:
        wing_cols = [
            col
            for col in ("VEV_6000_surface_residual", "VEV_6500_surface_residual")
            if col in out.columns
        ]
        if wing_cols:
            out["wing_instability"] = out[wing_cols].abs().mean(axis=1)
            out["wing_instability_z"] = _group_z(out, "wing_instability", config)
        out["noarb_activity_state"] = _group_z(out, surface_cols[0], config).abs().gt(1.5).astype(
            float
        )
    if f"{VELVET}_mid" in out.columns:
        time_values = []
        for product in TRADE_FOCUS:
            mid_col = f"{product}_mid"
            if mid_col not in out.columns:
                continue
            intrinsic = (out[f"{VELVET}_mid"] - STRIKES[product]).clip(lower=0.0)
            time_values.append((out[mid_col] - intrinsic).clip(lower=0.0))
        if time_values:
            tv = pd.concat(time_values, axis=1)
            total = tv.sum(axis=1).replace(0.0, np.nan)
            out["time_value_concentration_score"] = (tv.max(axis=1) / total).fillna(0.0)
    depth_cols = [
        f"{product}_total_depth"
        for product in TRADE_FOCUS
        if f"{product}_total_depth" in out.columns
    ]
    if depth_cols:
        out["core_liquidity_support"] = out[depth_cols].mean(axis=1)
        out["core_liquidity_support_z"] = _group_z(out, "core_liquidity_support", config)
    mark_cols = [
        f"{product}_mark_01_net_flow"
        for product in TRADE_FOCUS
        if f"{product}_mark_01_net_flow" in out.columns
    ]
    mark_cols += [
        f"{product}_mark_22_net_flow"
        for product in TRADE_FOCUS
        if f"{product}_mark_22_net_flow" in out.columns
    ]
    if mark_cols:
        out["mark_01_22_flow_confirmation"] = out[mark_cols].sum(axis=1)
        out["mark_01_22_flow_confirmation_z"] = _group_z(
            out,
            "mark_01_22_flow_confirmation",
            config,
        )
    out["obi_non_contradiction_score"] = 1.0 - _s(out, "core_order_book_imbalance").abs().clip(
        upper=1.0
    )
    return out


def _add_horizon_catalog_features(out: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    out["gkw_fast_residual_slope"] = out.groupby("day")["gkw_fast_residual"].diff()
    out["gkw_fast_residual_acceleration"] = out.groupby("day")[
        "gkw_fast_residual_slope"
    ].diff()
    for col in ("hilbert_level", "hilbert_slope", "fly_5100_5200_5300"):
        if col in out.columns:
            slope_col = f"{col}_slope"
            out[slope_col] = out.groupby("day")[col].diff()
            out[f"{slope_col}_z"] = _group_z(out, slope_col, config)
    slow_direction = np.sign(_s(out, "gkw_slow_slope"))
    fast_direction = np.sign(_s(out, "gkw_fast_residual"))
    out["slow_factor_continuation_score"] = slow_direction.where(
        slow_direction == -fast_direction,
        0.0,
    ) * _s(out, "gkw_slow_slope").abs()
    out["slow_fast_disagreement_score"] = slow_direction.where(
        slow_direction == -fast_direction,
        0.0,
    )
    out["upper_middle_decay_score"] = -_s(out, "fly_5300_5400_5500_z") - _s(
        out,
        "upper_tail_pressure_z",
    )
    vol_terms = [
        _s(out, "gkw_slow_acceleration"),
        _s(out, "prob_curvature_z"),
        _s(out, f"{VELVET}_slope")
        if f"{VELVET}_slope" in out.columns
        else pd.Series(0.0, index=out.index),
    ]
    out["vol_expansion_no_fade_score"] = pd.concat(vol_terms, axis=1).abs().mean(axis=1)
    out["microstructure_horizon_score"] = (
        _s(out, "core_microprice_imbalance_z").abs()
        + _s(out, "core_order_book_imbalance_z").abs()
    ) / 2.0
    out["butterfly_horizon_score"] = _s(out, "gkw_fast_z").abs().clip(upper=5.0)
    out["surface_repricing_horizon_score"] = _s(out, "surface_repricing_z").abs()
    out["vol_expansion_horizon_score"] = _s(out, "vol_expansion_no_fade_score")
    out["cusum_regime_break_score"] = (
        _s(out, "gkw_fast_z").abs().gt(config.gkw_stop_z).astype(float)
        + _bool(out, "gkw_slow_against_trade").astype(float)
    )
    out["timestamp_gap_clean_score"] = (~_bool(out, "segment_break")).astype(float)
    out["slow_curvature_acceleration_against_fade"] = _bool(
        out,
        "gkw_slow_against_trade",
    ).astype(float)
    out["residual_persistence_mean_reversion_score"] = 1.0 - _rolling_autocorr_by_day(
        out,
        _s(out, "gkw_fast_residual"),
        config.rolling_z_window,
    ).clip(lower=-1.0, upper=1.0)
    out["alpha_score_composite_raw"] = (
        _s(out, "gkw_fast_z").abs()
        + _s(out, "fly_residual_z").abs()
        + _s(out, "prob_curvature_z").abs() * 0.5
        - _bool(out, "gkw_slow_against_trade").astype(float)
        - _bool(out, "segment_break").astype(float)
    )
    out["execution_score_composite_raw"] = (
        _s(out, "liquidity_score")
        + _s(out, "passive_queue_score")
        + _s(out, "core_microprice_imbalance_z").abs().fillna(0.0) * 0.25
        + _s(out, "core_order_book_imbalance_z").abs().fillna(0.0) * 0.25
    )
    rank = out.groupby("day")["gkw_fast_z"].rank(pct=True)
    out["rank_zscore_agreement_score"] = (
        _s(out, "gkw_fast_z").abs().gt(2.0) & ((rank > 0.95) | (rank < 0.05))
    ).astype(float)
    fast_vol = out.groupby("day")["gkw_fast_residual"].transform(
        lambda s: s.shift(1).rolling(config.rolling_z_window, min_periods=10).std(ddof=0)
    )
    out["vol_normalized_gkw_z"] = _s(out, "gkw_fast_residual") / fast_vol.replace(0.0, np.nan)
    out["residual_closure_score"] = _s(out, "gkw_pos_reversion_rate").fillna(0.0) + _s(
        out,
        "gkw_neg_reversion_rate",
    ).fillna(0.0)
    return out


def _add_category_scores(out: pd.DataFrame) -> pd.DataFrame:
    score_values: dict[str, pd.Series] = {}
    for category in ALPHA_CATEGORIES:
        cols = [
            alpha.signal_column for alpha in ALPHA_DEFINITIONS if alpha.category == category.code
        ]
        present = [col for col in cols if col in out.columns]
        if not present:
            continue
        clipped = out[present].replace([np.inf, -np.inf], np.nan).clip(-10.0, 10.0)
        score_values[f"alpha_category_{category.code}_score"] = clipped.mean(axis=1)
        score_values[f"alpha_category_{category.code}_abs_score"] = clipped.abs().mean(axis=1)
    core_cols = [
        "alpha_category_A_score",
        "alpha_category_B_score",
        "alpha_category_D_score",
        "alpha_category_E_score",
    ]
    exec_cols = ["alpha_category_J_score", "alpha_category_M_score"]
    score_frame = pd.DataFrame(score_values, index=out.index)
    score_frame["alpha_model_stack_score"] = score_frame[
        [col for col in core_cols if col in score_frame]
    ].mean(axis=1)
    score_frame["alpha_execution_stack_score"] = score_frame[
        [col for col in exec_cols if col in score_frame]
    ].mean(axis=1)
    category_score_cols = [
        f"alpha_category_{category.code}_score" for category in ALPHA_CATEGORIES
    ]
    score_frame["alpha_full_stack_score"] = score_frame[
        [col for col in category_score_cols if col in score_frame]
    ].mean(axis=1)
    return pd.concat([out, score_frame], axis=1)


def _group_z(out: pd.DataFrame, col: str, config: VevAlphaConfig) -> pd.Series:
    if col not in out.columns:
        return pd.Series(np.nan, index=out.index, dtype=float)
    return out.groupby("day")[col].transform(lambda s: _rolling_z_past(s, config.rolling_z_window))


def _rolling_z_past(series: pd.Series, window: int) -> pd.Series:
    current = pd.to_numeric(series, errors="coerce")
    past = current.shift(1)
    min_periods = max(5, window // 5)
    mean = past.rolling(window, min_periods=min_periods).mean()
    std = past.rolling(window, min_periods=min_periods).std(ddof=0)
    return (current - mean) / std.replace(0.0, np.nan)


def _rolling_corr_by_day(
    out: pd.DataFrame,
    left: pd.Series,
    right: pd.Series,
    window: int,
) -> pd.Series:
    parts = []
    frame = pd.DataFrame({"day": out["day"], "left": left, "right": right}, index=out.index)
    for _day, group in frame.groupby("day", sort=False):
        parts.append(
            group["left"].rolling(window, min_periods=max(10, window // 5)).corr(
                group["right"]
            )
        )
    return pd.concat(parts).sort_index()


def _rolling_autocorr_by_day(out: pd.DataFrame, series: pd.Series, window: int) -> pd.Series:
    return _rolling_corr_by_day(out, series, series.groupby(out["day"]).shift(1), window)


def _fill_probability(out: pd.DataFrame) -> pd.Series:
    liquidity = _s(out, "liquidity_score").fillna(0.0).clip(0.0, 1.0)
    depth_cols = [
        f"{product}_total_depth"
        for product in TRADE_FOCUS
        if f"{product}_total_depth" in out.columns
    ]
    depth_score = pd.Series(0.0, index=out.index)
    if depth_cols:
        depth = out[depth_cols].mean(axis=1)
        depth_score = (depth / depth.groupby(out["day"]).transform("max")).fillna(0.0)
    return (0.6 * liquidity + 0.4 * depth_score).clip(0.0, 1.0)


def _spread_rank(out: pd.DataFrame, product: str) -> pd.Series:
    col = f"{product}_spread"
    if col not in out.columns:
        return pd.Series(0.0, index=out.index)
    return out.groupby("day")[col].rank(pct=True).fillna(1.0)


def _tier(abs_z: pd.Series) -> pd.Series:
    tier = pd.Series(0.0, index=abs_z.index)
    tier = tier.mask(abs_z >= 1.5, 0.5)
    tier = tier.mask(abs_z >= 2.0, 1.0)
    tier = tier.mask(abs_z >= 2.5, 1.5)
    tier = tier.mask(abs_z >= 3.0, 0.75)
    return tier


def _s(out: pd.DataFrame, col: str) -> pd.Series:
    if col not in out.columns:
        return pd.Series(np.nan, index=out.index, dtype=float)
    return pd.to_numeric(out[col], errors="coerce").astype(float)


def _bool(out: pd.DataFrame, col: str) -> pd.Series:
    if col not in out.columns:
        return pd.Series(False, index=out.index)
    return out[col].fillna(False).astype(bool)


def _clean_signal(series: pd.Series | None, index: pd.Index) -> pd.Series:
    if series is None:
        return pd.Series(np.nan, index=index, dtype=float)
    clean = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return clean.reindex(index).clip(-10.0, 10.0)
