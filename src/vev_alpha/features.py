"""Leak-safe VEV ladder feature generation."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.vev_alpha.alpha_features import add_categorized_alpha_features
from src.vev_alpha.config import (
    DEEP_ITM_VEVS,
    HYDROGEL,
    PRIMARY_VEVS,
    STRIKES,
    TRADE_FOCUS,
    VELVET,
    VEV_PRODUCTS,
    VevAlphaConfig,
)
from src.vev_alpha.data import wide_quote_matrix
from src.vev_alpha.optimization import (
    clean_probability_ladder,
    fit_noarb_surface,
    minimum_variance_curvature_weights,
)


def build_feature_matrix(
    synced_quotes: pd.DataFrame,
    config: VevAlphaConfig | None = None,
    *,
    fit_surface: bool = True,
) -> pd.DataFrame:
    """Build one leak-safe feature row per day/timestamp."""
    config = config or VevAlphaConfig()
    wide = wide_quote_matrix(synced_quotes)
    if wide.empty:
        return wide
    wide = wide.sort_values(["day", "timestamp"]).reset_index(drop=True)
    out = _add_normalized_prices(wide, config)
    out = _add_spot_features(out, config)
    out = _add_deep_itm_parity_features(out, config)
    out = _add_middle_ladder_features(out, config)
    out = _add_microstructure_features(out, config)
    out = _add_hilbert_surface_factors(out, config)
    out = _add_butterflies(out, config)
    out = _add_probability_features(out, config)
    out = _add_spot_conditioned_residual(out, config)
    if fit_surface:
        out = _add_noarb_surface_features(out)
    out = _add_gkw_curvature_features(out, config)
    out = _add_hydrogel_malliavin_overlay(out, config)
    out = _add_curvature_portfolio_weights(out, config)
    out = _add_structured_manifold_features(out, config)
    out = _add_quality_score(out, config)
    out = add_categorized_alpha_features(out, config)
    return out


def rolling_z_past(series: pd.Series, window: int, min_periods: int | None = None) -> pd.Series:
    """Z-score using only observations before the current row."""
    if min_periods is None:
        min_periods = max(5, window // 5)
    past = series.shift(1)
    mean = past.rolling(window, min_periods=min_periods).mean()
    std = past.rolling(window, min_periods=min_periods).std(ddof=0)
    return (series - mean) / std.replace(0, np.nan)


def _add_normalized_prices(wide: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    out = wide.copy()
    for product in config.products:
        mid_col = f"{product}_mid"
        if mid_col not in out.columns:
            continue
        idx_parts: list[pd.Series] = []
        ret_parts: list[pd.Series] = []
        diff_parts: list[pd.Series] = []
        for _day, group in out.groupby("day", sort=False):
            mid = pd.to_numeric(group[mid_col], errors="coerce").astype(float)
            open_mid = mid.dropna().iloc[0] if mid.notna().any() else math.nan
            idx = (
                100.0 * mid / open_mid
                if math.isfinite(open_mid) and open_mid != 0
                else mid * math.nan
            )
            ret = np.log(mid / mid.shift(1)).replace([np.inf, -np.inf], np.nan)
            diff = idx.diff()
            idx_parts.append(idx)
            ret_parts.append(ret)
            diff_parts.append(diff)
        out[f"{product}_idx"] = pd.concat(idx_parts).sort_index()
        out[f"{product}_ret"] = pd.concat(ret_parts).sort_index()
        out[f"{product}_diff"] = pd.concat(diff_parts).sort_index()
    return out


def _add_spot_features(out: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    if f"{HYDROGEL}_idx" not in out.columns or f"{VELVET}_idx" not in out.columns:
        return out
    out["spot_spread"] = out[f"{HYDROGEL}_idx"] - out[f"{VELVET}_idx"]
    frames = []
    for _day, group in out.groupby("day", sort=False):
        g = group.copy()
        spread = g["spot_spread"]
        g["spot_spread_z"] = rolling_z_past(spread, config.rolling_z_window)
        short = spread.ewm(span=config.trend_short_ema, adjust=False).mean()
        long = spread.ewm(span=config.trend_long_ema, adjust=False).mean()
        g["spot_spread_slope"] = short - long
        g["spot_spread_momentum"] = g["spot_spread_slope"].diff()
        g["spot_spread_vol"] = spread.diff().rolling(
            config.rolling_z_window,
            min_periods=max(5, config.rolling_z_window // 5),
        ).std(ddof=0)
        g["spot_spread_lead_signal"] = rolling_z_past(
            g["spot_spread_slope"],
            config.rolling_z_window,
        )
        frames.append(g)
    return pd.concat(frames, ignore_index=False).sort_index()


def _add_deep_itm_parity_features(out: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    """Build Round 4 parity components for VEV_4000 and VEV_4500."""
    underlying_mid_col = f"{VELVET}_mid"
    if underlying_mid_col not in out.columns:
        return out

    gap_cols: list[str] = []
    edge_cols: list[str] = []
    underlying_mid = pd.to_numeric(out[underlying_mid_col], errors="coerce").astype(float)
    underlying_bid = pd.to_numeric(
        out.get(f"{VELVET}_bid", pd.Series(np.nan, index=out.index)),
        errors="coerce",
    ).astype(float)
    underlying_ask = pd.to_numeric(
        out.get(f"{VELVET}_ask", pd.Series(np.nan, index=out.index)),
        errors="coerce",
    ).astype(float)

    for product in DEEP_ITM_VEVS:
        mid_col = f"{product}_mid"
        if mid_col not in out.columns:
            continue
        strike = float(STRIKES[product])
        option_mid = pd.to_numeric(out[mid_col], errors="coerce").astype(float)
        intrinsic = (underlying_mid - strike).clip(lower=0.0)
        synthetic = option_mid + strike
        gap_col = f"{product}_synthetic_gap"
        time_value_col = f"{product}_time_value"

        out[f"{product}_strike"] = strike
        out[f"{product}_intrinsic"] = intrinsic
        out[f"{product}_synthetic_underlying"] = synthetic
        out[gap_col] = synthetic - underlying_mid
        out[time_value_col] = option_mid - intrinsic
        out[f"{gap_col}_z"] = out.groupby("day")[gap_col].transform(
            lambda s: rolling_z_past(s, config.rolling_z_window)
        )
        out[f"{time_value_col}_z"] = out.groupby("day")[time_value_col].transform(
            lambda s: rolling_z_past(s, config.rolling_z_window)
        )
        gap_cols.append(gap_col)

        bid_col = f"{product}_bid"
        ask_col = f"{product}_ask"
        if bid_col not in out.columns or ask_col not in out.columns:
            continue
        option_bid = pd.to_numeric(out[bid_col], errors="coerce").astype(float)
        option_ask = pd.to_numeric(out[ask_col], errors="coerce").astype(float)
        buy_edge_col = f"{product}_parity_buy_edge"
        sell_edge_col = f"{product}_parity_sell_edge"
        best_edge_col = f"{product}_parity_edge"
        out[buy_edge_col] = underlying_bid - (option_ask + strike)
        out[sell_edge_col] = (option_bid + strike) - underlying_ask
        out[best_edge_col] = out[[buy_edge_col, sell_edge_col]].max(axis=1)
        out[f"{best_edge_col}_z"] = out.groupby("day")[best_edge_col].transform(
            lambda s: rolling_z_past(s, config.rolling_z_window)
        )
        out[f"{product}_parity_direction"] = np.select(
            [
                out[buy_edge_col].gt(out[sell_edge_col]) & out[buy_edge_col].gt(0.0),
                out[sell_edge_col].gt(out[buy_edge_col]) & out[sell_edge_col].gt(0.0),
            ],
            [1, -1],
            default=0,
        )
        edge_cols.append(best_edge_col)

    if gap_cols:
        gaps = out[gap_cols].astype(float)
        out["deep_itm_synthetic_gap_mean"] = gaps.mean(axis=1)
        out["deep_itm_synthetic_gap_abs"] = gaps.abs().mean(axis=1)
        out["deep_itm_synthetic_gap_abs_z"] = out.groupby("day")[
            "deep_itm_synthetic_gap_abs"
        ].transform(lambda s: rolling_z_past(s, config.rolling_z_window))
        if len(gap_cols) >= 2:
            out["deep_itm_synthetic_gap_spread"] = gaps.iloc[:, 0] - gaps.iloc[:, 1]
            out["deep_itm_synthetic_gap_spread_z"] = out.groupby("day")[
                "deep_itm_synthetic_gap_spread"
            ].transform(lambda s: rolling_z_past(s, config.rolling_z_window))
    if edge_cols:
        out["deep_itm_parity_edge"] = out[edge_cols].astype(float).max(axis=1)
        out["deep_itm_parity_edge_z"] = out.groupby("day")["deep_itm_parity_edge"].transform(
            lambda s: rolling_z_past(s, config.rolling_z_window)
        )
    return out


def _add_middle_ladder_features(out: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    idx_cols = [f"{product}_idx" for product in TRADE_FOCUS if f"{product}_idx" in out.columns]
    if not idx_cols:
        return out
    out["mid_factor"] = out[idx_cols].mean(axis=1)
    required = ["VEV_5200_idx", "VEV_5300_idx", "VEV_5400_idx"]
    if all(col in out.columns for col in required):
        out["ladder_slope_5200_5400"] = out["VEV_5200_idx"] - out["VEV_5400_idx"]
        out["ladder_curvature_5200_5400"] = (
            out["VEV_5200_idx"] - 2.0 * out["VEV_5300_idx"] + out["VEV_5400_idx"]
        )
        out["leave_one_out_5300_residual"] = out["VEV_5300_idx"] - (
            out["VEV_5200_idx"] + out["VEV_5400_idx"]
        ) / 2.0
        out["leave_one_out_5300_residual_z"] = out.groupby("day")[
            "leave_one_out_5300_residual"
        ].transform(lambda s: rolling_z_past(s, config.rolling_z_window))
    frames = []
    for _day, group in out.groupby("day", sort=False):
        g = group.copy()
        mid_factor = g["mid_factor"]
        short = mid_factor.ewm(span=config.trend_short_ema, adjust=False).mean()
        long = mid_factor.ewm(span=config.trend_long_ema, adjust=False).mean()
        g["mid_slope"] = short - long
        g["mid_trend_z"] = rolling_z_past(g["mid_slope"], config.rolling_z_window)
        slope_signs = []
        for product in TRADE_FOCUS:
            idx_col = f"{product}_idx"
            slope_col = f"{product}_slope"
            if idx_col not in g.columns:
                continue
            g[slope_col] = g[idx_col].ewm(span=config.trend_short_ema, adjust=False).mean() - g[
                idx_col
            ].ewm(span=config.trend_long_ema, adjust=False).mean()
            slope_signs.append(np.sign(g[slope_col]))
        if slope_signs:
            sign_frame = pd.concat(slope_signs, axis=1)
            g["mid_alignment"] = sign_frame.nunique(axis=1).eq(1) & sign_frame.iloc[:, 0].ne(0)
            g["mid_alignment_sign"] = sign_frame.iloc[:, 0].where(g["mid_alignment"], 0.0)
        else:
            g["mid_alignment"] = False
            g["mid_alignment_sign"] = 0.0
        frames.append(g)
    return pd.concat(frames, ignore_index=False).sort_index()


def _add_microstructure_features(out: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    micro_cols: list[str] = []
    obi_cols: list[str] = []
    for product in TRADE_FOCUS:
        mid_col = f"{product}_mid"
        spread_col = f"{product}_spread"
        micro_col = f"{product}_microprice"
        obi_col = f"{product}_order_book_imbalance"
        if all(col in out.columns for col in (mid_col, spread_col, micro_col)):
            denom = (out[spread_col].astype(float) / 2.0).where(out[spread_col].astype(float) > 0)
            imbalance_col = f"{product}_microprice_imbalance"
            out[imbalance_col] = ((out[micro_col] - out[mid_col]) / denom).clip(-2.0, 2.0)
            micro_cols.append(imbalance_col)
        if obi_col in out.columns:
            obi_cols.append(obi_col)

    if micro_cols:
        out["core_microprice_imbalance"] = out[micro_cols].mean(axis=1)
        out["core_microprice_imbalance_z"] = out.groupby("day")[
            "core_microprice_imbalance"
        ].transform(lambda s: rolling_z_past(s, config.rolling_z_window))
    else:
        out["core_microprice_imbalance"] = math.nan
        out["core_microprice_imbalance_z"] = math.nan

    if obi_cols:
        out["core_order_book_imbalance"] = out[obi_cols].mean(axis=1)
        out["core_order_book_imbalance_z"] = out.groupby("day")[
            "core_order_book_imbalance"
        ].transform(lambda s: rolling_z_past(s, config.rolling_z_window))
    else:
        out["core_order_book_imbalance"] = math.nan
        out["core_order_book_imbalance_z"] = math.nan
    return out


def _add_hilbert_surface_factors(out: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    """Project the primary VEV ladder into a weighted strike-space basis."""
    products = list(PRIMARY_VEVS)
    idx_cols = [f"{product}_idx" for product in products]
    if not all(col in out.columns for col in idx_cols):
        return out

    factor_names = [
        "level",
        "slope",
        "curvature",
        "center_fly",
        "twist",
    ]
    seeds = [
        np.array([1.0, 1.0, 1.0, 1.0, 1.0]),
        np.array([-2.0, -1.0, 0.0, 1.0, 2.0]),
        np.array([2.0, -1.0, -2.0, -1.0, 2.0]),
        np.array([0.0, 1.0, -2.0, 1.0, 0.0]),
        np.array([-1.0, 2.0, 0.0, -2.0, 1.0]),
    ]

    records: dict[str, list[float]] = {f"hilbert_{name}": [] for name in factor_names}
    for _, row in out.iterrows():
        prices = np.asarray([_finite_number(row.get(col)) for col in idx_cols], dtype=float)
        if not np.isfinite(prices).all():
            for name in factor_names:
                records[f"hilbert_{name}"].append(math.nan)
            continue
        quote_weights = _hilbert_quote_weights(row, products)
        basis = _weighted_orthonormal_basis(seeds, quote_weights)
        coefficients = [math.nan] * len(factor_names)
        for idx, vector in enumerate(basis[: len(factor_names)]):
            coefficients[idx] = float(_weighted_inner(prices, vector, quote_weights))
        for name, value in zip(factor_names, coefficients):
            records[f"hilbert_{name}"].append(value)

    for col, values in records.items():
        out[col] = values
        out[f"{col}_z"] = out.groupby("day")[col].transform(
            lambda s: rolling_z_past(s, config.rolling_z_window)
        )
    out["hilbert_raw_center_fly"] = (
        out["VEV_5200_idx"] - 2.0 * out["VEV_5300_idx"] + out["VEV_5400_idx"]
    )
    return out


def _add_butterflies(out: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    triples = [
        ("VEV_5100", "VEV_5200", "VEV_5300"),
        ("VEV_5200", "VEV_5300", "VEV_5400"),
        ("VEV_5300", "VEV_5400", "VEV_5500"),
    ]
    for left, mid, right in triples:
        cols = [f"{product}_idx" for product in (left, mid, right)]
        if not all(col in out.columns for col in cols):
            continue
        suffix = f"{STRIKES[left]}_{STRIKES[mid]}_{STRIKES[right]}"
        out[f"fly_{suffix}"] = out[cols[0]] - 2.0 * out[cols[1]] + out[cols[2]]
        out[f"fly_{suffix}_z"] = out.groupby("day")[f"fly_{suffix}"].transform(
            lambda s: rolling_z_past(s, config.rolling_z_window)
        )
    if "fly_5100_5200_5300" in out.columns and "fly_5300_5400_5500" in out.columns:
        out["migration_down"] = out["fly_5100_5200_5300"] - out["fly_5300_5400_5500"]
        out["migration_up"] = -out["migration_down"]
        out["migration_z"] = out.groupby("day")["migration_down"].transform(
            lambda s: rolling_z_past(s, config.rolling_z_window)
        )
    return out


def _add_probability_features(out: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    prob_cols = []
    for low, high in zip(VEV_PRODUCTS[:-1], VEV_PRODUCTS[1:]):
        low_col = f"{low}_mid"
        high_col = f"{high}_mid"
        if low_col not in out.columns or high_col not in out.columns:
            continue
        k_low = STRIKES[low]
        k_high = STRIKES[high]
        col = f"prob_{k_low}_{k_high}"
        out[col] = ((out[low_col] - out[high_col]) / float(k_high - k_low)).clip(0.0, 1.0)
        prob_cols.append(col)

    clean_rows: list[np.ndarray] = []
    residual_rows: list[np.ndarray] = []
    for row in out[prob_cols].itertuples(index=False) if prob_cols else []:
        clean, residuals, _curvature = clean_probability_ladder(row)
        clean_rows.append(clean)
        residual_rows.append(residuals)
    for idx, col in enumerate(prob_cols):
        if clean_rows:
            out[f"clean_{col}"] = [row[idx] for row in clean_rows]
            out[f"residual_{col}"] = [row[idx] for row in residual_rows]

    def has(name: str) -> bool:
        return name in out.columns

    if has("clean_prob_5200_5300") and has("clean_prob_5300_5400"):
        out["prob_slope_5200_5400"] = out["clean_prob_5200_5300"] - out["clean_prob_5300_5400"]
    if has("clean_prob_5100_5200") and has("clean_prob_5200_5300") and has("clean_prob_5300_5400"):
        out["prob_curvature_5100_5400"] = (
            out["clean_prob_5100_5200"]
            - 2.0 * out["clean_prob_5200_5300"]
            + out["clean_prob_5300_5400"]
        )
        out["middle_density_shift"] = (
            out["clean_prob_5100_5200"]
            - 2.0 * out["clean_prob_5200_5300"]
            + out["clean_prob_5300_5400"]
        )
        out["prob_curvature_z"] = out.groupby("day")["prob_curvature_5100_5400"].transform(
            lambda s: rolling_z_past(s, config.rolling_z_window)
        )
    tail_cols = [
        col
        for col in ("clean_prob_5300_5400", "clean_prob_5400_5500")
        if col in out.columns
    ]
    if tail_cols:
        out["upper_tail_pressure"] = out[tail_cols].sum(axis=1)
    return out


def _add_spot_conditioned_residual(out: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    required = ["fly_5200_5300_5400", "spot_spread", "mid_factor"]
    if not all(col in out.columns for col in required):
        return out
    frames = []
    for _day, group in out.groupby("day", sort=False):
        g = group.copy()
        residuals, fitted = _rolling_ols_residual(
            g["fly_5200_5300_5400"],
            g[["spot_spread", "mid_factor"]],
            window=config.residual_window,
            min_periods=config.residual_min_periods,
        )
        g["fly_fitted"] = fitted
        g["fly_residual"] = residuals
        g["fly_residual_z"] = rolling_z_past(g["fly_residual"], config.rolling_z_window)
        g["butterfly_alpha"] = -g["fly_residual_z"]
        frames.append(g)
    return pd.concat(frames, ignore_index=False).sort_index()


def _add_noarb_surface_features(out: pd.DataFrame) -> pd.DataFrame:
    products = [product for product in VEV_PRODUCTS if f"{product}_mid" in out.columns]
    strikes = [STRIKES[product] for product in products]
    clean_by_product = {product: [] for product in products}
    residual_by_product = {product: [] for product in products}
    curvature_core: list[float] = []
    for row in out.itertuples(index=False):
        mids = [getattr(row, f"{product}_mid", math.nan) for product in products]
        surface = fit_noarb_surface(strikes, mids)
        clean_lookup = {int(k): v for k, v in zip(surface.strikes, surface.clean_calls)}
        residual_lookup = {int(k): v for k, v in zip(surface.strikes, surface.residuals)}
        curvature_lookup = {int(k): v for k, v in zip(surface.strikes, surface.curvature)}
        for product in products:
            strike = STRIKES[product]
            clean_by_product[product].append(clean_lookup.get(strike, math.nan))
            residual_by_product[product].append(residual_lookup.get(strike, math.nan))
        curvature_core.append(curvature_lookup.get(5300, math.nan))
    for product in products:
        out[f"{product}_clean_surface"] = clean_by_product[product]
        out[f"{product}_surface_residual"] = residual_by_product[product]
    out["surface_curvature_5300"] = curvature_core
    out["surface_curvature_5300_z"] = out.groupby("day")["surface_curvature_5300"].transform(
        lambda s: rolling_z_past(s, 100)
    )
    return out


def _add_gkw_curvature_features(out: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    """Build the GKW-style fast curvature residual from the Hilbert surface."""
    target_col = "hilbert_center_fly" if "hilbert_center_fly" in out.columns else ""
    if not target_col and "fly_5200_5300_5400" in out.columns:
        target_col = "fly_5200_5300_5400"
    if not target_col:
        return out
    driver_cols = [
        col
        for col in (
            f"{VELVET}_idx",
            f"{HYDROGEL}_idx",
            "spot_spread",
            "hilbert_level",
            "hilbert_slope",
            "prob_curvature_5100_5400",
        )
        if col in out.columns
    ]
    if len(driver_cols) < 2:
        return out

    frames = []
    for _day, group in out.groupby("day", sort=False):
        g = group.copy()
        residuals, fitted = _rolling_multitarget_residual(
            g[[target_col]],
            g[driver_cols],
            window=config.gkw_window,
            min_periods=config.gkw_min_periods,
            ridge=config.manifold_ridge,
        )
        g["gkw_curvature_target"] = g[target_col]
        g["gkw_curvature_fitted"] = fitted[target_col]
        g["gkw_curvature_residual"] = residuals[target_col]
        g["gkw_slow_residual"] = (
            g["gkw_curvature_residual"]
            .ewm(span=config.gkw_slow_ema, adjust=False, min_periods=1)
            .mean()
        )
        g["gkw_fast_residual"] = g["gkw_curvature_residual"] - g["gkw_slow_residual"]
        g["gkw_fast_z"] = rolling_z_past(
            g["gkw_fast_residual"],
            config.gkw_fast_z_window,
        )
        g["gkw_slow_slope"] = g["gkw_slow_residual"].diff()
        g["gkw_slow_acceleration"] = g["gkw_slow_slope"].diff()
        g = _add_gkw_martingale_columns(g, config)
        frames.append(g)
    return pd.concat(frames, ignore_index=False).sort_index()


def _add_hydrogel_malliavin_overlay(out: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    """Attach causal Hydrogel shock support features for the GKW curvature fade."""
    required = [f"{HYDROGEL}_mid", "gkw_fast_residual", "gkw_fast_z"]
    if not all(col in out.columns for col in required):
        return out

    frames = []
    horizons = tuple(max(1, int(h)) for h in config.hydrogel_beta_horizons)
    primary_horizon = max(1, int(config.hydrogel_primary_horizon))
    beta_window = max(10, int(config.hydrogel_beta_window))
    beta_min_periods = max(3, int(config.hydrogel_beta_min_periods))
    shock_window = max(10, int(config.hydrogel_shock_window))

    for _day, group in out.groupby("day", sort=False):
        g = group.copy()
        h_mid = pd.to_numeric(g[f"{HYDROGEL}_mid"], errors="coerce").astype(float)
        h_diff = h_mid.diff()
        h_innovation = rolling_z_past(h_diff, shock_window).clip(-4.0, 4.0)

        spread_col = f"{HYDROGEL}_spread"
        micro_col = f"{HYDROGEL}_microprice"
        obi_col = f"{HYDROGEL}_order_book_imbalance"
        quality_col = f"{HYDROGEL}_quality_pass"

        spread = (
            pd.to_numeric(g[spread_col], errors="coerce").astype(float)
            if spread_col in g.columns
            else pd.Series(np.nan, index=g.index)
        )
        if micro_col in g.columns:
            micro = pd.to_numeric(g[micro_col], errors="coerce").astype(float)
            micro_gap = ((micro - h_mid) / spread.replace(0.0, np.nan)).clip(-2.0, 2.0)
        else:
            micro_gap = pd.Series(0.0, index=g.index)
        obi = (
            pd.to_numeric(g[obi_col], errors="coerce").astype(float)
            if obi_col in g.columns
            else pd.Series(0.0, index=g.index)
        )
        quality = (
            g[quality_col].fillna(False).astype(bool)
            if quality_col in g.columns
            else pd.Series(True, index=g.index)
        )

        g["hydrogel_innovation"] = h_innovation
        g["hydrogel_micro_gap"] = micro_gap
        g["hydrogel_shock_score"] = (
            0.55 * h_innovation.fillna(0.0)
            + 0.30 * (10.0 * obi.fillna(0.0)).clip(-4.0, 4.0)
            + 0.15 * (10.0 * micro_gap.fillna(0.0)).clip(-4.0, 4.0)
        )
        spread_cap = (
            spread.shift(1)
            .rolling(beta_window, min_periods=min(beta_min_periods, beta_window))
            .quantile(0.90)
        )
        spread_cap = spread_cap.combine_first(spread.shift(1).expanding(min_periods=1).quantile(0.90))
        g["hydrogel_filter_pass"] = (
            quality
            & spread.le(spread_cap.fillna(np.inf))
            & g["hydrogel_shock_score"].abs().ge(1.0)
            & h_innovation.abs().lt(3.0)
        )

        z = pd.to_numeric(g["gkw_fast_z"], errors="coerce").astype(float)
        g["gkw_z_bucket"] = z.map(_gkw_z_bucket_label)
        fade_direction = -np.sign(z)
        g["hydro_fade_direction"] = fade_direction

        for horizon in horizons:
            closure_from_origin = (
                pd.to_numeric(g["gkw_fast_residual"], errors="coerce").astype(float)
                - pd.to_numeric(g["gkw_fast_residual"], errors="coerce").astype(float).shift(horizon)
            )
            origin_shock = g["hydrogel_shock_score"].shift(horizon)
            origin_bucket = g["gkw_z_bucket"].shift(horizon)
            beta = _causal_rolling_beta(origin_shock, closure_from_origin, beta_window, beta_min_periods)
            for bucket in ("z < -2", "-2 <= z < -1.25", "abs(z) <= 1.25", "1.25 < z <= 2", "z > 2"):
                bucket_beta = _causal_rolling_beta(
                    origin_shock.where(origin_bucket.eq(bucket)),
                    closure_from_origin.where(origin_bucket.eq(bucket)),
                    beta_window,
                    beta_min_periods,
                )
                beta = bucket_beta.where(g["gkw_z_bucket"].eq(bucket), beta)

            beta_col = f"hydrogel_malliavin_beta_{horizon}"
            pressure_col = f"hydrogel_malliavin_pressure_{horizon}"
            support_col = f"hydro_fade_support_h{horizon}"
            g[beta_col] = beta
            g[pressure_col] = g["hydrogel_shock_score"] * beta
            g[support_col] = fade_direction * g[pressure_col]

        support_col = f"hydro_fade_support_h{primary_horizon}"
        if support_col in g.columns:
            relevant_abs_support = g[support_col].abs().where(
                g["hydrogel_filter_pass"] & z.abs().ge(config.hydrogel_probe_entry_z)
            )
            support_threshold = (
                relevant_abs_support.shift(1)
                .rolling(beta_window, min_periods=min(beta_min_periods, beta_window))
                .quantile(float(config.hydrogel_support_quantile))
            )
            support_threshold = support_threshold.combine_first(
                relevant_abs_support.shift(1).expanding(min_periods=1).quantile(
                    float(config.hydrogel_support_quantile)
                )
            )
            strong_threshold = (
                relevant_abs_support.shift(1)
                .rolling(beta_window, min_periods=min(beta_min_periods, beta_window))
                .quantile(float(config.hydrogel_strong_quantile))
            )
            strong_threshold = strong_threshold.combine_first(
                relevant_abs_support.shift(1).expanding(min_periods=1).quantile(
                    float(config.hydrogel_strong_quantile)
                )
            )
            g["hydro_support_threshold"] = support_threshold
            g["hydro_strong_threshold"] = strong_threshold
            g["hydro_fade_support_state"] = np.select(
                [
                    g[support_col].gt(support_threshold),
                    g[support_col].lt(-support_threshold),
                ],
                ["supports_fade", "warns_continuation"],
                default="neutral",
            )
            g["hydro_gkw_rule_tier"] = np.select(
                [
                    z.abs().gt(config.hydrogel_aggressive_entry_z)
                    & g[support_col].gt(strong_threshold),
                    z.abs().gt(config.hydrogel_normal_entry_z)
                    & g[support_col].gt(support_threshold),
                    z.abs().gt(config.hydrogel_probe_entry_z)
                    & g[support_col].gt(support_threshold),
                    z.abs().gt(config.gkw_entry_z)
                    & g[support_col].lt(-support_threshold),
                ],
                [
                    "high_conviction_fade",
                    "normal_fade",
                    "passive_probe",
                    "continuation_warning",
                ],
                default="neutral",
            )
        frames.append(g)
    return pd.concat(frames, ignore_index=False).sort_index()


def _add_curvature_portfolio_weights(out: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    """Attach leak-safe optimized curvature weights for the primary VEV ladder."""
    products = list(PRIMARY_VEVS)
    diff_cols = [f"{product}_diff" for product in products]
    if not all(col in out.columns for col in diff_cols):
        return out

    curvature = np.array([0.0, 1.0, -2.0, 1.0, 0.0], dtype=float)
    slope = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=float)
    fallback = curvature / float(curvature @ curvature)
    weight_cols = [f"opt_weight_{product}" for product in products]

    frames = []
    for _day, group in out.groupby("day", sort=False):
        g = group.copy()
        values = g[diff_cols].astype(float).to_numpy()
        spot_values = (
            g[f"{VELVET}_diff"].astype(float).to_numpy()
            if f"{VELVET}_diff" in g.columns
            else None
        )
        weights = np.tile(fallback, (len(g), 1))
        for idx in range(len(g)):
            start = max(0, idx - config.curvature_weight_window)
            train = values[start:idx]
            valid = np.isfinite(train).all(axis=1)
            if valid.sum() < config.curvature_weight_min_periods:
                continue
            train_valid = train[valid]
            covariance = np.cov(train_valid.T, ddof=0)
            beta_spot = None
            if spot_values is not None:
                spot_train = spot_values[start:idx]
                beta_valid = valid & np.isfinite(spot_train)
                if beta_valid.sum() >= config.curvature_weight_min_periods:
                    spot_slice = spot_train[beta_valid]
                    spot_var = float(np.var(spot_slice))
                    if math.isfinite(spot_var) and spot_var > 1e-12:
                        centered_spot = spot_slice - float(np.mean(spot_slice))
                        centered_ladder = train[beta_valid] - np.mean(train[beta_valid], axis=0)
                        beta_spot = (centered_ladder * centered_spot[:, None]).mean(axis=0)
                        beta_spot = beta_spot / spot_var
            weights[idx, :] = minimum_variance_curvature_weights(
                covariance,
                beta_spot=beta_spot,
                beta_surface=slope,
                curvature=curvature,
                leverage_limit=config.curvature_leverage_limit,
            )
        for col_idx, col in enumerate(weight_cols):
            g[col] = weights[:, col_idx]
        frames.append(g)
    return pd.concat(frames, ignore_index=False).sort_index()


def _add_structured_manifold_features(out: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    """Measure leak-safe residuals from the normal VEV/spot/probability manifold."""
    target_cols = [
        col
        for col in (
            "fly_5200_5300_5400",
            "migration_down",
            "prob_curvature_5100_5400",
            "surface_curvature_5300",
        )
        if col in out.columns
    ]
    driver_cols = [
        col
        for col in (
            "mid_factor",
            "ladder_slope_5200_5400",
            "spot_spread",
            "spot_spread_slope",
            "core_microprice_imbalance",
            "core_order_book_imbalance",
        )
        if col in out.columns
    ]
    if not target_cols or len(driver_cols) < 2:
        return out

    frames = []
    for _day, group in out.groupby("day", sort=False):
        g = group.copy()
        residuals, fitted = _rolling_multitarget_residual(
            g[target_cols],
            g[driver_cols],
            window=config.manifold_window,
            min_periods=config.manifold_min_periods,
            ridge=config.manifold_ridge,
        )
        component_z_cols: list[str] = []
        square_terms: list[pd.Series] = []
        weight_terms: list[pd.Series] = []
        for col in target_cols:
            residual_col = f"manifold_{col}_residual"
            fitted_col = f"manifold_{col}_fitted"
            z_col = f"{residual_col}_z"
            g[residual_col] = residuals[col]
            g[fitted_col] = fitted[col]
            g[z_col] = rolling_z_past(g[residual_col], config.rolling_z_window)
            component_z_cols.append(z_col)
            weight = float(config.manifold_target_weights.get(col, 1.0))
            square_terms.append(g[z_col].pow(2.0) * weight)
            weight_terms.append(g[z_col].notna().astype(float) * weight)

        square_sum = pd.concat(square_terms, axis=1).sum(axis=1, min_count=1)
        weight_sum = pd.concat(weight_terms, axis=1).sum(axis=1).replace(0.0, np.nan)
        g["manifold_deviation"] = np.sqrt(square_sum / weight_sum)
        g["manifold_deviation_z"] = rolling_z_past(
            g["manifold_deviation"],
            config.rolling_z_window,
        )
        g["manifold_deviation_slope"] = g["manifold_deviation"].diff()
        g["manifold_persistence_5"] = (
            g["manifold_deviation_z"]
            .gt(config.manifold_entry_z)
            .rolling(5, min_periods=1)
            .sum()
        )
        slow_break = pd.Series(False, index=g.index)
        if "mid_trend_z" in g.columns:
            slow_break |= g["mid_trend_z"].abs().gt(config.trend_entry_z)
        if "spot_spread_lead_signal" in g.columns:
            slow_break |= g["spot_spread_lead_signal"].abs().gt(config.manifold_component_entry_z)
        g["manifold_regime_transition"] = (
            g["manifold_deviation_z"].gt(config.manifold_entry_z)
            & g["manifold_persistence_5"].ge(3.0)
            & slow_break
        )
        g["manifold_elastic_deviation"] = (
            g["manifold_deviation_z"].gt(config.manifold_entry_z)
            & ~g["manifold_regime_transition"]
        )
        component_abs = g[component_z_cols].abs()
        dominant = pd.Series(pd.NA, index=g.index, dtype="object")
        has_component = component_abs.notna().any(axis=1)
        dominant.loc[has_component] = (
            component_abs.loc[has_component]
            .idxmax(axis=1)
            .str.replace(r"^manifold_", "", regex=True)
            .str.replace(r"_residual_z$", "", regex=True)
        )
        g["manifold_dominant_component"] = dominant
        g["manifold_dominant_abs_z"] = component_abs.max(axis=1)

        if "manifold_fly_5200_5300_5400_residual_z" in g.columns:
            g["manifold_curvature_residual_z"] = g[
                "manifold_fly_5200_5300_5400_residual_z"
            ]
        if "manifold_prob_curvature_5100_5400_residual_z" in g.columns:
            g["manifold_probability_residual_z"] = g[
                "manifold_prob_curvature_5100_5400_residual_z"
            ]
        if "manifold_migration_down_residual_z" in g.columns:
            g["manifold_migration_residual_z"] = g["manifold_migration_down_residual_z"]
        frames.append(g)
    return pd.concat(frames, ignore_index=False).sort_index()


def _add_quality_score(out: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    quality_cols = [
        f"{product}_quality_pass"
        for product in PRIMARY_VEVS
        if f"{product}_quality_pass" in out.columns
    ]
    if quality_cols:
        out["quality_score"] = out[quality_cols].astype(float).mean(axis=1)
        core_cols = [
            f"{product}_quality_pass"
            for product in TRADE_FOCUS
            if f"{product}_quality_pass" in out.columns
        ]
        out["core_quality_pass"] = out[core_cols].all(axis=1) if core_cols else False
    else:
        out["quality_score"] = 0.0
        out["core_quality_pass"] = False
    spread_cols = [
        f"{product}_spread"
        for product in TRADE_FOCUS
        if f"{product}_spread" in out.columns
    ]
    if spread_cols:
        spread_rank = out.groupby("day")[spread_cols].transform(lambda s: s.rank(pct=True))
        out["liquidity_score"] = 1.0 - spread_rank.mean(axis=1).clip(0.0, 1.0)
    else:
        out["liquidity_score"] = 0.0
    return out


def _add_gkw_martingale_columns(g: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    horizon = max(1, int(config.gkw_martingale_horizon))
    window = max(2, int(config.gkw_martingale_window))
    min_periods = max(1, min(10, window // 4))
    z = g["gkw_fast_z"].astype(float)
    fast = g["gkw_fast_residual"].astype(float)
    past_z = z.shift(horizon)
    realized_change = fast - fast.shift(horizon)

    pos_mask = past_z.gt(config.gkw_entry_z) & realized_change.notna()
    neg_mask = past_z.lt(-config.gkw_entry_z) & realized_change.notna()
    pos_count = pos_mask.astype(float).rolling(window, min_periods=min_periods).sum()
    neg_count = neg_mask.astype(float).rolling(window, min_periods=min_periods).sum()
    pos_success = (pos_mask & realized_change.lt(0.0)).astype(float).rolling(
        window,
        min_periods=min_periods,
    ).sum()
    neg_success = (neg_mask & realized_change.gt(0.0)).astype(float).rolling(
        window,
        min_periods=min_periods,
    ).sum()
    g["gkw_pos_reversion_rate"] = pos_success / pos_count.replace(0.0, np.nan)
    g["gkw_neg_reversion_rate"] = neg_success / neg_count.replace(0.0, np.nan)
    g["gkw_pos_mean_change"] = realized_change.where(pos_mask).rolling(
        window,
        min_periods=min_periods,
    ).mean()
    g["gkw_neg_mean_change"] = realized_change.where(neg_mask).rolling(
        window,
        min_periods=min_periods,
    ).mean()

    direction = pd.Series(0, index=g.index, dtype=int)
    direction = direction.where(~z.gt(config.gkw_entry_z), 1)
    direction = direction.where(~z.lt(-config.gkw_entry_z), -1)
    g["gkw_trade_direction"] = direction
    positive_pass = (
        direction.eq(1)
        & g["gkw_pos_reversion_rate"].ge(config.gkw_min_reversion_rate)
        & g["gkw_pos_mean_change"].lt(0.0)
    )
    negative_pass = (
        direction.eq(-1)
        & g["gkw_neg_reversion_rate"].ge(config.gkw_min_reversion_rate)
        & g["gkw_neg_mean_change"].gt(0.0)
    )
    g["gkw_martingale_pass"] = positive_pass | negative_pass

    g["gkw_slow_against_trade"] = (
        direction.eq(1)
        & g["gkw_slow_slope"].gt(0.0)
        & g["gkw_slow_acceleration"].gt(0.0)
    ) | (
        direction.eq(-1)
        & g["gkw_slow_slope"].lt(0.0)
        & g["gkw_slow_acceleration"].lt(0.0)
    )
    g["gkw_extreme_dislocation"] = z.abs().ge(config.gkw_extreme_entry_z)
    g["gkw_entry_permission"] = g["gkw_martingale_pass"] | g["gkw_extreme_dislocation"]
    g["gkw_regime_gate"] = (
        direction.ne(0) & g["gkw_entry_permission"] & ~g["gkw_slow_against_trade"]
    )
    g["gkw_execution_gate"] = _gkw_execution_gate(g, direction)
    return g


def _gkw_execution_gate(g: pd.DataFrame, direction: pd.Series) -> pd.Series:
    confirm_cols = [
        col
        for col in (
            "VEV_5300_microprice_imbalance",
            "VEV_5300_order_book_imbalance",
            "core_microprice_imbalance",
            "core_order_book_imbalance",
        )
        if col in g.columns
    ]
    if not confirm_cols:
        return direction.eq(0)
    votes = pd.DataFrame(
        {
            col: g[col].map(lambda value: _direction_from_value(value, 0.05))
            for col in confirm_cols
        },
        index=g.index,
    )
    positive_confirm = votes.eq(1).any(axis=1)
    negative_confirm = votes.eq(-1).any(axis=1)
    return direction.eq(0) | (direction.eq(1) & positive_confirm) | (
        direction.eq(-1) & negative_confirm
    )


def _gkw_z_bucket_label(value: object) -> str:
    number = _finite_number(value)
    if not math.isfinite(number):
        return "missing"
    if number < -2.0:
        return "z < -2"
    if number < -1.25:
        return "-2 <= z < -1.25"
    if number <= 1.25:
        return "abs(z) <= 1.25"
    if number <= 2.0:
        return "1.25 < z <= 2"
    return "z > 2"


def _causal_rolling_beta(
    x: pd.Series,
    y: pd.Series,
    window: int,
    min_periods: int,
) -> pd.Series:
    """Rolling beta of y on x using only completed observations before each row."""
    x = pd.to_numeric(x, errors="coerce").astype(float)
    y = pd.to_numeric(y, errors="coerce").astype(float)
    valid = x.notna() & y.notna()
    x_valid = x.where(valid)
    y_valid = y.where(valid)
    count = valid.astype(float).rolling(window, min_periods=min_periods).sum().shift(1)
    sum_x = x_valid.rolling(window, min_periods=min_periods).sum().shift(1)
    sum_y = y_valid.rolling(window, min_periods=min_periods).sum().shift(1)
    sum_xx = x_valid.pow(2.0).rolling(window, min_periods=min_periods).sum().shift(1)
    sum_xy = (x_valid * y_valid).rolling(window, min_periods=min_periods).sum().shift(1)
    mean_x = sum_x / count.replace(0.0, np.nan)
    mean_y = sum_y / count.replace(0.0, np.nan)
    var_x = (sum_xx / count.replace(0.0, np.nan)) - mean_x.pow(2.0)
    cov_xy = (sum_xy / count.replace(0.0, np.nan)) - mean_x * mean_y
    beta = cov_xy / var_x.where(var_x > 1e-12)
    return beta.replace([np.inf, -np.inf], np.nan)


def _hilbert_quote_weights(row: pd.Series, products: list[str]) -> np.ndarray:
    weights: list[float] = []
    for product in products:
        spread = _finite_number(row.get(f"{product}_spread"))
        bid_depth = _finite_number(row.get(f"{product}_bid_depth"))
        ask_depth = _finite_number(row.get(f"{product}_ask_depth"))
        depth = max(0.0, bid_depth) + max(0.0, ask_depth)
        if not math.isfinite(spread) or spread <= 0.0:
            spread = 1.0
        weight = math.sqrt(depth) / spread if depth > 0.0 else 1.0 / spread
        weights.append(weight if math.isfinite(weight) and weight > 0.0 else 1.0)
    arr = np.asarray(weights, dtype=float)
    mean = float(np.mean(arr))
    return arr / mean if math.isfinite(mean) and mean > 0.0 else np.ones(len(products))


def _weighted_orthonormal_basis(seeds: list[np.ndarray], weights: np.ndarray) -> list[np.ndarray]:
    basis: list[np.ndarray] = []
    for seed in seeds:
        vector = np.asarray(seed, dtype=float).copy()
        for existing in basis:
            vector = vector - _weighted_inner(vector, existing, weights) * existing
        norm = math.sqrt(max(_weighted_inner(vector, vector, weights), 0.0))
        if math.isfinite(norm) and norm > 1e-12:
            basis.append(vector / norm)
    return basis


def _weighted_inner(left: np.ndarray, right: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(weights * left * right))


def _finite_number(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def _direction_from_value(value: object, threshold: float) -> int:
    number = _finite_number(value)
    if not math.isfinite(number) or abs(number) <= threshold:
        return 0
    return 1 if number > 0 else -1


def _rolling_ols_residual(
    y: pd.Series,
    x: pd.DataFrame,
    *,
    window: int,
    min_periods: int,
) -> tuple[pd.Series, pd.Series]:
    residual = pd.Series(np.nan, index=y.index)
    fitted = pd.Series(np.nan, index=y.index)
    y_arr = y.astype(float).to_numpy()
    x_arr = x.astype(float).to_numpy()
    for idx in range(len(y_arr)):
        start = max(0, idx - window)
        train_y = y_arr[start:idx]
        train_x = x_arr[start:idx]
        valid = np.isfinite(train_y) & np.isfinite(train_x).all(axis=1)
        if (
            valid.sum() < min_periods
            or not np.isfinite(y_arr[idx])
            or not np.isfinite(x_arr[idx]).all()
        ):
            continue
        design = np.column_stack([np.ones(valid.sum()), train_x[valid]])
        try:
            coef, *_ = np.linalg.lstsq(design, train_y[valid], rcond=None)
        except np.linalg.LinAlgError:
            continue
        current_x = np.array([1.0, *x_arr[idx]], dtype=float)
        fit = float(current_x @ coef)
        fitted.iloc[idx] = fit
        residual.iloc[idx] = float(y_arr[idx] - fit)
    return residual, fitted


def _rolling_multitarget_residual(
    y: pd.DataFrame,
    x: pd.DataFrame,
    *,
    window: int,
    min_periods: int,
    ridge: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    residual = pd.DataFrame(np.nan, index=y.index, columns=y.columns, dtype=float)
    fitted = pd.DataFrame(np.nan, index=y.index, columns=y.columns, dtype=float)
    y_arr = y.astype(float).to_numpy()
    x_arr = x.astype(float).to_numpy()
    for idx in range(len(y_arr)):
        start = max(0, idx - window)
        train_y = y_arr[start:idx]
        train_x = x_arr[start:idx]
        valid = np.isfinite(train_y).all(axis=1) & np.isfinite(train_x).all(axis=1)
        if (
            valid.sum() < min_periods
            or not np.isfinite(y_arr[idx]).all()
            or not np.isfinite(x_arr[idx]).all()
        ):
            continue
        valid_x = train_x[valid]
        valid_y = train_y[valid]
        x_mean = valid_x.mean(axis=0)
        x_std = valid_x.std(axis=0)
        y_mean = valid_y.mean(axis=0)
        y_std = valid_y.std(axis=0)
        usable_x = np.isfinite(x_mean) & np.isfinite(x_std) & (x_std > 1e-12)
        usable_y = np.isfinite(y_mean) & np.isfinite(y_std) & (y_std > 1e-12)
        if not usable_x.any():
            continue
        x_scaled = (valid_x[:, usable_x] - x_mean[usable_x]) / x_std[usable_x]
        y_scaled = np.zeros_like(valid_y)
        y_scaled[:, usable_y] = (valid_y[:, usable_y] - y_mean[usable_y]) / y_std[usable_y]
        design = np.column_stack([np.ones(valid.sum()), x_scaled])
        if not (np.isfinite(design).all() and np.isfinite(y_scaled).all()):
            continue
        try:
            coef, *_ = np.linalg.lstsq(design, y_scaled, rcond=None)
        except np.linalg.LinAlgError:
            continue
        current_scaled = (x_arr[idx, usable_x] - x_mean[usable_x]) / x_std[usable_x]
        current_x = np.array([1.0, *current_scaled], dtype=float)
        fit_scaled = current_x @ coef
        fit = fit_scaled.copy()
        fit[usable_y] = fit_scaled[usable_y] * y_std[usable_y] + y_mean[usable_y]
        fit[~usable_y] = y_mean[~usable_y]
        fitted.iloc[idx, :] = fit
        residual.iloc[idx, :] = y_arr[idx] - fit
    return residual, fitted
