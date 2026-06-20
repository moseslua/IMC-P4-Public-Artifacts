#!/usr/bin/env python3
"""Build Hilbert-space VEV projection diagnostics for Round 4."""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

try:
    from scipy.signal import welch as scipy_welch
except Exception:  # pragma: no cover - optional scipy fallback
    scipy_welch = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.vev_alpha.optimization import clean_probability_ladder, fit_noarb_surface  # noqa: E402


DEFAULT_DERIVED_DIR = REPO_ROOT / "backtests" / "derived" / "r4-research"
DEFAULT_SUITE_DIR = REPO_ROOT / "reports" / "round-4" / "suite"
DEFAULT_REPORT_DIR = REPO_ROOT / "reports" / "round-4"

UNDERLYING = "VELVETFRUIT_EXTRACT"
HYDROGEL = "HYDROGEL_PACK"
ALL_STRIKES = (4000, 4500, 5000, 5100, 5200, 5300, 5400, 5500, 6000, 6500)
ALL_PRODUCTS = tuple(f"VEV_{strike}" for strike in ALL_STRIKES)
STRIKES = (5100, 5200, 5300, 5400, 5500)
PRODUCTS = tuple(f"VEV_{strike}" for strike in STRIKES)
RAW_BASIS = {
    "level": np.array([1.0, 1.0, 1.0, 1.0, 1.0]),
    "slope": np.array([-2.0, -1.0, 0.0, 1.0, 2.0]),
    "curvature": np.array([2.0, -1.0, -2.0, -1.0, 2.0]),
    "center_fly": np.array([0.0, 1.0, -2.0, 1.0, 0.0]),
    "twist": np.array([-1.0, 2.0, 0.0, -2.0, 1.0]),
}
CORE_BASIS = ("level", "slope", "curvature", "center_fly")
FOCUS_SIGNALS = (
    "hilbert_curvature",
    "hilbert_center_fly",
    "curvature_common_residual",
    "curvature_gkw_residual",
    "prob_density_curvature",
    "noarb_residual_norm",
)
PROJECTION_STAGES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("raw_curvature", ()),
    ("after_level", ("hilbert_level",)),
    ("after_level_slope", ("hilbert_level", "hilbert_slope")),
    (
        "after_surface_spot",
        ("hilbert_level", "hilbert_slope", "mid_VELVETFRUIT_EXTRACT"),
    ),
    (
        "after_surface_spot_hydrogel",
        ("hilbert_level", "hilbert_slope", "mid_VELVETFRUIT_EXTRACT", "mid_HYDROGEL_PACK"),
    ),
    (
        "after_probability",
        (
            "hilbert_level",
            "hilbert_slope",
            "mid_VELVETFRUIT_EXTRACT",
            "mid_HYDROGEL_PACK",
            "prob_density_curvature",
        ),
    ),
)
SCALE_PARENT_SIGNALS = ("curvature_common_residual", "curvature_gkw_residual")
SCALE_BANDS: tuple[tuple[str, int | None, int | None], ...] = (
    ("micro_1_10", None, 10),
    ("surface_10_100", 10, 100),
    ("regime_100_500", 100, 500),
    ("slow_500_plus", 500, None),
)
WELCH_REGIME_ORDER = (
    "microstructure_1_10",
    "surface_repricing_10_100",
    "regime_transition_100_500",
    "slow_drift_500_plus",
)
HORIZONS = (5, 10, 20, 50)
SLOW_SPAN = 512
RESIDUAL_SCALE_SPAN = 128


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--derived-dir", default=str(DEFAULT_DERIVED_DIR))
    parser.add_argument("--suite-dir", default=str(DEFAULT_SUITE_DIR))
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    return parser.parse_args()


def weighted_inner(left: np.ndarray, right: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(weights * left * right))


def weighted_gram_schmidt(
    raw_basis: dict[str, np.ndarray],
    weights: Iterable[float],
    *,
    tolerance: float = 1e-10,
) -> pd.DataFrame:
    """Orthogonalize strike basis vectors under ``sum_k w_k f_k g_k``."""
    w = np.asarray(list(weights), dtype=float)
    rows: list[np.ndarray] = []
    names: list[str] = []
    for name, raw_vector in raw_basis.items():
        vector = np.asarray(raw_vector, dtype=float).copy()
        if vector.shape != w.shape:
            raise ValueError(f"basis vector {name} has shape {vector.shape}, expected {w.shape}")
        for existing in rows:
            vector = vector - weighted_inner(vector, existing, w) * existing
        norm = math.sqrt(max(weighted_inner(vector, vector, w), 0.0))
        if norm <= tolerance:
            continue
        rows.append(vector / norm)
        names.append(name)
    return pd.DataFrame(rows, index=names, columns=[f"VEV_{strike}" for strike in STRIKES])


def build_quote_quality_panel(derived_dir: Path) -> pd.DataFrame:
    path = derived_dir / "r4_feature_panel.csv.gz"
    needed = ["day", "timestamp", "product", "mid_price", "spread_pct", "depth_total", "trade_quantity"]
    features = pd.read_csv(path, usecols=needed)
    return features[features["product"].isin((*ALL_PRODUCTS, UNDERLYING, HYDROGEL))].copy()


def compute_static_weights(surface: pd.DataFrame, quote_panel: pd.DataFrame) -> pd.DataFrame:
    """Build stable strike weights from liquidity, live quote, time value, and synthetic gap quality."""
    vev_quotes = quote_panel[quote_panel["product"].isin(ALL_PRODUCTS)].copy()
    grouped = vev_quotes.groupby("product", as_index=True).agg(
        quote_share=("mid_price", lambda values: float(pd.to_numeric(values, errors="coerce").notna().mean())),
        median_spread_pct=("spread_pct", "median"),
        median_depth=("depth_total", "median"),
        trade_quantity_sum=("trade_quantity", "sum"),
    )
    rows: list[dict[str, float | str | int]] = []
    base_focus = {
        "VEV_4000": 0.12,
        "VEV_4500": 0.25,
        "VEV_5000": 0.60,
        "VEV_5100": 0.75,
        "VEV_5200": 1.35,
        "VEV_5300": 1.55,
        "VEV_5400": 1.35,
        "VEV_5500": 0.9,
        "VEV_6000": 0.25,
        "VEV_6500": 0.12,
    }
    spread_values = pd.to_numeric(grouped["median_spread_pct"], errors="coerce").replace(0.0, np.nan)
    spread_score = (1.0 / spread_values).replace([np.inf, -np.inf], np.nan)
    spread_score = spread_score / spread_score.max()
    depth_score = np.log1p(pd.to_numeric(grouped["median_depth"], errors="coerce").clip(lower=0.0))
    depth_score = depth_score / depth_score.max()
    trade_score = np.log1p(pd.to_numeric(grouped["trade_quantity_sum"], errors="coerce").clip(lower=0.0))
    trade_score = trade_score / trade_score.max() if trade_score.max() > 0 else trade_score + 1.0

    time_cols = {product: f"time_value_{product}" for product in ALL_PRODUCTS}
    gap_cols = {product: f"synthetic_gap_{product}" for product in ALL_PRODUCTS}
    median_time = {
        product: float(pd.to_numeric(surface[col], errors="coerce").clip(lower=0.0).median())
        for product, col in time_cols.items()
        if col in surface.columns
    }
    median_gap = {
        product: float(pd.to_numeric(surface[col], errors="coerce").abs().median())
        for product, col in gap_cols.items()
        if col in surface.columns
    }
    max_time = max([value for value in median_time.values() if math.isfinite(value)], default=1.0)
    finite_gaps = [value for value in median_gap.values() if math.isfinite(value)]
    gap_scale = float(np.nanmedian(finite_gaps)) if finite_gaps else 1.0
    gap_scale = gap_scale if gap_scale > 1e-12 else 1.0

    for product in ALL_PRODUCTS:
        quote = grouped.loc[product] if product in grouped.index else pd.Series(dtype=float)
        tv_score = median_time.get(product, 0.0) / max_time if max_time > 0 else 0.0
        synth_score = 1.0 / (1.0 + median_gap.get(product, gap_scale) / gap_scale)
        raw_quality = (
            0.30 * _safe_score(spread_score.get(product, np.nan), 0.0)
            + 0.25 * _safe_score(depth_score.get(product, np.nan), 0.0)
            + 0.20 * _safe_score(tv_score, 0.0)
            + 0.15 * _safe_score(synth_score, 0.0)
            + 0.10 * _safe_score(quote.get("quote_share", np.nan), 0.0)
        )
        rows.append(
            {
                "product": product,
                "strike": int(product.split("_")[1]),
                "base_focus_weight": base_focus[product],
                "quality_score": raw_quality,
                "median_spread_pct": float(quote.get("median_spread_pct", np.nan)),
                "median_depth": float(quote.get("median_depth", np.nan)),
                "trade_quantity_sum": float(quote.get("trade_quantity_sum", np.nan)),
                "median_time_value": float(median_time.get(product, np.nan)),
                "median_abs_synthetic_gap": float(median_gap.get(product, np.nan)),
                "quote_share": float(quote.get("quote_share", np.nan)),
            }
        )
    out = pd.DataFrame(rows)
    out["raw_weight"] = out["base_focus_weight"] * out["quality_score"].clip(lower=0.05)
    out["hilbert_weight"] = out["raw_weight"] / out["raw_weight"].mean()
    return out


def _safe_score(value: object, fallback: float) -> float:
    try:
        numeric = float(value)
    except Exception:
        return fallback
    return numeric if math.isfinite(numeric) else fallback


def build_hilbert_panel(
    surface: pd.DataFrame,
    quote_panel: pd.DataFrame,
    weights: pd.Series,
    basis: pd.DataFrame,
) -> pd.DataFrame:
    panel = surface[
        ["day", "timestamp", "mid_VELVETFRUIT_EXTRACT", *[f"mid_{p}" for p in ALL_PRODUCTS]]
    ].copy()
    hydrogel = (
        quote_panel[quote_panel["product"].eq(HYDROGEL)]
        .loc[:, ["day", "timestamp", "mid_price"]]
        .rename(columns={"mid_price": "mid_HYDROGEL_PACK"})
    )
    panel = panel.merge(hydrogel, on=["day", "timestamp"], how="left")
    calls = panel[[f"mid_{product}" for product in PRODUCTS]].astype(float).to_numpy()
    weight_vec = weights.loc[list(PRODUCTS)].to_numpy(dtype=float)
    basis_values = basis.loc[:, list(PRODUCTS)].to_numpy(dtype=float)
    coeffs = np.einsum("nk,mk,k->nm", calls, basis_values, weight_vec, optimize=True)
    for idx, name in enumerate(basis.index):
        panel[f"hilbert_{name}"] = coeffs[:, idx]

    core = basis.loc[list(CORE_BASIS), list(PRODUCTS)].to_numpy(dtype=float)
    core_coeffs = panel[[f"hilbert_{name}" for name in CORE_BASIS]].to_numpy(dtype=float)
    reconstructed = np.einsum("nm,mk->nk", core_coeffs, core, optimize=True)
    residual = calls - reconstructed
    panel["orthogonal_residual_norm"] = np.sqrt(np.sum(weight_vec[None, :] * residual * residual, axis=1))
    for idx, product in enumerate(PRODUCTS):
        panel[f"orthogonal_residual_{product}"] = residual[:, idx]

    full_calls = panel[[f"mid_{product}" for product in ALL_PRODUCTS]].astype(float).to_numpy()
    full_weight_vec = weights.loc[list(ALL_PRODUCTS)].to_numpy(dtype=float)
    clean_values: list[np.ndarray] = []
    residual_values: list[np.ndarray] = []
    noarb_norm: list[float] = []
    for row in full_calls:
        fitted = fit_noarb_surface(ALL_STRIKES, row, full_weight_vec)
        lookup = {int(strike): i for i, strike in enumerate(fitted.strikes)}
        clean_row = np.array([fitted.clean_calls[lookup[strike]] for strike in ALL_STRIKES], dtype=float)
        residual_row = row - clean_row
        clean_values.append(clean_row)
        residual_values.append(residual_row)
        noarb_norm.append(float(np.sqrt(np.sum(full_weight_vec * residual_row * residual_row))))
    clean_arr = np.vstack(clean_values)
    residual_arr = np.vstack(residual_values)
    for idx, product in enumerate(ALL_PRODUCTS):
        panel[f"noarb_clean_{product}"] = clean_arr[:, idx]
        panel[f"noarb_residual_{product}"] = residual_arr[:, idx]
    panel["noarb_residual_norm"] = noarb_norm

    panel = add_probability_density_curvature(surface, panel, weight_vec)
    panel = add_common_factor_residuals(panel)
    panel = add_projection_ladder(panel)
    panel = add_multiscale_bands(panel)
    panel = add_noarb_portfolio_columns(panel, weights)
    panel = add_slow_fast_columns(panel, FOCUS_SIGNALS)
    return add_future_changes(panel, "curvature_gkw_residual", HORIZONS)


def add_probability_density_curvature(
    surface: pd.DataFrame,
    panel: pd.DataFrame,
    weight_vec: np.ndarray,
) -> pd.DataFrame:
    prob_names = (
        "implied_prob_above_5100_5200",
        "implied_prob_above_5200_5300",
        "implied_prob_above_5300_5400",
        "implied_prob_above_5400_5500",
    )
    if not set(prob_names).issubset(surface.columns):
        panel["prob_density_curvature"] = np.nan
        panel["prob_projection_residual_norm"] = np.nan
        return panel
    interval_weights = np.minimum(weight_vec[:-1], weight_vec[1:])
    clean_rows = []
    residual_rows = []
    for row in surface.loc[:, prob_names].itertuples(index=False):
        clean, residual, _curvature = clean_probability_ladder(row, interval_weights)
        clean_rows.append(clean)
        residual_rows.append(residual)
    clean = np.vstack(clean_rows)
    residual = np.vstack(residual_rows)
    for idx, name in enumerate(prob_names):
        panel[f"clean_{name}"] = clean[:, idx]
        panel[f"residual_{name}"] = residual[:, idx]
    panel["prob_density_5200_5300"] = clean[:, 1] - clean[:, 2]
    panel["prob_density_5300_5400"] = clean[:, 2] - clean[:, 3]
    panel["prob_density_curvature"] = panel["prob_density_5200_5300"] - panel["prob_density_5300_5400"]
    panel["prob_projection_residual_norm"] = np.sqrt(np.sum(residual * residual, axis=1))
    return panel


def add_common_factor_residuals(panel: pd.DataFrame) -> pd.DataFrame:
    drivers = ["mid_VELVETFRUIT_EXTRACT", "mid_HYDROGEL_PACK", "hilbert_level", "hilbert_slope"]
    panel["curvature_common_residual"] = residualize_by_day(panel, "hilbert_curvature", drivers)
    delta_residual = residualize_delta_by_day(panel, "hilbert_curvature", drivers)
    panel["curvature_gkw_delta_residual"] = delta_residual
    panel["curvature_gkw_residual"] = (
        panel.assign(_delta=delta_residual.fillna(0.0))
        .groupby("day", sort=False)["_delta"]
        .cumsum()
    )
    return panel


def projection_stage_column(stage: str) -> str:
    return f"projection_{stage}"


def add_projection_ladder(panel: pd.DataFrame) -> pd.DataFrame:
    """Add sequential residuals to show what each driver family removes."""
    out = panel.copy()
    for stage, drivers in PROJECTION_STAGES:
        col = projection_stage_column(stage)
        if not drivers:
            out[col] = out["hilbert_curvature"]
            continue
        existing = [driver for driver in drivers if driver in out.columns]
        out[col] = (
            residualize_by_day(out, "hilbert_curvature", existing)
            if len(existing) == len(drivers)
            else np.nan
        )
    stage_cols = [projection_stage_column(stage) for stage, _drivers in PROJECTION_STAGES]
    out = add_slow_fast_columns(out, stage_cols)
    for col in stage_cols:
        out = add_future_changes(out, col, HORIZONS)
    return out


def multiscale_decompose_series(series: pd.Series) -> pd.DataFrame:
    """Split a series into causal EWM bands that add back to the raw signal."""
    raw = _interp_series(series)
    low_10 = raw.ewm(span=10, adjust=False, min_periods=1).mean()
    low_100 = raw.ewm(span=100, adjust=False, min_periods=1).mean()
    low_500 = raw.ewm(span=500, adjust=False, min_periods=1).mean()
    return pd.DataFrame(
        {
            "micro_1_10": raw - low_10,
            "surface_10_100": low_10 - low_100,
            "regime_100_500": low_100 - low_500,
            "slow_500_plus": low_500,
        },
        index=series.index,
    )


def add_multiscale_bands(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    for parent in SCALE_PARENT_SIGNALS:
        if parent not in out.columns:
            continue
        band_parts: dict[str, list[pd.Series]] = {band: [] for band, _lo, _hi in SCALE_BANDS}
        z_parts: dict[str, list[pd.Series]] = {band: [] for band, _lo, _hi in SCALE_BANDS}
        for _day, group in out.groupby("day", sort=False):
            bands = multiscale_decompose_series(group[parent])
            for band, _lo, _hi in SCALE_BANDS:
                values = bands[band]
                band_parts[band].append(values)
                z_parts[band].append(_ewm_zscore(values))
        for band, _lo, _hi in SCALE_BANDS:
            col = f"{parent}_scale_{band}"
            out[col] = pd.concat(band_parts[band]).sort_index()
            out[f"{col}_z"] = pd.concat(z_parts[band]).sort_index()
            for horizon in HORIZONS:
                out[f"future_{horizon}_delta_{col}"] = (
                    out.groupby("day", sort=False)[col].shift(-horizon) - out[col]
                )
    return out


def add_noarb_portfolio_columns(panel: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    out = panel.copy()
    all_score = pd.Series(0.0, index=out.index)
    center_score = pd.Series(0.0, index=out.index)
    for product in ALL_PRODUCTS:
        col = f"noarb_residual_{product}"
        if col not in out.columns:
            continue
        z_parts = []
        for _day, group in out.groupby("day", sort=False):
            z_parts.append(_ewm_zscore(group[col]))
        z_col = f"{col}_z"
        out[z_col] = pd.concat(z_parts).sort_index()
        weighted_direction = -out[z_col].fillna(0.0) * float(weights.get(product, 1.0))
        all_score = all_score + weighted_direction
        if product in PRODUCTS:
            center_score = center_score + weighted_direction
        for horizon in HORIZONS:
            out[f"future_{horizon}_delta_{col}"] = (
                out.groupby("day", sort=False)[col].shift(-horizon) - out[col]
            )
    out["noarb_all_signed_portfolio_score"] = all_score
    out["noarb_center_signed_portfolio_score"] = center_score
    return out


def _ewm_zscore(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").astype(float)
    mean = values.ewm(span=RESIDUAL_SCALE_SPAN, adjust=False, min_periods=8).mean()
    centered = values - mean
    scale = centered.ewm(span=RESIDUAL_SCALE_SPAN, adjust=False, min_periods=8).std(bias=False)
    scale = scale.replace(0.0, np.nan).ffill().bfill()
    return centered / scale


def residualize_by_day(panel: pd.DataFrame, target: str, drivers: list[str]) -> pd.Series:
    residual = pd.Series(np.nan, index=panel.index, dtype=float)
    for _day, group in panel.groupby("day", sort=True):
        y = pd.to_numeric(group[target], errors="coerce").to_numpy(dtype=float)
        x = group[drivers].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        x = _zscore_matrix(x)
        mask = np.isfinite(y) & np.isfinite(x).all(axis=1)
        if mask.sum() < len(drivers) + 8:
            continue
        design = np.column_stack([np.ones(mask.sum()), x[mask]])
        beta = np.linalg.lstsq(design, y[mask], rcond=None)[0]
        fitted = np.full_like(y, np.nan)
        valid_x = np.isfinite(x).all(axis=1)
        valid_design = np.column_stack([np.ones(valid_x.sum()), x[valid_x]])
        fitted[valid_x] = np.einsum("ij,j->i", valid_design, beta, optimize=True)
        residual.loc[group.index] = y - fitted
    return residual


def residualize_delta_by_day(panel: pd.DataFrame, target: str, drivers: list[str]) -> pd.Series:
    residual = pd.Series(np.nan, index=panel.index, dtype=float)
    for _day, group in panel.groupby("day", sort=True):
        y = pd.to_numeric(group[target], errors="coerce").diff().to_numpy(dtype=float)
        x = group[drivers].apply(pd.to_numeric, errors="coerce").diff().to_numpy(dtype=float)
        x = _zscore_matrix(x)
        mask = np.isfinite(y) & np.isfinite(x).all(axis=1)
        if mask.sum() < len(drivers) + 8:
            continue
        design = np.column_stack([np.ones(mask.sum()), x[mask]])
        beta = np.linalg.lstsq(design, y[mask], rcond=None)[0]
        fitted = np.full_like(y, np.nan)
        valid_x = np.isfinite(x).all(axis=1)
        valid_design = np.column_stack([np.ones(valid_x.sum()), x[valid_x]])
        fitted[valid_x] = np.einsum("ij,j->i", valid_design, beta, optimize=True)
        residual.loc[group.index] = y - fitted
    return residual


def _zscore_matrix(values: np.ndarray) -> np.ndarray:
    out = values.astype(float).copy()
    for col in range(out.shape[1]):
        x = out[:, col]
        mean = np.nanmean(x)
        std = np.nanstd(x)
        if not math.isfinite(std) or std <= 1e-12:
            out[:, col] = np.nan
        else:
            out[:, col] = (x - mean) / std
    return out


def add_slow_fast_columns(panel: pd.DataFrame, signals: Iterable[str]) -> pd.DataFrame:
    out = panel.copy()
    for signal in signals:
        if signal not in out.columns:
            continue
        slow_parts = []
        fast_parts = []
        z_parts = []
        for _day, group in out.groupby("day", sort=False):
            raw = _interp_series(group[signal])
            slow = raw.ewm(span=SLOW_SPAN, adjust=False, min_periods=1).mean()
            fast = raw - slow
            scale = fast.ewm(span=RESIDUAL_SCALE_SPAN, adjust=False, min_periods=8).std(bias=False)
            scale = scale.replace(0.0, np.nan).ffill().bfill()
            slow_parts.append(slow)
            fast_parts.append(fast)
            z_parts.append(fast / scale)
        out[f"{signal}_slow"] = pd.concat(slow_parts).sort_index()
        out[f"{signal}_fast"] = pd.concat(fast_parts).sort_index()
        out[f"{signal}_fast_z"] = pd.concat(z_parts).sort_index()
    return out


def add_future_changes(panel: pd.DataFrame, signal: str, horizons: Iterable[int]) -> pd.DataFrame:
    out = panel.copy()
    for horizon in horizons:
        out[f"future_{horizon}_delta_{signal}"] = (
            out.groupby("day", sort=False)[signal].shift(-horizon) - out[signal]
        )
    return out


def _interp_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).interpolate(
        limit_direction="both"
    )


def build_bucket_markouts(panel: pd.DataFrame) -> pd.DataFrame:
    return build_z_bucket_markouts(
        panel,
        signal="curvature_gkw_residual",
        z_col="curvature_gkw_residual_fast_z",
    )


def build_z_bucket_markouts(
    panel: pd.DataFrame,
    *,
    signal: str,
    z_col: str,
    horizons: Iterable[int] = HORIZONS,
    condition: pd.Series | None = None,
    extra: dict[str, object] | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    buckets = [-np.inf, -2.0, -1.0, 1.0, 2.0, np.inf]
    labels = ["z < -2", "-2 <= z < -1", "-1 <= z <= 1", "1 < z <= 2", "z > 2"]
    if z_col not in panel.columns:
        return pd.DataFrame()
    for horizon in horizons:
        target = f"future_{horizon}_delta_{signal}"
        if target not in panel.columns:
            continue
        tmp = panel[[z_col, target]].copy()
        if condition is not None:
            tmp = tmp.loc[condition.reindex(tmp.index).fillna(False)]
        tmp["z_bucket"] = pd.cut(tmp[z_col], bins=buckets, labels=labels, include_lowest=True)
        for bucket, group in tmp.groupby("z_bucket", observed=False):
            values = pd.to_numeric(group[target], errors="coerce").dropna()
            n = int(values.shape[0])
            mean = float(values.mean()) if n else np.nan
            std = float(values.std(ddof=1)) if n > 1 else np.nan
            t_stat = mean / (std / math.sqrt(n)) if n > 1 and std > 1e-12 else np.nan
            rows.append(
                {
                    "signal": "curvature_gkw_residual",
                    "z_bucket": str(bucket),
                    "horizon": horizon,
                    "n": n,
                    "mean_future_delta": mean,
                    "std_future_delta": std,
                    "t_stat": t_stat,
                }
            )
            if extra:
                rows[-1].update(extra)
    return pd.DataFrame(rows)


def build_slow_fast_diagnostics(panel: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for signal in FOCUS_SIGNALS:
        slow_col = f"{signal}_slow"
        fast_col = f"{signal}_fast"
        z_col = f"{signal}_fast_z"
        if slow_col not in panel.columns or fast_col not in panel.columns:
            continue
        raw = pd.to_numeric(panel[signal], errors="coerce").to_numpy(dtype=float)
        slow = pd.to_numeric(panel[slow_col], errors="coerce").to_numpy(dtype=float)
        fast = pd.to_numeric(panel[fast_col], errors="coerce").to_numpy(dtype=float)
        raw_var = float(np.nanvar(raw))
        slow_var = float(np.nanvar(slow))
        fast_var = float(np.nanvar(fast))
        phi = _ar1_phi_by_day(panel, fast_col)
        half_life = _half_life(phi)
        slow_share = slow_var / raw_var if raw_var > 1e-12 else np.nan
        rows.append(
            {
                "signal": signal,
                "n": int(np.isfinite(raw).sum()),
                "slow_span_samples": SLOW_SPAN,
                "raw_variance": raw_var,
                "slow_factor_variance": slow_var,
                "tradable_residual_variance": fast_var,
                "slow_variance_share": slow_share,
                "fast_residual_ar1_phi": phi,
                "fast_residual_half_life_samples": half_life,
                "residual_abs_z_gt_2_share": float(
                    np.nanmean(np.abs(pd.to_numeric(panel[z_col], errors="coerce")) > 2.0)
                )
                if z_col in panel.columns
                else np.nan,
                "model_read": _model_read(slow_share, phi),
            }
        )
    return pd.DataFrame(rows).sort_values(["slow_variance_share", "fast_residual_ar1_phi"], ascending=False)


def build_projection_ladder_diagnostics(panel: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    raw_var = np.nan
    previous_var = np.nan
    for idx, (stage, drivers) in enumerate(PROJECTION_STAGES):
        col = projection_stage_column(stage)
        if col not in panel.columns:
            continue
        values = pd.to_numeric(panel[col], errors="coerce").to_numpy(dtype=float)
        residual_var = float(np.nanvar(values))
        if idx == 0:
            raw_var = residual_var
        removed_from_raw = 1.0 - residual_var / raw_var if raw_var > 1e-12 else np.nan
        incremental_removed = (
            1.0 - residual_var / previous_var if previous_var > 1e-12 else np.nan
        )
        slow_col = f"{col}_slow"
        fast_col = f"{col}_fast"
        slow = pd.to_numeric(panel.get(slow_col), errors="coerce").to_numpy(dtype=float)
        fast = pd.to_numeric(panel.get(fast_col), errors="coerce").to_numpy(dtype=float)
        slow_var = float(np.nanvar(slow))
        fast_var = float(np.nanvar(fast))
        phi = _ar1_phi_by_day(panel, fast_col) if fast_col in panel.columns else np.nan
        rows.append(
            {
                "stage": stage,
                "projection_order": idx,
                "drivers_added": "+".join(drivers) if drivers else "none",
                "n": int(np.isfinite(values).sum()),
                "residual_variance": residual_var,
                "variance_removed_from_raw": removed_from_raw,
                "incremental_variance_removed": incremental_removed,
                "slow_variance_share": slow_var / residual_var if residual_var > 1e-12 else np.nan,
                "fast_residual_variance": fast_var,
                "fast_residual_ar1_phi": phi,
                "fast_residual_half_life_samples": _half_life(phi),
                "model_read": _model_read(slow_var / residual_var if residual_var > 1e-12 else np.nan, phi),
            }
        )
        previous_var = residual_var
    return pd.DataFrame(rows)


def build_projection_ladder_markouts(panel: pd.DataFrame) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for stage, _drivers in PROJECTION_STAGES:
        col = projection_stage_column(stage)
        z_col = f"{col}_fast_z"
        markouts = build_z_bucket_markouts(panel, signal=col, z_col=z_col)
        if not markouts.empty:
            markouts["stage"] = stage
            frames.append(markouts)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_scale_band_diagnostics(panel: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for parent in SCALE_PARENT_SIGNALS:
        parent_values = pd.to_numeric(panel[parent], errors="coerce").to_numpy(dtype=float)
        parent_var = float(np.nanvar(parent_values))
        for band, _lo, _hi in SCALE_BANDS:
            col = f"{parent}_scale_{band}"
            if col not in panel.columns:
                continue
            values = pd.to_numeric(panel[col], errors="coerce").to_numpy(dtype=float)
            band_var = float(np.nanvar(values))
            phi = _ar1_phi_by_day(panel, col)
            z_col = f"{col}_z"
            target = f"future_20_delta_{col}"
            low_mean, low_t, low_n = _conditional_mean_t(panel, z_col, target, upper=-2.0)
            high_mean, high_t, high_n = _conditional_mean_t(panel, z_col, target, lower=2.0)
            rows.append(
                {
                    "parent_signal": parent,
                    "scale_band": band,
                    "n": int(np.isfinite(values).sum()),
                    "band_variance": band_var,
                    "variance_share_of_parent": band_var / parent_var if parent_var > 1e-12 else np.nan,
                    "ar1_phi": phi,
                    "half_life_samples": _half_life(phi),
                    "low_z_n": low_n,
                    "low_z_future_20_delta": low_mean,
                    "low_z_t_stat": low_t,
                    "high_z_n": high_n,
                    "high_z_future_20_delta": high_mean,
                    "high_z_t_stat": high_t,
                }
            )
    return pd.DataFrame(rows)


def build_regime_conditioned_markouts(panel: pd.DataFrame) -> pd.DataFrame:
    regimes = build_regime_state_frame(panel)
    frames: list[pd.DataFrame] = []
    for regime_name in regimes.columns:
        for state in sorted(regimes[regime_name].dropna().unique()):
            condition = regimes[regime_name].eq(state)
            markouts = build_z_bucket_markouts(
                panel,
                signal="curvature_gkw_residual",
                z_col="curvature_gkw_residual_fast_z",
                condition=condition,
                extra={"regime": regime_name, "state": state},
            )
            if not markouts.empty:
                frames.append(markouts)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_regime_state_frame(panel: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=panel.index)
    slow_slope_parts = []
    velvet_trend_parts = []
    prob_z_parts = []
    noarb_z_parts = []
    for _day, group in panel.groupby("day", sort=False):
        slow = pd.to_numeric(group["curvature_gkw_residual_slow"], errors="coerce")
        slow_slope_parts.append(slow.diff(50))
        velvet = pd.to_numeric(group["mid_VELVETFRUIT_EXTRACT"], errors="coerce")
        velvet_trend_parts.append(
            velvet.ewm(span=50, adjust=False, min_periods=1).mean()
            - velvet.ewm(span=200, adjust=False, min_periods=1).mean()
        )
        prob_z_parts.append(_ewm_zscore(group["prob_density_curvature"]))
        noarb_z_parts.append(_ewm_zscore(group["noarb_residual_norm"]))
    out["_slow_slope"] = pd.concat(slow_slope_parts).sort_index()
    out["_velvet_trend"] = pd.concat(velvet_trend_parts).sort_index()
    out["_prob_z"] = pd.concat(prob_z_parts).sort_index()
    out["_noarb_z"] = pd.concat(noarb_z_parts).sort_index()
    out["slow_curvature_state"] = _tercile_state(out["_slow_slope"], "falling", "flat", "rising")
    out["velvet_trend_state"] = _tercile_state(out["_velvet_trend"], "down", "flat", "up")
    out["prob_density_state"] = np.select(
        [out["_prob_z"] < -1.0, out["_prob_z"] > 1.0],
        ["negative", "positive"],
        default="neutral",
    )
    out["noarb_activity_state"] = np.where(out["_noarb_z"].abs() > 2.0, "active", "quiet")
    return out[
        [
            "slow_curvature_state",
            "velvet_trend_state",
            "prob_density_state",
            "noarb_activity_state",
        ]
    ]


def build_noarb_portfolio_summary(panel: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for product in ALL_PRODUCTS:
        residual_col = f"noarb_residual_{product}"
        z_col = f"{residual_col}_z"
        target = f"future_20_delta_{residual_col}"
        if residual_col not in panel.columns or z_col not in panel.columns or target not in panel.columns:
            continue
        residual = pd.to_numeric(panel[residual_col], errors="coerce")
        z = pd.to_numeric(panel[z_col], errors="coerce")
        positive_mean, positive_t, positive_n = _conditional_mean_t(panel, z_col, target, lower=2.0)
        negative_mean, negative_t, negative_n = _conditional_mean_t(panel, z_col, target, upper=-2.0)
        reversion_score = 0.0
        if math.isfinite(positive_mean):
            reversion_score += -positive_mean
        if math.isfinite(negative_mean):
            reversion_score += negative_mean
        rows.append(
            {
                "product": product,
                "strike": int(product.split("_")[1]),
                "hilbert_weight": float(weights.get(product, np.nan)),
                "residual_std": float(residual.std(ddof=0)),
                "positive_extreme_n": positive_n,
                "positive_extreme_future_20_delta": positive_mean,
                "positive_extreme_t_stat": positive_t,
                "negative_extreme_n": negative_n,
                "negative_extreme_future_20_delta": negative_mean,
                "negative_extreme_t_stat": negative_t,
                "signed_reversion_score": reversion_score,
                "portfolio_rule": "sell_positive_buy_negative"
                if reversion_score > 0
                else "weak_or_nonreverting",
            }
        )
    return pd.DataFrame(rows).sort_values("signed_reversion_score", ascending=False)


def _conditional_mean_t(
    panel: pd.DataFrame,
    z_col: str,
    target: str,
    *,
    lower: float | None = None,
    upper: float | None = None,
) -> tuple[float, float, int]:
    if z_col not in panel.columns or target not in panel.columns:
        return np.nan, np.nan, 0
    z = pd.to_numeric(panel[z_col], errors="coerce")
    mask = pd.Series(True, index=panel.index)
    if lower is not None:
        mask &= z > lower
    if upper is not None:
        mask &= z < upper
    values = pd.to_numeric(panel.loc[mask, target], errors="coerce").dropna()
    n = int(values.shape[0])
    if n == 0:
        return np.nan, np.nan, 0
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if n > 1 else np.nan
    t_stat = mean / (std / math.sqrt(n)) if n > 1 and std > 1e-12 else np.nan
    return mean, t_stat, n


def _tercile_state(series: pd.Series, low_label: str, mid_label: str, high_label: str) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    finite = values[np.isfinite(values)]
    if finite.empty:
        return pd.Series(mid_label, index=series.index)
    low = float(finite.quantile(0.33))
    high = float(finite.quantile(0.67))
    return pd.Series(
        np.select([values < low, values > high], [low_label, high_label], default=mid_label),
        index=series.index,
    )


def _ar1_phi_by_day(panel: pd.DataFrame, signal: str) -> float:
    left: list[np.ndarray] = []
    right: list[np.ndarray] = []
    for _day, group in panel.groupby("day", sort=True):
        values = pd.to_numeric(group[signal], errors="coerce").to_numpy(dtype=float)
        if values.size <= 1:
            continue
        x = values[:-1]
        y = values[1:]
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() > 2:
            left.append(x[mask])
            right.append(y[mask])
    if not left:
        return np.nan
    x = np.concatenate(left)
    y = np.concatenate(right)
    denom = float(np.dot(x, x))
    return float(np.dot(x, y) / denom) if denom > 1e-12 else np.nan


def _half_life(phi: float) -> float:
    if not math.isfinite(phi):
        return np.nan
    if 0.0 < phi < 1.0:
        return float(-np.log(2.0) / np.log(phi))
    if phi <= 0.0:
        return 0.0
    return np.inf


def _model_read(slow_share: float, phi: float) -> str:
    if slow_share > 0.65 or phi >= 0.95:
        return "slow_factor_contaminated"
    if phi < 0.75:
        return "fast_residual_candidate"
    return "mixed_memory"


def build_welch_spectrum(panel: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for signal in FOCUS_SIGNALS:
        if signal not in panel.columns:
            continue
        for day, group in panel[["day", signal]].groupby("day", sort=True):
            values = _endpoint_detrend(_interp_series(group[signal]).to_numpy(dtype=float))
            if values.size < 16 or not np.isfinite(values).any() or np.nanstd(values) <= 1e-12:
                continue
            freq, power = _welch_or_fft(values)
            mask = (freq > 0) & np.isfinite(freq) & np.isfinite(power)
            freq = freq[mask]
            power = power[mask]
            if freq.size == 0:
                continue
            periods = 1.0 / freq
            keep = (periods >= 2.0) & (periods <= 1000.0)
            if not keep.any():
                continue
            freq = freq[keep]
            periods = periods[keep]
            power = power[keep]
            total = float(np.sum(power))
            if total <= 1e-18:
                continue
            for f, period, p in zip(freq, periods, power):
                rows.append(
                    {
                        "method": "welch" if scipy_welch is not None else "fft_fallback",
                        "signal_family": "hilbert_projection",
                        "signal": signal,
                        "day": int(day),
                        "frequency_cycles_per_sample": float(f),
                        "period_samples": float(period),
                        "period_timestamp_units": float(period * 100.0),
                        "period_regime": classify_period(float(period)),
                        "normalized_power": float(p / total),
                        "power": float(p),
                    }
                )
    if not rows:
        return pd.DataFrame()
    raw = pd.DataFrame(rows)
    return (
        raw.groupby(
            [
                "method",
                "signal_family",
                "signal",
                "frequency_cycles_per_sample",
                "period_samples",
                "period_timestamp_units",
                "period_regime",
            ],
            as_index=False,
        )
        .agg(
            mean_normalized_power=("normalized_power", "mean"),
            median_normalized_power=("normalized_power", "median"),
            max_normalized_power=("normalized_power", "max"),
            mean_power=("power", "mean"),
            days=("day", "nunique"),
        )
        .sort_values(["signal", "mean_normalized_power"], ascending=[True, False])
    )


def _endpoint_detrend(values: np.ndarray) -> np.ndarray:
    out = values.astype(float).copy()
    finite = np.isfinite(out)
    if finite.sum() < 2:
        return out * np.nan
    first = int(np.flatnonzero(finite)[0])
    last = int(np.flatnonzero(finite)[-1])
    trend = np.interp(np.arange(out.size), [first, last], [out[first], out[last]])
    out = out - trend
    out = out - np.nanmean(out)
    out[~np.isfinite(out)] = 0.0
    return out


def _welch_or_fft(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if scipy_welch is not None:
        nperseg = min(2048, values.size)
        noverlap = min(nperseg // 2, nperseg - 1)
        return scipy_welch(
            values,
            fs=1.0,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
            detrend=False,
            scaling="density",
        )
    window = np.hanning(values.size)
    freq = np.fft.rfftfreq(values.size, d=1.0)
    power = np.abs(np.fft.rfft(values * window)) ** 2
    return freq, power


def classify_period(period: float) -> str:
    if period <= 10.0:
        return "microstructure_1_10"
    if period <= 100.0:
        return "surface_repricing_10_100"
    if period <= 500.0:
        return "regime_transition_100_500"
    return "slow_drift_500_plus"


def top_welch_bins(spectrum: pd.DataFrame) -> pd.DataFrame:
    if spectrum.empty:
        return pd.DataFrame()
    return (
        spectrum.sort_values(["signal", "mean_normalized_power"], ascending=[True, False])
        .groupby("signal", group_keys=False)
        .head(5)
        .reset_index(drop=True)
    )


def welch_regime_share(spectrum: pd.DataFrame) -> pd.DataFrame:
    if spectrum.empty:
        return pd.DataFrame()
    grouped = (
        spectrum.groupby(["signal", "period_regime"], as_index=False)
        .agg(power_share=("mean_normalized_power", "sum"))
    )
    out = (
        grouped.pivot_table(index="signal", columns="period_regime", values="power_share", observed=False)
        .fillna(0.0)
        .reset_index()
    )
    for regime in WELCH_REGIME_ORDER:
        if regime not in out.columns:
            out[regime] = 0.0
    out = out[["signal", *WELCH_REGIME_ORDER]]
    out["total_period_2_1000_share"] = out[list(WELCH_REGIME_ORDER)].sum(axis=1)
    return out


def write_artifacts(
    suite_dir: Path,
    report_dir: Path,
    panel: pd.DataFrame,
    basis: pd.DataFrame,
    weights: pd.DataFrame,
    diagnostics: pd.DataFrame,
    bucket_markouts: pd.DataFrame,
    spectrum: pd.DataFrame,
    top_bins: pd.DataFrame,
    regime_share: pd.DataFrame,
    projection_ladder_diagnostics: pd.DataFrame,
    projection_ladder_markouts: pd.DataFrame,
    scale_band_diagnostics: pd.DataFrame,
    regime_conditioned_markouts: pd.DataFrame,
    noarb_portfolio_summary: pd.DataFrame,
) -> dict[str, Path]:
    artifacts = suite_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    outputs = {
        "panel_sample": artifacts / "r4_hilbert_vev_panel_sample.csv",
        "basis": artifacts / "r4_hilbert_vev_basis.csv",
        "weights": artifacts / "r4_hilbert_vev_weight_summary.csv",
        "diagnostics": artifacts / "r4_hilbert_vev_diagnostics.csv",
        "bucket_markouts": artifacts / "r4_hilbert_vev_bucket_markouts.csv",
        "welch_spectrum": artifacts / "r4_hilbert_vev_welch_spectrum.csv",
        "welch_top_bins": artifacts / "r4_hilbert_vev_welch_top_bins.csv",
        "welch_regime_share": artifacts / "r4_hilbert_vev_welch_regime_share.csv",
        "projection_ladder_diagnostics": artifacts / "r4_hilbert_projection_ladder_diagnostics.csv",
        "projection_ladder_markouts": artifacts / "r4_hilbert_projection_ladder_markouts.csv",
        "scale_band_diagnostics": artifacts / "r4_hilbert_scale_band_diagnostics.csv",
        "regime_conditioned_markouts": artifacts / "r4_hilbert_regime_conditioned_markouts.csv",
        "noarb_portfolio_summary": artifacts / "r4_hilbert_noarb_portfolio_summary.csv",
    }
    sample_cols = [
        "day",
        "timestamp",
        "hilbert_level",
        "hilbert_slope",
        "hilbert_curvature",
        "hilbert_center_fly",
        "curvature_common_residual",
        "curvature_gkw_residual",
        "curvature_gkw_residual_fast_z",
        "prob_density_curvature",
        "noarb_residual_norm",
    ]
    panel.loc[:, [col for col in sample_cols if col in panel.columns]].iloc[::10].to_csv(
        outputs["panel_sample"],
        index=False,
    )
    basis.to_csv(outputs["basis"])
    weights.to_csv(outputs["weights"], index=False)
    diagnostics.to_csv(outputs["diagnostics"], index=False)
    bucket_markouts.to_csv(outputs["bucket_markouts"], index=False)
    spectrum.to_csv(outputs["welch_spectrum"], index=False)
    top_bins.to_csv(outputs["welch_top_bins"], index=False)
    regime_share.to_csv(outputs["welch_regime_share"], index=False)
    projection_ladder_diagnostics.to_csv(outputs["projection_ladder_diagnostics"], index=False)
    projection_ladder_markouts.to_csv(outputs["projection_ladder_markouts"], index=False)
    scale_band_diagnostics.to_csv(outputs["scale_band_diagnostics"], index=False)
    regime_conditioned_markouts.to_csv(outputs["regime_conditioned_markouts"], index=False)
    noarb_portfolio_summary.to_csv(outputs["noarb_portfolio_summary"], index=False)

    report_dir.mkdir(parents=True, exist_ok=True)
    summary_path = report_dir / "r4_hilbert_vev_projection.md"
    summary_path.write_text(
        build_markdown_summary(
            weights,
            diagnostics,
            bucket_markouts,
            top_bins,
            projection_ladder_diagnostics,
            scale_band_diagnostics,
            noarb_portfolio_summary,
        )
    )
    outputs["markdown_summary"] = summary_path
    return outputs


def build_markdown_summary(
    weights: pd.DataFrame,
    diagnostics: pd.DataFrame,
    bucket_markouts: pd.DataFrame,
    top_bins: pd.DataFrame,
    projection_ladder_diagnostics: pd.DataFrame | None = None,
    scale_band_diagnostics: pd.DataFrame | None = None,
    noarb_portfolio_summary: pd.DataFrame | None = None,
) -> str:
    projection_ladder_diagnostics = (
        projection_ladder_diagnostics
        if projection_ladder_diagnostics is not None
        else pd.DataFrame()
    )
    scale_band_diagnostics = (
        scale_band_diagnostics if scale_band_diagnostics is not None else pd.DataFrame()
    )
    noarb_portfolio_summary = (
        noarb_portfolio_summary if noarb_portfolio_summary is not None else pd.DataFrame()
    )
    return f"""# R4 Hilbert VEV Projection

Generated from the existing Round 4 feature panel and surface-wide data.

## Method

- Treat `VEV_5100` through `VEV_5500` as one strike-space vector.
- Build static quality weights from spread tightness, depth, quote coverage, time value, synthetic-gap size, and a middle-strike focus prior.
- Orthogonalize level, slope, curvature, center-fly, and twist vectors under the weighted inner product.
- Residualize curvature against VELVET, HYDROGEL, Hilbert level, and Hilbert slope.
- Use a Galtchouk-Kunita-Watanabe-style delta projection to form a cumulative orthogonal curvature residual.
- Run slow/fast decomposition, z-bucket future markouts, and Welch spectra on the projected factors.

## Strike Weights

{weights.to_markdown(index=False)}

## Slow/Fast Diagnostics

{diagnostics.to_markdown(index=False)}

## Curvature Residual Z-Bucket Markouts

{bucket_markouts.to_markdown(index=False)}

## Sequential Projection Scale

{projection_ladder_diagnostics.to_markdown(index=False) if not projection_ladder_diagnostics.empty else "_No rows._"}

## Time-Scale Band Diagnostics

{scale_band_diagnostics.to_markdown(index=False) if not scale_band_diagnostics.empty else "_No rows._"}

## Signed No-Arb Portfolio Summary

{noarb_portfolio_summary.to_markdown(index=False) if not noarb_portfolio_summary.empty else "_No rows._"}

## Top Welch Bins

{top_bins.head(40).to_markdown(index=False)}
"""


def build_visual_report(
    suite_dir: Path,
    outputs: dict[str, Path],
    panel: pd.DataFrame,
    basis: pd.DataFrame,
    weights: pd.DataFrame,
    diagnostics: pd.DataFrame,
    bucket_markouts: pd.DataFrame,
    spectrum: pd.DataFrame,
    regime_share: pd.DataFrame,
    projection_ladder_diagnostics: pd.DataFrame,
    projection_ladder_markouts: pd.DataFrame,
    scale_band_diagnostics: pd.DataFrame,
    regime_conditioned_markouts: pd.DataFrame,
    noarb_portfolio_summary: pd.DataFrame,
) -> Path:
    figures = [
        build_basis_figure(basis, weights),
        build_factor_path_figure(panel),
        build_residual_decomposition_figure(panel),
        build_bucket_markout_figure(bucket_markouts),
        build_welch_figure(spectrum, regime_share),
        build_noarb_residual_figure(panel),
        build_projection_ladder_figure(
            projection_ladder_diagnostics,
            projection_ladder_markouts,
        ),
        build_scale_band_figure(scale_band_diagnostics),
        build_regime_markout_figure(regime_conditioned_markouts),
        build_noarb_portfolio_figure(noarb_portfolio_summary),
    ]
    figure_html = "\n".join(fig.to_html(full_html=False, include_plotlyjs=False) for fig in figures if fig.data)
    artifact_links = "\n".join(
        f"<li><a href='../artifacts/{html.escape(path.name)}'>{html.escape(label)}</a></li>"
        for label, path in outputs.items()
        if path.parent.name == "artifacts"
    )
    summary_cards = build_summary_cards(diagnostics, bucket_markouts, regime_share)
    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>R4 Hilbert VEV Projection</title>
  <script src="../assets/plotly.min.js"></script>
  <style>
    body {{
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: #17202a;
      background: #f7f8fb;
    }}
    main {{ max-width: 1420px; margin: 0 auto; padding: 28px; }}
    h1 {{ margin: 0 0 8px; font-size: 32px; letter-spacing: 0; }}
    h2 {{ margin: 0 0 12px; font-size: 20px; }}
    p {{ line-height: 1.45; }}
    .lead {{ max-width: 980px; color: #4a5565; }}
    .panel {{
      background: #fff;
      border: 1px solid #dce2ea;
      border-radius: 8px;
      padding: 18px;
      margin: 16px 0;
      box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
    }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 12px;
      margin: 16px 0;
    }}
    .card {{
      background: #fff;
      border: 1px solid #dce2ea;
      border-radius: 8px;
      padding: 14px;
    }}
    .card strong {{ display: block; font-size: 22px; }}
    .card span {{ color: #667085; font-size: 13px; }}
    code {{ background: #eef2f7; padding: 1px 5px; border-radius: 4px; }}
    ul {{ margin-top: 8px; }}
  </style>
</head>
<body>
<main>
  <h1>R4 Hilbert VEV Projection</h1>
  <p class="lead">Weighted strike-space projection of the middle VEV ladder, followed by spot/common residualization, slow/fast decomposition, martingale z-bucket markouts, and Welch spectra. This applies the functional-analysis framing to the same Round 4 FFT/Welch research dataset.</p>
  {summary_cards}
  <section class="panel">
    <h2>Interpretation</h2>
    <p>The key visual distinction is between raw curvature and the residual after projecting away VELVET, HYDROGEL, level, and slope. If the fast residual behaves like a martingale, z-bucket future changes should be near zero. Directional bucket means imply predictable drift; slow-drift Welch dominance means the signal should be gated by regime rather than blindly faded.</p>
    <p>The scale section decomposes that same residual four more ways: by sequential projection stage, by causal time-scale band, by regime-conditioned z-bucket behavior, and by signed no-arbitrage strike residual.</p>
    <ul>{artifact_links}</ul>
  </section>
  {figure_html}
</main>
</body>
</html>
"""
    out = suite_dir / "figures" / "r4_hilbert_vev_projection.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    return out


def build_summary_cards(
    diagnostics: pd.DataFrame,
    bucket_markouts: pd.DataFrame,
    regime_share: pd.DataFrame,
) -> str:
    fast_candidate = "n/a"
    if not diagnostics.empty:
        ordered = diagnostics.sort_values(["slow_variance_share", "fast_residual_ar1_phi"], ascending=True)
        fast_candidate = str(ordered.iloc[0]["signal"])
    strongest_bucket = "n/a"
    if not bucket_markouts.empty:
        tmp = bucket_markouts.assign(abs_t=bucket_markouts["t_stat"].abs())
        row = tmp.sort_values("abs_t", ascending=False).head(1)
        if not row.empty:
            r = row.iloc[0]
            strongest_bucket = f"{r['z_bucket']} / h={int(r['horizon'])} / t={r['t_stat']:.2f}"
    slow_share = "n/a"
    if not regime_share.empty and "slow_drift_500_plus" in regime_share.columns:
        row = regime_share[regime_share["signal"].eq("curvature_gkw_residual")]
        if not row.empty:
            slow_share = f"{float(row['slow_drift_500_plus'].iloc[0]):.3f}"
    return f"""
<section class="cards">
  <article class="card"><strong>{html.escape(fast_candidate)}</strong><span>least slow-contaminated projected signal</span></article>
  <article class="card"><strong>{html.escape(strongest_bucket)}</strong><span>strongest curvature-residual z-bucket markout</span></article>
  <article class="card"><strong>{html.escape(slow_share)}</strong><span>Welch slow-drift share for GKW curvature residual</span></article>
</section>
"""


def build_basis_figure(basis: pd.DataFrame, weights: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Weighted orthonormal basis", "Static Hilbert strike weights"))
    fig.add_trace(
        go.Heatmap(
            z=basis.to_numpy(dtype=float),
            x=[str(strike) for strike in STRIKES],
            y=list(basis.index),
            colorscale="RdBu",
            zmid=0.0,
            hovertemplate="basis=%{y}<br>strike=%{x}<br>value=%{z:.4f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=weights["product"],
            y=weights["hilbert_weight"],
            marker_color="#375a7f",
            hovertemplate="%{x}<br>weight=%{y:.4f}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.update_layout(title="Hilbert strike-space setup", height=460, showlegend=False)
    fig.update_yaxes(title_text="basis", row=1, col=1)
    fig.update_yaxes(title_text="weight", row=1, col=2)
    return fig


def build_factor_path_figure(panel: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    plot = _with_stitched_time(panel).iloc[::10].copy()
    signals = ["hilbert_level", "hilbert_slope", "hilbert_curvature", "hilbert_center_fly", "curvature_common_residual", "prob_density_curvature"]
    for signal in signals:
        if signal not in plot.columns:
            continue
        y = _global_z(plot[signal])
        fig.add_trace(
            go.Scatter(
                x=plot["stitched_timestamp"],
                y=y,
                mode="lines",
                name=signal,
                hovertemplate=f"{signal}<br>t=%{{x}}<br>z=%{{y:.3f}}<extra></extra>",
            )
        )
    fig.update_layout(title="Projected VEV factors, z-scored for visual comparison", height=620)
    fig.update_xaxes(title_text="stitched timestamp")
    fig.update_yaxes(title_text="global z-score")
    return fig


def build_residual_decomposition_figure(panel: pd.DataFrame) -> go.Figure:
    plot = _with_stitched_time(panel).iloc[::10].copy()
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        subplot_titles=("GKW curvature residual slow/fast split", "Fast z-score residual"),
        vertical_spacing=0.08,
    )
    for signal, col in (
        ("raw residual", "curvature_gkw_residual"),
        ("slow factor", "curvature_gkw_residual_slow"),
        ("fast residual", "curvature_gkw_residual_fast"),
    ):
        if col in plot.columns:
            fig.add_trace(go.Scatter(x=plot["stitched_timestamp"], y=plot[col], mode="lines", name=signal), row=1, col=1)
    if "curvature_gkw_residual_fast_z" in plot.columns:
        fig.add_trace(
            go.Scatter(
                x=plot["stitched_timestamp"],
                y=plot["curvature_gkw_residual_fast_z"],
                mode="lines",
                name="fast z",
                line=dict(color="#bc4b51"),
            ),
            row=2,
            col=1,
        )
        fig.add_hline(y=2.0, line_dash="dash", line_color="#9a3412", row=2, col=1)
        fig.add_hline(y=-2.0, line_dash="dash", line_color="#9a3412", row=2, col=1)
    fig.update_layout(title="Martingale residual candidate after common-factor projection", height=720)
    fig.update_xaxes(title_text="stitched timestamp", row=2, col=1)
    fig.update_yaxes(title_text="residual", row=1, col=1)
    fig.update_yaxes(title_text="z", row=2, col=1)
    return fig


def build_bucket_markout_figure(bucket_markouts: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if bucket_markouts.empty:
        return fig
    pivot = bucket_markouts.pivot_table(
        index="z_bucket",
        columns="horizon",
        values="mean_future_delta",
        observed=False,
    )
    fig.add_trace(
        go.Heatmap(
            z=pivot.to_numpy(dtype=float),
            x=[str(col) for col in pivot.columns],
            y=list(pivot.index),
            colorscale="RdBu",
            zmid=0.0,
            hovertemplate="bucket=%{y}<br>horizon=%{x}<br>mean future delta=%{z:.5f}<extra></extra>",
        )
    )
    fig.update_layout(title="Martingale test: future GKW curvature-residual change by fast z bucket", height=470)
    fig.update_xaxes(title_text="future horizon, samples")
    fig.update_yaxes(title_text="current fast-residual z bucket")
    return fig


def build_welch_figure(spectrum: pd.DataFrame, regime_share: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Welch spectra", "Power share by period regime"))
    if not spectrum.empty:
        for signal, group in spectrum.groupby("signal", sort=True):
            plot = group.sort_values("period_samples")
            fig.add_trace(
                go.Scatter(
                    x=plot["period_samples"],
                    y=plot["mean_normalized_power"],
                    mode="lines",
                    name=signal,
                    legendgroup=signal,
                    hovertemplate=f"{signal}<br>period=%{{x:.2f}}<br>power=%{{y:.6f}}<extra></extra>",
                ),
                row=1,
                col=1,
            )
    if not regime_share.empty:
        labels = regime_share["signal"]
        for regime in WELCH_REGIME_ORDER:
            fig.add_trace(
                go.Bar(
                    x=regime_share[regime],
                    y=labels,
                    orientation="h",
                    name=regime,
                    hovertemplate=f"{regime}<br>%{{y}}<br>share=%{{x:.4f}}<extra></extra>",
                ),
                row=1,
                col=2,
            )
    fig.update_xaxes(type="log", title_text="period, samples", row=1, col=1)
    fig.update_yaxes(type="log", title_text="mean normalized power", row=1, col=1)
    fig.update_xaxes(title_text="power share", row=1, col=2)
    fig.update_layout(title="Welch timing map after Hilbert projection", height=650, barmode="stack")
    return fig


def build_noarb_residual_figure(panel: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    plot = _with_stitched_time(panel).iloc[::10].copy()
    for product in ALL_PRODUCTS:
        col = f"noarb_residual_{product}"
        if col not in plot.columns:
            continue
        fig.add_trace(
            go.Scatter(
                x=plot["stitched_timestamp"],
                y=plot[col],
                mode="lines",
                name=product,
                hovertemplate=f"{product}<br>t=%{{x}}<br>residual=%{{y:.4f}}<extra></extra>",
            )
        )
    fig.update_layout(title="Projection onto monotone-convex no-arb surface: residual by strike", height=560)
    fig.update_xaxes(title_text="stitched timestamp")
    fig.update_yaxes(title_text="raw call - clean call")
    return fig


def build_projection_ladder_figure(
    diagnostics: pd.DataFrame,
    markouts: pd.DataFrame,
) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            "Residual variance by projection stage",
            "Slow share and fast phi",
            "20-tick markout by stage and z bucket",
        ),
    )
    if diagnostics.empty:
        return fig
    diag = diagnostics.sort_values("projection_order")
    fig.add_trace(
        go.Bar(
            x=diag["stage"],
            y=diag["residual_variance"],
            name="residual variance",
            marker_color="#375a7f",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=diag["stage"],
            y=diag["slow_variance_share"],
            mode="lines+markers",
            name="slow share",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=diag["stage"],
            y=diag["fast_residual_ar1_phi"],
            mode="lines+markers",
            name="fast phi",
        ),
        row=1,
        col=2,
    )
    if not markouts.empty:
        heat = markouts[markouts["horizon"].eq(20)].copy()
        order = list(diag["stage"])
        pivot = heat.pivot_table(
            index="stage",
            columns="z_bucket",
            values="mean_future_delta",
            observed=False,
        ).reindex(order)
        if not pivot.empty:
            fig.add_trace(
                go.Heatmap(
                    z=pivot.to_numpy(dtype=float),
                    x=list(pivot.columns),
                    y=list(pivot.index),
                    colorscale="RdBu",
                    zmid=0.0,
                    hovertemplate="stage=%{y}<br>bucket=%{x}<br>mean=%{z:.5f}<extra></extra>",
                ),
                row=1,
                col=3,
            )
    fig.update_layout(title="Sequential projection scale: what each driver removes", height=610)
    fig.update_yaxes(title_text="variance", row=1, col=1)
    fig.update_yaxes(title_text="share / phi", row=1, col=2)
    return fig


def build_scale_band_figure(scale_diagnostics: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Variance share by causal time-scale band", "Band AR(1) persistence"),
    )
    if scale_diagnostics.empty:
        return fig
    for band, _lo, _hi in SCALE_BANDS:
        group = scale_diagnostics[scale_diagnostics["scale_band"].eq(band)]
        fig.add_trace(
            go.Bar(
                x=group["parent_signal"],
                y=group["variance_share_of_parent"],
                name=band,
                hovertemplate=f"{band}<br>%{{x}}<br>share=%{{y:.4f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )
    labels = scale_diagnostics["parent_signal"] + " | " + scale_diagnostics["scale_band"]
    fig.add_trace(
        go.Bar(
            x=scale_diagnostics["ar1_phi"],
            y=labels,
            orientation="h",
            name="AR(1) phi",
            marker_color="#5f6f52",
        ),
        row=1,
        col=2,
    )
    fig.update_layout(title="Causal scale decomposition of curvature residuals", height=620, barmode="stack")
    fig.update_yaxes(title_text="variance share", row=1, col=1)
    fig.update_xaxes(title_text="phi", row=1, col=2)
    return fig


def build_regime_markout_figure(regime_markouts: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("High-z fade markout, h=20", "Low-z fade markout, h=20"),
    )
    if regime_markouts.empty:
        return fig
    horizon = regime_markouts[regime_markouts["horizon"].eq(20)].copy()
    for col_idx, bucket in enumerate(["z > 2", "z < -2"], start=1):
        subset = horizon[horizon["z_bucket"].eq(bucket)].copy()
        if subset.empty:
            continue
        subset["label"] = subset["regime"] + " | " + subset["state"]
        subset = subset.sort_values("mean_future_delta")
        fig.add_trace(
            go.Bar(
                x=subset["mean_future_delta"],
                y=subset["label"],
                orientation="h",
                name=bucket,
                customdata=np.stack([subset["n"], subset["t_stat"]], axis=-1),
                hovertemplate=(
                    "%{y}<br>mean=%{x:.5f}<br>n=%{customdata[0]}"
                    "<br>t=%{customdata[1]:.2f}<extra></extra>"
                ),
            ),
            row=1,
            col=col_idx,
        )
    fig.update_layout(title="Regime-conditioned martingale test for GKW residual", height=720, showlegend=False)
    fig.update_xaxes(title_text="mean future delta", row=1, col=1)
    fig.update_xaxes(title_text="mean future delta", row=1, col=2)
    return fig


def build_noarb_portfolio_figure(noarb_summary: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Extreme residual future change, h=20", "Signed reversion score"),
    )
    if noarb_summary.empty:
        return fig
    ordered = noarb_summary.sort_values("strike")
    fig.add_trace(
        go.Bar(
            x=ordered["product"],
            y=ordered["positive_extreme_future_20_delta"],
            name="positive residual z > 2",
            marker_color="#bc4b51",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=ordered["product"],
            y=ordered["negative_extreme_future_20_delta"],
            name="negative residual z < -2",
            marker_color="#2f7d6b",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=ordered["signed_reversion_score"],
            y=ordered["product"],
            orientation="h",
            name="signed score",
            marker_color="#375a7f",
        ),
        row=1,
        col=2,
    )
    fig.update_layout(title="Signed no-arbitrage residual portfolio decomposition", height=560)
    fig.update_yaxes(title_text="future residual delta", row=1, col=1)
    fig.update_xaxes(title_text="score", row=1, col=2)
    return fig


def _with_stitched_time(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    min_day = int(out["day"].min())
    out["stitched_timestamp"] = out["timestamp"] + (out["day"] - min_day) * 1_100_000
    return out


def _global_z(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    std = values.std(ddof=0)
    if not math.isfinite(float(std)) or std <= 1e-12:
        return values * np.nan
    return (values - values.mean()) / std


def run_pipeline(derived_dir: Path, suite_dir: Path, report_dir: Path) -> dict[str, object]:
    surface = pd.read_csv(derived_dir / "r4_surface_wide.csv.gz")
    quote_panel = build_quote_quality_panel(derived_dir)
    weight_summary = compute_static_weights(surface, quote_panel)
    weights = weight_summary.set_index("product")["hilbert_weight"]
    basis = weighted_gram_schmidt(RAW_BASIS, weights.loc[list(PRODUCTS)])
    panel = build_hilbert_panel(surface, quote_panel, weights, basis)
    diagnostics = build_slow_fast_diagnostics(panel)
    bucket_markouts = build_bucket_markouts(panel)
    spectrum = build_welch_spectrum(panel)
    top_bins = top_welch_bins(spectrum)
    regime_share = welch_regime_share(spectrum)
    projection_ladder_diagnostics = build_projection_ladder_diagnostics(panel)
    projection_ladder_markouts = build_projection_ladder_markouts(panel)
    scale_band_diagnostics = build_scale_band_diagnostics(panel)
    regime_conditioned_markouts = build_regime_conditioned_markouts(panel)
    noarb_portfolio_summary = build_noarb_portfolio_summary(panel, weights)
    outputs = write_artifacts(
        suite_dir,
        report_dir,
        panel,
        basis,
        weight_summary,
        diagnostics,
        bucket_markouts,
        spectrum,
        top_bins,
        regime_share,
        projection_ladder_diagnostics,
        projection_ladder_markouts,
        scale_band_diagnostics,
        regime_conditioned_markouts,
        noarb_portfolio_summary,
    )
    html_path = build_visual_report(
        suite_dir,
        outputs,
        panel,
        basis,
        weight_summary,
        diagnostics,
        bucket_markouts,
        spectrum,
        regime_share,
        projection_ladder_diagnostics,
        projection_ladder_markouts,
        scale_band_diagnostics,
        regime_conditioned_markouts,
        noarb_portfolio_summary,
    )
    summary = {
        "rows": int(panel.shape[0]),
        "weights": {row.product: float(row.hilbert_weight) for row in weight_summary.itertuples(index=False)},
        "html": str(html_path),
        "artifacts": {key: str(path) for key, path in outputs.items()},
    }
    (suite_dir / "artifacts" / "r4_hilbert_vev_projection_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    return summary


def main() -> int:
    args = parse_args()
    summary = run_pipeline(Path(args.derived_dir), Path(args.suite_dir), Path(args.report_dir))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
