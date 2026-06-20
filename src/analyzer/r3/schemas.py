"""Canonical Round 3 research schemas.

The R3 layer deliberately keeps base facts, features, events, studies, and
candidate specs separate.  This makes downstream research harder to leak and
keeps live-strategy distillation auditable.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from src.options.r3 import (
    R3_AUX_PRODUCT,
    R3_OPTION_PRODUCTS,
    R3_UNDERLYING_PRODUCT,
)

R3_MARKET_TAPE_COLUMNS: tuple[str, ...] = (
    "day",
    "timestamp",
    "product",
    "product_family",
    "strike",
    "strike_bucket",
    "side",
    "bid_price_1",
    "bid_volume_1",
    "bid_price_2",
    "bid_volume_2",
    "bid_price_3",
    "bid_volume_3",
    "ask_price_1",
    "ask_volume_1",
    "ask_price_2",
    "ask_volume_2",
    "ask_price_3",
    "ask_volume_3",
    "best_bid",
    "best_ask",
    "mid",
    "spread",
    "depth_bid_l1",
    "depth_ask_l1",
    "depth_bid_total_l3",
    "depth_ask_total_l3",
    "wall_bid_raw",
    "wall_ask_raw",
    "wall_mid_raw",
    "wall_mid_available",
    "profit_and_loss",
    "source_file",
    "created_by_version",
)

R3_TRADE_COLUMNS: tuple[str, ...] = (
    "day",
    "timestamp",
    "symbol",
    "price",
    "quantity",
    "buyer",
    "seller",
    "aggressor_side",
    "is_fresh",
    "sequence",
    "source_file",
)

R3_OPTION_CHAIN_COLUMNS: tuple[str, ...] = (
    "day",
    "timestamp",
    "product",
    "underlying_mid",
    "aux_mid",
    "strike",
    "strike_bucket",
    "side",
    "tte",
    "bid",
    "ask",
    "mid",
    "spread",
    "depth_bid",
    "depth_ask",
    "intrinsic",
    "time_value",
    "parity_edge",
    "moneyness",
    "iv",
    "iv_solver_status",
    "iv_iterations",
    "iv_low_vega",
    "iv_boundary",
    "iv_price_error",
    "delta",
    "gamma",
    "theta",
    "vega",
    "vanna",
    "charm",
    "smile_residual",
    "fit_quality",
    "last_trade_price",
    "last_trade_qty",
    "last_trade_side",
)

R3_FEATURE_KEY_COLUMNS: tuple[str, ...] = ("day", "timestamp", "product")

R3_BOOK_FEATURE_COLUMNS: tuple[str, ...] = R3_MARKET_TAPE_COLUMNS + (
    "trade_volume",
    "trade_vwap",
    "tail_zero_event",
    "tail_zero_event_strength",
    "tail_zero_last_strength",
    "tail_zero_linked_count",
    "tail_zero_last_linked_count",
    "tail_zero_tail_qty",
    "tail_zero_age_ticks",
    "tail_zero_hot",
    "tail_zero_cooling",
    "tail_zero_recent",
    "tail_zero_window",
    "return_1",
    "return_2",
    "return_5",
    "return_10",
    "return_20",
    "return_50",
    "return_100",
    "spread_z_50",
    "order_book_imbalance",
    "depth_imbalance_l1",
    "wall_mid_ffill",
    "wall_mid_age_ticks",
    "wall_mid_is_carried",
    "distance_from_wall_mid",
    "ema5",
    "ema10",
    "ema30",
    "ma10",
    "ma30",
    "wma10",
    "dema10",
    "tema10",
    "dma5_30",
    "tma10",
    "tsf10",
    "rolling_vol_30",
    "bar_range",
    "atr_30",
    "volume_z_50",
    "distance_from_vwap",
    "distance_from_rolling_mean_30",
    "ma_slope_10",
    "ma_spread_10_30",
    "rolling_return_autocorr_50",
    "time_bucket",
    "session_flag",
    "overnight_gap",
)

R3_BOOK_FEATURE_OPTION_COLUMNS: tuple[str, ...] = (
    "moneyness",
    "intrinsic",
    "time_value",
    "parity_edge",
    "iv",
    "iv_solver_status",
    "iv_low_vega",
    "iv_boundary",
    "delta",
    "gamma",
    "theta",
    "vega",
    "vanna",
    "charm",
    "smile_residual",
    "fit_quality",
)

R3_BOOK_FEATURE_CROSS_COLUMNS: tuple[str, ...] = (
    "cross_ve_mid",
    "cross_ve_return_1_lag1",
    "cross_ve_return_1_lag5",
    "cross_ve_return_1_lag10",
    "cross_hydrogel_mid",
    "cross_hydrogel_return_1_lag1",
    "cross_hydrogel_return_1_lag5",
    "cross_hydrogel_return_1_lag10",
    "distance_from_ve_mid",
    "distance_from_hydrogel_mid",
)

R3_EVENT_COLUMNS: tuple[str, ...] = (
    "event_id",
    "day",
    "timestamp",
    "event_family",
    "event_name",
    "source_detector",
    "source_schema",
    "primary_product",
    "secondary_product",
    "product_family",
    "strike",
    "strike_bucket",
    "side",
    "direction",
    "strength",
    "trigger_price",
    "ref_price",
    "is_executable",
    "executable_side",
    "executable_price",
    "executable_qty",
    "spread",
    "depth_bid",
    "depth_ask",
    "wall_mid",
    "wall_mid_is_carried",
    "context_json",
    "feature_snapshot_id",
    "source_row_id",
    "created_by_version",
)

R3_EVENT_STUDY_COLUMNS: tuple[str, ...] = (
    "event_id",
    "target_product",
    "horizon",
    "target_mid_at_event",
    "future_mid",
    "future_return",
    "future_spread",
    "future_wall_mid",
    "markout_bid",
    "markout_ask",
    "markout_mid",
    "baseline_random_mean",
    "baseline_random_std",
    "baseline_local_mean",
    "baseline_local_std",
    "hit_rate_bucket",
    "sample_count",
    "day_split",
    "executable_at_event",
    "liquidity_available",
    "study_version",
)

REQUIRED_CANDIDATE_FIELDS: tuple[str, ...] = (
    "candidate_id",
    "candidate_family",
    "products",
    "entry_predicate",
    "exit_predicate",
    "features_used",
    "live_availability_proof",
    "event_filters",
    "execution_style",
    "risk_caps",
    "position_limits",
    "disabled_when",
    "evaluator",
    "validation_windows",
    "metrics",
    "parent_event_ids",
    "parent_study_ids",
    "created_by_version",
)

CREATED_BY_VERSION = "r3-research-v1"


def strike_from_product(product: str | None) -> int | None:
    """Return the VEV strike parsed from a product symbol, if present."""
    if not product:
        return None
    text = str(product)
    if not text.startswith("VEV_"):
        return None
    try:
        return int(text.split("_", 1)[1])
    except (IndexError, ValueError):
        return None


def strike_bucket(strike: int | float | None, *, is_multi: bool = False) -> str | None:
    """Classify a VEV strike into the canonical R3 bucket."""
    if is_multi:
        return "multi"
    if strike is None or (isinstance(strike, float) and math.isnan(strike)):
        return "unknown"
    s = int(strike)
    if s <= 4500:
        return "deep_itm"
    if 4501 <= s < 5000:
        return "lower_transition"
    if 5000 <= s <= 5200:
        return "near_money_active"
    if 5201 <= s < 5400:
        return "upper_transition"
    if 5400 <= s < 6000:
        return "far_otm_active"
    if s >= 6000:
        return "zero_quote_far_otm"
    return "unknown"


def product_family(product: str | None) -> str:
    """Return the R3 product family used by research artifacts."""
    if product == R3_AUX_PRODUCT:
        return "hydrogel"
    if product == R3_UNDERLYING_PRODUCT:
        return "ve"
    if product in R3_OPTION_PRODUCTS or strike_from_product(product) is not None:
        return "vev"
    return "unknown"


def option_side(product: str | None) -> str | None:
    """R3 vouchers are calls; non-options have no side."""
    return "C" if strike_from_product(product) is not None else None


def canonical_json(value: Any) -> str:
    """Stable JSON representation for IDs and context payloads."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def context_hash(context: Mapping[str, Any] | str | None) -> str:
    """Hash context for event-ID construction."""
    if context is None:
        payload = ""
    elif isinstance(context, str):
        payload = context
    else:
        payload = canonical_json(context)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def stable_event_id(
    *,
    day: int,
    timestamp: int,
    event_family: str,
    event_name: str,
    primary_product: str | None,
    secondary_product: str | None,
    direction: int,
    source_detector: str,
    context: Mapping[str, Any] | str | None,
) -> str:
    """Build the canonical 16-character R3 event ID."""
    key = "|".join(
        [
            str(int(day)),
            str(int(timestamp)),
            event_family or "",
            event_name or "",
            primary_product or "",
            secondary_product or "",
            str(int(direction)),
            source_detector or "",
            context_hash(context),
        ]
    )
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def ensure_columns(df: pd.DataFrame, columns: Sequence[str], *, table: str) -> None:
    """Raise a clear error if a table is missing required columns."""
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{table} missing required columns: {missing}")


def reorder_columns(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Return required columns first, preserving any extras at the end."""
    ordered = [col for col in columns if col in df.columns]
    extras = [col for col in df.columns if col not in ordered]
    return df[ordered + extras].copy()


def validate_market_tape(df: pd.DataFrame) -> None:
    ensure_columns(df, R3_MARKET_TAPE_COLUMNS, table="r3_market_tape")
    dup = df.duplicated(["day", "timestamp", "product"])
    if bool(dup.any()):
        raise ValueError("r3_market_tape has duplicate day/timestamp/product rows")


def validate_trades(df: pd.DataFrame) -> None:
    ensure_columns(df, R3_TRADE_COLUMNS, table="r3_trades")


def validate_option_chain(df: pd.DataFrame) -> None:
    ensure_columns(df, R3_OPTION_CHAIN_COLUMNS, table="r3_option_chain")
    dup = df.duplicated(["day", "timestamp", "product"])
    if bool(dup.any()):
        raise ValueError("r3_option_chain has duplicate day/timestamp/product rows")


def validate_book_features(
    df: pd.DataFrame,
    *,
    require_option_fields: bool = False,
    require_cross_product_fields: bool = False,
) -> None:
    ensure_columns(df, R3_BOOK_FEATURE_COLUMNS, table="r3_book_features")
    if require_option_fields:
        ensure_columns(df, R3_BOOK_FEATURE_OPTION_COLUMNS, table="r3_book_features")
    if require_cross_product_fields:
        ensure_columns(df, R3_BOOK_FEATURE_CROSS_COLUMNS, table="r3_book_features")
    dup = df.duplicated(["day", "timestamp", "product"])
    if bool(dup.any()):
        raise ValueError("r3_book_features has duplicate day/timestamp/product rows")


def validate_events(df: pd.DataFrame) -> None:
    ensure_columns(df, R3_EVENT_COLUMNS, table="r3_events")
    dup = df.duplicated(["event_id"])
    if bool(dup.any()):
        raise ValueError("r3_events has duplicate event_id rows")


def validate_event_studies(df: pd.DataFrame) -> None:
    ensure_columns(df, R3_EVENT_STUDY_COLUMNS, table="r3_event_studies")


def validate_candidate_spec(spec: Mapping[str, Any]) -> None:
    missing = [field for field in REQUIRED_CANDIDATE_FIELDS if field not in spec]
    if missing:
        raise ValueError(f"candidate spec missing fields: {missing}")
    if not spec.get("candidate_id"):
        raise ValueError("candidate spec requires non-empty candidate_id")
    if not spec.get("features_used") and spec.get("candidate_family") != "no_trade_filter":
        raise ValueError("candidate spec requires features_used unless it is a no_trade_filter")
    if spec.get("execution_style") not in {
        "passive_quote",
        "inside_spread_quote",
        "aggressive_take",
        "no_trade_filter",
    }:
        raise ValueError(f"unsupported execution_style: {spec.get('execution_style')}")
