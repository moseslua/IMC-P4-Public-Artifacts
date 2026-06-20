"""Event-study and markout helpers for Round 3 research."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.analyzer.r3.schemas import (
    CREATED_BY_VERSION,
    R3_EVENT_STUDY_COLUMNS,
    reorder_columns,
)

DEFAULT_HORIZONS: tuple[int, ...] = (1, 2, 5, 10, 20, 50, 100, 300, 1000)


@dataclass(frozen=True, slots=True)
class _BookArrays:
    timestamps: np.ndarray
    mid: np.ndarray
    spread: np.ndarray
    wall_mid: np.ndarray
    best_bid: np.ndarray
    best_ask: np.ndarray


def _book_arrays(book: pd.DataFrame) -> _BookArrays:
    ordered = book.sort_values("timestamp").reset_index(drop=True)
    return _BookArrays(
        timestamps=ordered["timestamp"].to_numpy(dtype="int64"),
        mid=pd.to_numeric(ordered["mid"], errors="coerce").to_numpy(dtype="float64"),
        spread=pd.to_numeric(ordered.get("spread"), errors="coerce").to_numpy(dtype="float64"),
        wall_mid=pd.to_numeric(ordered.get("wall_mid_raw"), errors="coerce").to_numpy(dtype="float64"),
        best_bid=pd.to_numeric(ordered.get("best_bid"), errors="coerce").to_numpy(dtype="float64"),
        best_ask=pd.to_numeric(ordered.get("best_ask"), errors="coerce").to_numpy(dtype="float64"),
    )


def _baseline_returns(arrays: _BookArrays, horizon: int) -> np.ndarray:
    if len(arrays.mid) <= horizon:
        return np.array([], dtype="float64")
    return arrays.mid[horizon:] - arrays.mid[:-horizon]


def _bucket_value(value: object, breaks: tuple[float, float], labels: tuple[str, str, str]) -> str | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    if x < breaks[0]:
        return labels[0]
    if x <= breaks[1]:
        return labels[1]
    return labels[2]


def _feature_lookup(features: pd.DataFrame | None) -> dict[tuple[int, int, str], dict[str, object]]:
    if features is None or features.empty:
        return {}
    feature_cols = [
        "spread_z_50",
        "rolling_vol_30",
        "wall_mid_is_carried",
        "moneyness",
        "strike_bucket",
        "iv_solver_status",
        "time_bucket",
        "order_book_imbalance",
    ]
    present = ["day", "timestamp", "product"] + [col for col in feature_cols if col in features.columns]
    return {
        (int(row.day), int(row.timestamp), str(row.product)): {
            col: getattr(row, col)
            for col in present
            if col not in {"day", "timestamp", "product"}
        }
        for row in features[present].itertuples(index=False)
    }


def _event_targets(event: object) -> list[str]:
    primary = getattr(event, "primary_product")
    secondary = getattr(event, "secondary_product", None)
    targets: list[str] = []
    context = getattr(event, "context_json", None)
    if context:
        if isinstance(context, str):
            try:
                context = json.loads(context)
            except json.JSONDecodeError:
                context = {}
        if isinstance(context, dict):
            context_targets = context.get("target_products")
            if isinstance(context_targets, list):
                targets.extend(str(product) for product in context_targets if product)
    if targets:
        return list(dict.fromkeys(targets))
    if primary not in (None, "", "VEV_CHAIN"):
        targets.append(str(primary))
    if secondary not in (None, "", "nan") and not (isinstance(secondary, float) and math.isnan(secondary)):
        targets.append(str(secondary))
    if not targets and primary:
        targets.append(str(primary))
    return list(dict.fromkeys(targets))


def build_event_studies(
    events: pd.DataFrame,
    market_tape: pd.DataFrame,
    *,
    features: pd.DataFrame | None = None,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
) -> pd.DataFrame:
    """Attach multi-horizon markouts, feature regimes, and baselines."""
    if events.empty:
        return pd.DataFrame(columns=R3_EVENT_STUDY_COLUMNS)
    rows: list[dict[str, object]] = []
    tape = market_tape.sort_values(["day", "product", "timestamp"]).reset_index(drop=True)
    books = {
        (int(day), str(product)): _book_arrays(grp)
        for (day, product), grp in tape.groupby(["day", "product"], sort=False)
    }
    baseline_cache: dict[tuple[int, str, int], np.ndarray] = {}
    features_by_key = _feature_lookup(features)

    for event in events.itertuples(index=False):
        event_ts = int(getattr(event, "timestamp"))
        primary_product = str(getattr(event, "primary_product"))
        event_direction = int(getattr(event, "direction", 0) or 0)
        executable_side = getattr(event, "executable_side", None)
        for target_product in _event_targets(event):
            key = (int(getattr(event, "day")), target_product)
            arrays = books.get(key)
            if arrays is None or len(arrays.timestamps) == 0:
                continue
            current_idx = int(np.searchsorted(arrays.timestamps, event_ts, side="left"))
            if current_idx >= len(arrays.timestamps):
                continue
            current_mid = float(arrays.mid[current_idx])
            context = features_by_key.get((key[0], event_ts, target_product), {})
            for horizon in horizons:
                cache_key = (key[0], key[1], horizon)
                if cache_key not in baseline_cache:
                    baseline_cache[cache_key] = _baseline_returns(arrays, horizon)
                baseline = baseline_cache[cache_key]
                target_ts = event_ts + int(horizon) * 100
                future_idx = int(np.searchsorted(arrays.timestamps, target_ts, side="left"))
                has_future = future_idx < len(arrays.timestamps)
                future_mid = math.nan if not has_future else float(arrays.mid[future_idx])
                future_return = math.nan if not has_future else future_mid - current_mid
                executable_price = getattr(event, "executable_price", None)
                is_tradeable_target = target_product == primary_product
                if executable_price is None or pd.isna(executable_price):
                    markout_mid = future_return if event_direction == 0 else event_direction * future_return
                    markout_bid = math.nan
                    markout_ask = math.nan
                elif not is_tradeable_target:
                    markout_mid = future_return if event_direction == 0 else event_direction * future_return
                    markout_bid = math.nan
                    markout_ask = math.nan
                else:
                    px = float(executable_price)
                    if executable_side == "sell":
                        markout_mid = math.nan if not has_future else px - future_mid
                        markout_bid = math.nan if not has_future else float(arrays.best_bid[current_idx]) - future_mid
                        markout_ask = math.nan if not has_future else float(arrays.best_ask[current_idx]) - future_mid
                    else:
                        markout_mid = math.nan if not has_future else future_mid - px
                        markout_bid = math.nan if not has_future else future_mid - float(arrays.best_bid[current_idx])
                        markout_ask = math.nan if not has_future else future_mid - float(arrays.best_ask[current_idx])

                clean_baseline = baseline[np.isfinite(baseline)]
                base_mean = float(clean_baseline.mean()) if len(clean_baseline) else math.nan
                base_std = float(clean_baseline.std(ddof=0)) if len(clean_baseline) else math.nan
                local_start = max(0, current_idx - 50)
                local_end = min(len(arrays.mid), current_idx + 51)
                local_mid = arrays.mid[local_start:local_end]
                if len(local_mid) > horizon:
                    local_returns = local_mid[horizon:] - local_mid[:-horizon]
                    local_returns = local_returns[np.isfinite(local_returns)]
                else:
                    local_returns = np.array([], dtype="float64")
                local_mean = float(local_returns.mean()) if len(local_returns) else math.nan
                local_std = float(local_returns.std(ddof=0)) if len(local_returns) else math.nan

                rows.append(
                    {
                        "event_id": getattr(event, "event_id"),
                        "target_product": target_product,
                        "horizon": int(horizon),
                        "target_mid_at_event": current_mid,
                        "future_mid": future_mid,
                        "future_return": future_return,
                        "future_spread": math.nan if not has_future else float(arrays.spread[future_idx]),
                        "future_wall_mid": math.nan if not has_future else float(arrays.wall_mid[future_idx]),
                        "markout_bid": markout_bid,
                        "markout_ask": markout_ask,
                        "markout_mid": markout_mid,
                        "baseline_random_mean": base_mean,
                        "baseline_random_std": base_std,
                        "baseline_local_mean": local_mean,
                        "baseline_local_std": local_std,
                        "hit_rate_bucket": "positive" if future_return > 0 else "negative" if future_return < 0 else "flat",
                        "sample_count": 1,
                        "day_split": f"day_{key[0]}",
                        "executable_at_event": bool(getattr(event, "is_executable", False)) and is_tradeable_target,
                        "liquidity_available": bool(
                            np.isfinite(arrays.best_bid[current_idx]) and np.isfinite(arrays.best_ask[current_idx])
                        ),
                        "study_version": CREATED_BY_VERSION,
                        "spread_regime": _bucket_value(
                            context.get("spread_z_50"),
                            (-1.0, 1.0),
                            ("tight", "normal", "wide"),
                        ),
                        "vol_regime": _bucket_value(
                            context.get("rolling_vol_30"),
                            (1.0, 3.0),
                            ("low", "normal", "high"),
                        ),
                        "wall_mid_is_carried": context.get("wall_mid_is_carried"),
                        "moneyness": context.get("moneyness"),
                        "strike_bucket": context.get("strike_bucket"),
                        "iv_solver_status": context.get("iv_solver_status"),
                        "time_bucket": context.get("time_bucket"),
                        "order_book_imbalance": context.get("order_book_imbalance"),
                    }
                )
    if not rows:
        return pd.DataFrame(columns=R3_EVENT_STUDY_COLUMNS)
    return reorder_columns(pd.DataFrame(rows), R3_EVENT_STUDY_COLUMNS)


def summarize_event_studies(studies: pd.DataFrame) -> pd.DataFrame:
    """Return an event-id scorecard by event and horizon."""
    if studies.empty:
        return pd.DataFrame()
    return (
        studies.groupby(["event_id", "target_product", "horizon"], as_index=False)
        .agg(
            sample_count=("future_return", "count"),
            mean_return=("future_return", "mean"),
            median_return=("future_return", "median"),
            hit_rate=("future_return", lambda s: float((s > 0).mean()) if len(s) else math.nan),
            mean_markout=("markout_mid", "mean"),
            baseline_mean=("baseline_random_mean", "mean"),
        )
        .sort_values(["horizon", "mean_markout"], ascending=[True, False])
    )


def summarize_event_families(studies: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Return a compact scorecard by event family/name/regime."""
    if studies.empty or events.empty:
        return pd.DataFrame()
    joined = studies.merge(
        events[["event_id", "event_family", "event_name", "primary_product"]],
        on="event_id",
        how="left",
    )
    group_cols = [
        "event_family",
        "event_name",
        "target_product",
        "horizon",
        "day_split",
        "strike_bucket",
        "iv_solver_status",
        "spread_regime",
        "vol_regime",
    ]
    present = [col for col in group_cols if col in joined.columns]
    return (
        joined.groupby(present, dropna=False, as_index=False)
        .agg(
            sample_count=("markout_mid", "count"),
            mean_markout=("markout_mid", "mean"),
            median_markout=("markout_mid", "median"),
            hit_rate=("future_return", lambda s: float((s > 0).mean()) if len(s) else math.nan),
            executable_ratio=("executable_at_event", "mean"),
            baseline_mean=("baseline_random_mean", "mean"),
        )
        .sort_values(["horizon", "mean_markout"], ascending=[True, False])
    )
