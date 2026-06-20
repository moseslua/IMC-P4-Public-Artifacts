"""Extremum-based detectors: daily running min/max + near-extremum variants."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.analyzer.events.common import emit_frame
from src.analyzer.events.direction import mid_at_trade
from src.analyzer.events.registry import register
from src.analyzer.events.types import DayFrame


NEAR_DEFAULT_N = 50  # ticks — default neighborhood for near-extremum detectors


def _running_extremes(book_df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return (running_min, running_max) of mid over the book frame."""
    mid = book_df["mid"].astype("float64")
    return mid.cummin(), mid.cummax()


def _mid_series_by_ts(book_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    arr = book_df.sort_values("timestamp")
    return arr["timestamp"].to_numpy(), arr["mid"].to_numpy()


def _extremum_at_trade(trades_df: pd.DataFrame, book_df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Per-trade running min and max up to the trade's tick (inclusive)."""
    if trades_df.empty:
        empty = pd.Series(dtype="float64")
        return empty, empty
    ts_arr, mid_arr = _mid_series_by_ts(book_df)
    run_min = np.minimum.accumulate(np.where(np.isfinite(mid_arr), mid_arr, np.inf))
    run_max = np.maximum.accumulate(np.where(np.isfinite(mid_arr), mid_arr, -np.inf))
    idx = np.searchsorted(ts_arr, trades_df["timestamp"].to_numpy(), side="right") - 1
    idx = np.clip(idx, 0, len(ts_arr) - 1)
    rmin = pd.Series(run_min[idx], index=trades_df.index, dtype="float64")
    rmax = pd.Series(run_max[idx], index=trades_df.index, dtype="float64")
    # Replace ±inf (no valid mid seen) with NaN for downstream safety.
    rmin = rmin.where(np.isfinite(rmin), np.nan)
    rmax = rmax.where(np.isfinite(rmax), np.nan)
    return rmin, rmax


@register("daily_extreme_buy")
def detect_daily_extreme_buy(day: DayFrame) -> pd.DataFrame:
    if day.trades_df is None or day.trades_df.empty:
        return emit_frame([], day)
    tr = day.trades_df
    run_min, _ = _extremum_at_trade(tr, day.book_df)
    mids = mid_at_trade(tr, day.book_df)
    rows: list[dict] = []
    for i, row in tr.reset_index(drop=True).iterrows():
        rmin = run_min.iloc[i]
        px = float(row["price"])
        if np.isfinite(rmin) and px <= rmin + 1e-9:  # ≤ running min (ties allowed)
            rows.append(
                {
                    "timestamp": int(row["timestamp"]),
                    "detector": "daily_extreme_buy",
                    "direction": 1,
                    "price": px,
                    "mid": float(mids.iloc[i]),
                    "meta_json": json.dumps({"qty": int(row["quantity"]), "run_min": float(rmin)}),
                }
            )
    return emit_frame(rows, day)


@register("daily_extreme_sell")
def detect_daily_extreme_sell(day: DayFrame) -> pd.DataFrame:
    if day.trades_df is None or day.trades_df.empty:
        return emit_frame([], day)
    tr = day.trades_df
    _, run_max = _extremum_at_trade(tr, day.book_df)
    mids = mid_at_trade(tr, day.book_df)
    rows: list[dict] = []
    for i, row in tr.reset_index(drop=True).iterrows():
        rmax = run_max.iloc[i]
        px = float(row["price"])
        if np.isfinite(rmax) and px >= rmax - 1e-9:
            rows.append(
                {
                    "timestamp": int(row["timestamp"]),
                    "detector": "daily_extreme_sell",
                    "direction": -1,
                    "price": px,
                    "mid": float(mids.iloc[i]),
                    "meta_json": json.dumps({"qty": int(row["quantity"]), "run_max": float(rmax)}),
                }
            )
    return emit_frame(rows, day)


@register("near_extreme_buy")
def detect_near_extreme_buy(day: DayFrame, n_ticks: int = NEAR_DEFAULT_N) -> pd.DataFrame:
    if day.trades_df is None or day.trades_df.empty:
        return emit_frame([], day)
    tr = day.trades_df
    run_min, _ = _extremum_at_trade(tr, day.book_df)
    mids = mid_at_trade(tr, day.book_df)
    rows: list[dict] = []
    for i, row in tr.reset_index(drop=True).iterrows():
        rmin = run_min.iloc[i]
        px = float(row["price"])
        if not np.isfinite(rmin):
            continue
        distance = px - rmin
        if 0 <= distance <= n_ticks:
            rows.append(
                {
                    "timestamp": int(row["timestamp"]),
                    "detector": "near_extreme_buy",
                    "direction": 1,
                    "price": px,
                    "mid": float(mids.iloc[i]),
                    "meta_json": json.dumps(
                        {"qty": int(row["quantity"]), "distance_from_extreme": float(distance)}
                    ),
                }
            )
    return emit_frame(rows, day)


@register("near_extreme_sell")
def detect_near_extreme_sell(day: DayFrame, n_ticks: int = NEAR_DEFAULT_N) -> pd.DataFrame:
    if day.trades_df is None or day.trades_df.empty:
        return emit_frame([], day)
    tr = day.trades_df
    _, run_max = _extremum_at_trade(tr, day.book_df)
    mids = mid_at_trade(tr, day.book_df)
    rows: list[dict] = []
    for i, row in tr.reset_index(drop=True).iterrows():
        rmax = run_max.iloc[i]
        px = float(row["price"])
        if not np.isfinite(rmax):
            continue
        distance = rmax - px
        if 0 <= distance <= n_ticks:
            rows.append(
                {
                    "timestamp": int(row["timestamp"]),
                    "detector": "near_extreme_sell",
                    "direction": -1,
                    "price": px,
                    "mid": float(mids.iloc[i]),
                    "meta_json": json.dumps(
                        {"qty": int(row["quantity"]), "distance_from_extreme": float(distance)}
                    ),
                }
            )
    return emit_frame(rows, day)
