"""Forward-return harness — annotates events with edge and two baselines.

Per-tick Δmid at each horizon is precomputed once, so per-event lookup is
O(horizons) rather than O(horizons × random_samples).

The random baseline is approximately the population median of same-
direction Δmid_h across the day; deterministic because we take the
median of the full valid sample pool (no sampling jitter).

The local baseline is the median of `direction × Δmid_h` over the
trailing 500-tick window at the event's tick, via a precomputed rolling
median.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.analyzer.events.book import build_book_df
from src.analyzer.events.schema import HORIZONS, RETURN_COLUMNS
from src.analyzer.events.types import TICK_TS


LOCAL_BASELINE_WINDOW_TICKS = 500


def _build_delta_frames(book: pd.DataFrame) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Return (ts_arr, {h: delta_mid_h_per_tick}).

    `delta_mid_h_per_tick[k]` is `mid[t_k + h*TICK_TS] - mid[t_k]`, or NaN
    when the future timestamp is off the book's right edge.
    """
    b = book.sort_values("timestamp").reset_index(drop=True)
    ts_arr = b["timestamp"].to_numpy()
    mid_arr = b["mid"].to_numpy().astype("float64")
    return ts_arr, _delta_per_horizon(ts_arr, mid_arr)


def _delta_per_horizon(ts_arr: np.ndarray, series: np.ndarray) -> dict[int, np.ndarray]:
    """Forward Δseries_h at each horizon, same semantics as _build_delta_frames."""
    per_h: dict[int, np.ndarray] = {}
    n = len(ts_arr)
    if n == 0:
        return {h: np.empty(0, dtype="float64") for h in HORIZONS}
    arr = series.astype("float64")
    for h in HORIZONS:
        h_ts = h * TICK_TS
        future_ts = ts_arr + h_ts
        fut_idx = np.searchsorted(ts_arr, future_ts, side="right") - 1
        off_edge = future_ts > ts_arr[-1]
        fut_idx_clipped = np.clip(fut_idx, 0, n - 1)
        future_val = arr[fut_idx_clipped]
        delta = future_val - arr
        delta[off_edge] = np.nan
        delta[~np.isfinite(arr)] = np.nan
        delta[~np.isfinite(future_val) & ~off_edge] = np.nan
        per_h[h] = delta
    return per_h


def _population_medians(
    delta_per_h: dict[int, np.ndarray]
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], float]]:
    """Per-(direction, horizon) random-baseline median + std.

    direction in {+1, -1, 0}. The std is the full-distribution scale of
    `direction × Δmid_h` over the day — i.e. the natural price-noise scale
    at that horizon. Used as the denominator of the effect size.
    """
    medians: dict[tuple[int, int], float] = {}
    stds: dict[tuple[int, int], float] = {}
    for h, arr in delta_per_h.items():
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            pos_med = neg_med = abs_med = float("nan")
            pos_std = neg_std = abs_std = float("nan")
        else:
            pos_med = float(np.median(finite))
            neg_med = -pos_med
            abs_med = float(np.median(np.abs(finite)))
            pos_std = float(np.std(finite, ddof=0))
            neg_std = pos_std
            abs_std = float(np.std(np.abs(finite), ddof=0))
        medians[(1, h)] = pos_med
        medians[(-1, h)] = neg_med
        medians[(0, h)] = abs_med
        stds[(1, h)] = pos_std
        stds[(-1, h)] = neg_std
        stds[(0, h)] = abs_std
    return medians, stds


def _rolling_local_medians(
    delta_per_h: dict[int, np.ndarray], window_ticks: int
) -> dict[int, dict[int, pd.Series]]:
    """For each horizon, return a dict {direction: rolling_median_series}.

    Indexed by book-row position. Used to map event.ts → book_idx → local baseline.
    """
    per_h_dir: dict[int, dict[int, pd.Series]] = {}
    for h, arr in delta_per_h.items():
        s = pd.Series(arr, dtype="float64")
        pos_series = s.rolling(window=window_ticks, min_periods=2).median()
        neg_series = -pos_series
        abs_series = s.abs().rolling(window=window_ticks, min_periods=2).median()
        per_h_dir[h] = {1: pos_series, -1: neg_series, 0: abs_series}
    return per_h_dir


def annotate(
    events_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    symbol: str | None = None,
) -> pd.DataFrame:
    """Return ``events_df`` with 18 forward-return/baseline columns added."""
    out = events_df.copy()
    for col in RETURN_COLUMNS:
        out[col] = np.nan
    if out.empty:
        return out

    px = prices_df
    if symbol is not None and "product" in px.columns:
        px = px[px["product"] == symbol]
    book = build_book_df(px)
    if book.empty:
        return out

    ts_arr, delta_per_h = _build_delta_frames(book)
    rand_med, rand_std = _population_medians(delta_per_h)
    local_med = _rolling_local_medians(delta_per_h, LOCAL_BASELINE_WINDOW_TICKS)

    ev_ts = out["timestamp"].to_numpy()
    ev_dir = out["direction"].to_numpy()

    # Map each event timestamp to the nearest prior-or-equal book row.
    ev_idx_in_book = np.searchsorted(ts_arr, ev_ts, side="right") - 1
    ev_idx_in_book = np.clip(ev_idx_in_book, 0, len(ts_arr) - 1)

    for h in HORIZONS:
        delta_h = delta_per_h[h]
        # Edge per event: index into delta_h by the book row, sign by direction,
        # absolute when direction=0.
        raw = delta_h[ev_idx_in_book]
        edge_vals = np.where(ev_dir == 0, np.abs(raw), ev_dir * raw)
        out[f"edge_{h}"] = edge_vals.astype("float64")

        # Random baseline: lookup by (direction, h).
        rand_vals = np.array([rand_med[(int(d), h)] for d in ev_dir], dtype="float64")
        std_vals = np.array([rand_std[(int(d), h)] for d in ev_dir], dtype="float64")
        out[f"base_rand_{h}"] = rand_vals
        out[f"base_rand_std_{h}"] = std_vals

        # Local baseline: per-direction rolling-median series indexed by book row.
        pos_arr = local_med[h][1].to_numpy()
        neg_arr = local_med[h][-1].to_numpy()
        abs_arr = local_med[h][0].to_numpy()
        local_vals = np.where(
            ev_dir == 0,
            abs_arr[ev_idx_in_book],
            np.where(ev_dir > 0, pos_arr[ev_idx_in_book], neg_arr[ev_idx_in_book]),
        )
        out[f"base_local_{h}"] = local_vals.astype("float64")

    # -- Wall-mid forward returns (direction-signed, no baselines) ----------
    if "wall_mid" in book.columns:
        wm_arr = book["wall_mid"].to_numpy().astype("float64")
        if np.isfinite(wm_arr).any():
            delta_wm_per_h = _delta_per_horizon(ts_arr, wm_arr)
            for h in HORIZONS:
                raw = delta_wm_per_h[h][ev_idx_in_book]
                edge_vals = np.where(ev_dir == 0, np.abs(raw), ev_dir * raw)
                out[f"edge_{h}_wm"] = edge_vals.astype("float64")

    return out
