"""Trade-property detectors: size-quantile, level-sweep, volume-cluster, anchor."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.analyzer.events.common import emit_frame
from src.analyzer.events.direction import infer_trade_direction, mid_at_trade
from src.analyzer.events.registry import register
from src.analyzer.events.types import DayFrame

ANCHOR_PRICE = 10000.0
CLUSTER_N_DEFAULT = 5
CLUSTER_WINDOW_TS_DEFAULT = 200 * 100  # 200 ticks × 100 ts/tick
SIZE_QUANTILE_DEFAULT = 0.90


@register("size_quantile_top")
def detect_size_quantile_top(
    day: DayFrame, quantile: float = SIZE_QUANTILE_DEFAULT
) -> pd.DataFrame:
    if day.trades_df is None or day.trades_df.empty:
        return emit_frame([], day)
    tr = day.trades_df.reset_index(drop=True)
    q_threshold = float(tr["quantity"].quantile(quantile))
    dirs = infer_trade_direction(tr, day.book_df)
    mids = mid_at_trade(tr, day.book_df)
    rows: list[dict] = []
    for i, row in tr.iterrows():
        qty = int(row["quantity"])
        if qty < q_threshold:
            continue
        rows.append(
            {
                "timestamp": int(row["timestamp"]),
                "detector": "size_quantile_top",
                "direction": int(dirs.iloc[i]),
                "price": float(row["price"]),
                "mid": float(mids.iloc[i]),
                "meta_json": json.dumps(
                    {"qty": qty, f"q{int(quantile*100)}": q_threshold}
                ),
            }
        )
    return emit_frame(rows, day)


@register("level_sweep")
def detect_level_sweep(day: DayFrame) -> pd.DataFrame:
    """Trade consumes the full L1 size posted at the aggressed side at t-1."""
    if day.trades_df is None or day.trades_df.empty:
        return emit_frame([], day)
    b = day.book_df.sort_values("timestamp").reset_index(drop=True)
    ts_arr = b["timestamp"].to_numpy()
    bid_px = b["best_bid"].to_numpy()
    ask_px = b["best_ask"].to_numpy()
    bid_sz = b["best_bid_size"].to_numpy()
    ask_sz = b["best_ask_size"].to_numpy()
    mid_arr = b["mid"].to_numpy()

    rows: list[dict] = []
    for _, row in day.trades_df.reset_index(drop=True).iterrows():
        t = int(row["timestamp"])
        idx_prior = np.searchsorted(ts_arr, t, side="left") - 1
        if idx_prior < 0:
            continue
        prior_bid = bid_px[idx_prior]
        prior_ask = ask_px[idx_prior]
        prior_bid_sz = int(bid_sz[idx_prior]) if np.isfinite(bid_sz[idx_prior]) else 0
        prior_ask_sz = int(ask_sz[idx_prior]) if np.isfinite(ask_sz[idx_prior]) else 0
        px = float(row["price"])
        qty = int(row["quantity"])

        direction = 0
        swept = 0
        if np.isfinite(prior_ask) and abs(px - prior_ask) < 1e-9 and qty == prior_ask_sz and qty > 0:
            direction = 1
            swept = prior_ask_sz
        elif np.isfinite(prior_bid) and abs(px - prior_bid) < 1e-9 and qty == prior_bid_sz and qty > 0:
            direction = -1
            swept = prior_bid_sz
        else:
            continue

        rows.append(
            {
                "timestamp": t,
                "detector": "level_sweep",
                "direction": direction,
                "price": px,
                "mid": float(mid_arr[idx_prior]) if np.isfinite(mid_arr[idx_prior]) else float("nan"),
                "meta_json": json.dumps({"swept_volume": swept, "qty": qty}),
            }
        )
    return emit_frame(rows, day)


@register("volume_cluster")
def detect_volume_cluster(
    day: DayFrame,
    min_trades: int = CLUSTER_N_DEFAULT,
    window_ts: int = CLUSTER_WINDOW_TS_DEFAULT,
) -> pd.DataFrame:
    """Fires at the FIRST tick of a cluster with >= min_trades trades at the
    same integer price within a rolling window of ``window_ts`` timestamps."""
    if day.trades_df is None or day.trades_df.empty:
        return emit_frame([], day)
    tr = day.trades_df.sort_values("timestamp").reset_index(drop=True)
    mids = mid_at_trade(tr, day.book_df)

    rows: list[dict] = []
    fired_keys: set[tuple[int, int]] = set()  # (cluster_price, cluster_start_ts)

    prices_int = tr["price"].round().astype("int64").to_numpy()
    ts_arr = tr["timestamp"].to_numpy()
    qty_arr = tr["quantity"].to_numpy()

    n = len(tr)
    for i in range(n):
        price_i = prices_int[i]
        ts_i = ts_arr[i]
        matches_j: list[int] = []
        for j in range(i, n):
            if ts_arr[j] - ts_i > window_ts:
                break
            if prices_int[j] == price_i:
                matches_j.append(j)
                if len(matches_j) >= min_trades:
                    key = (int(price_i), int(ts_i))
                    if key in fired_keys:
                        break
                    fired_keys.add(key)
                    total_vol = int(sum(qty_arr[k] for k in matches_j))
                    rows.append(
                        {
                            "timestamp": int(ts_i),
                            "detector": "volume_cluster",
                            "direction": 0,
                            "price": float(price_i),
                            "mid": float(mids.iloc[i]),
                            "meta_json": json.dumps(
                                {
                                    "cluster_price": int(price_i),
                                    "n_trades": len(matches_j),
                                    "total_volume": total_vol,
                                    "window_ts": int(window_ts),
                                }
                            ),
                        }
                    )
                    break
    return emit_frame(rows, day)


@register("anchor_contact")
def detect_anchor_contact(day: DayFrame, anchor: float = ANCHOR_PRICE) -> pd.DataFrame:
    if day.trades_df is None or day.trades_df.empty:
        return emit_frame([], day)
    tr = day.trades_df.reset_index(drop=True)
    mids = mid_at_trade(tr, day.book_df)
    rows: list[dict] = []
    for i, row in tr.iterrows():
        m = float(mids.iloc[i])
        if not np.isfinite(m) or abs(m - anchor) > 1e-9:
            continue
        rows.append(
            {
                "timestamp": int(row["timestamp"]),
                "detector": "anchor_contact",
                "direction": 0,
                "price": float(row["price"]),
                "mid": m,
                "meta_json": json.dumps({"qty": int(row["quantity"]), "anchor": anchor}),
            }
        )
    return emit_frame(rows, day)
