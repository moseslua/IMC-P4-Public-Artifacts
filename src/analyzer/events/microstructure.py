"""Book-microstructure detectors: inside-posting, narrowing-burst, OFI z-score."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.analyzer.events.common import emit_frame
from src.analyzer.events.registry import register
from src.analyzer.events.types import DayFrame
from src.analyzer.book_events import detect_depth_narrowing


OFI_WINDOW_TS_DEFAULT = 100 * 100  # 100 ticks × 100 ts/tick
OFI_Z_THRESHOLD = 2.0


@register("inside_posting")
def detect_inside_posting(day: DayFrame) -> pd.DataFrame:
    """Emit on any strict BBO improvement. No size threshold."""
    b = day.book_df.sort_values("timestamp").reset_index(drop=True)
    if len(b) < 2:
        return emit_frame([], day)

    prev_bid = b["best_bid"].shift(1)
    prev_ask = b["best_ask"].shift(1)
    curr_bid = b["best_bid"]
    curr_ask = b["best_ask"]
    prev_spread = prev_ask - prev_bid

    bid_improved = (curr_bid > prev_bid) & curr_bid.notna() & prev_bid.notna()
    ask_improved = (curr_ask < prev_ask) & curr_ask.notna() & prev_ask.notna()

    rows: list[dict] = []
    for i in b.index:
        if bool(bid_improved.iloc[i]):
            rows.append(
                {
                    "timestamp": int(b.loc[i, "timestamp"]),
                    "detector": "inside_posting",
                    "direction": 1,
                    "price": float(b.loc[i, "best_bid"]),
                    "mid": float(b.loc[i, "mid"]) if np.isfinite(b.loc[i, "mid"]) else float("nan"),
                    "meta_json": json.dumps(
                        {
                            "posted_size": int(b.loc[i, "best_bid_size"]),
                            "prior_spread": float(prev_spread.iloc[i])
                            if np.isfinite(prev_spread.iloc[i])
                            else None,
                            "side": "bid",
                        }
                    ),
                }
            )
        if bool(ask_improved.iloc[i]):
            rows.append(
                {
                    "timestamp": int(b.loc[i, "timestamp"]),
                    "detector": "inside_posting",
                    "direction": -1,
                    "price": float(b.loc[i, "best_ask"]),
                    "mid": float(b.loc[i, "mid"]) if np.isfinite(b.loc[i, "mid"]) else float("nan"),
                    "meta_json": json.dumps(
                        {
                            "posted_size": int(b.loc[i, "best_ask_size"]),
                            "prior_spread": float(prev_spread.iloc[i])
                            if np.isfinite(prev_spread.iloc[i])
                            else None,
                            "side": "ask",
                        }
                    ),
                }
            )
    return emit_frame(rows, day)


@register("narrowing_burst")
def detect_narrowing_burst(day: DayFrame) -> pd.DataFrame:
    """Wraps the already-shipped `detect_depth_narrowing` with our schema.

    Direction convention: bid-narrow (aggressive bid raised) → +1;
    ask-narrow (aggressive ask lowered) → -1. Matches the magnitude sign
    in `reports/round-2/narrowing-fade-histograms.md`.
    """
    if day.prices_df is None or day.prices_df.empty:
        return emit_frame([], day)

    narrowing = detect_depth_narrowing(day.prices_df)
    if narrowing.empty:
        return emit_frame([], day)

    narrowing = narrowing[narrowing["product"] == day.symbol].copy()
    if narrowing.empty:
        return emit_frame([], day)

    rows: list[dict] = []
    for _, ev in narrowing.iterrows():
        side = str(ev["side"])
        direction = 1 if side == "bid" else -1
        magnitude = abs(int(ev["new_bbo"]) - int(ev["prior_bbo"]))
        rows.append(
            {
                "timestamp": int(ev["timestamp"]),
                "detector": "narrowing_burst",
                "direction": direction,
                "price": float(ev["new_bbo"]),
                "mid": float(ev["mid_at_event"]) if np.isfinite(ev["mid_at_event"]) else float("nan"),
                "meta_json": json.dumps(
                    {
                        "side": side,
                        "prior_bbo": int(ev["prior_bbo"]),
                        "new_bbo": int(ev["new_bbo"]),
                        "magnitude": magnitude,
                        "inside_qty": int(ev["inside_qty"]),
                    }
                ),
            }
        )
    return emit_frame(rows, day)


@register("signed_ofi_z")
def detect_signed_ofi_z(
    day: DayFrame,
    window_ts: int = OFI_WINDOW_TS_DEFAULT,
    threshold: float = OFI_Z_THRESHOLD,
) -> pd.DataFrame:
    """Trailing-window L1 OFI z-score crosses ±threshold AND a trade at the
    same tick runs in the matching direction."""
    if day.trades_df is None or day.trades_df.empty:
        return emit_frame([], day)
    b = day.book_df.sort_values("timestamp").reset_index(drop=True)
    if len(b) < 2:
        return emit_frame([], day)

    bid_sz = b["best_bid_size"].astype("float64")
    ask_sz = b["best_ask_size"].astype("float64")
    total = bid_sz + ask_sz
    ofi = (bid_sz - ask_sz) / total.where(total > 0, np.nan)

    # Translate window_ts to a sample count using the typical inter-tick gap.
    if len(b) > 1:
        dt = int(b["timestamp"].diff().dropna().median()) or 100
    else:
        dt = 100
    window_samples = max(2, int(window_ts / dt))

    roll_mean = ofi.rolling(window=window_samples, min_periods=2).mean()
    roll_std = ofi.rolling(window=window_samples, min_periods=2).std(ddof=0)
    z = (ofi - roll_mean) / roll_std.replace(0.0, np.nan)

    # Map trade ts → book row index.
    ts_arr = b["timestamp"].to_numpy()
    rows: list[dict] = []
    for _, row in day.trades_df.reset_index(drop=True).iterrows():
        t = int(row["timestamp"])
        idx = np.searchsorted(ts_arr, t, side="right") - 1
        if idx < 0:
            continue
        z_val = z.iloc[idx]
        if not np.isfinite(z_val) or abs(z_val) < threshold:
            continue
        trade_direction = 0
        prior_ask = b.iloc[idx]["best_ask"]
        prior_bid = b.iloc[idx]["best_bid"]
        px = float(row["price"])
        if np.isfinite(prior_ask) and px >= prior_ask:
            trade_direction = 1
        elif np.isfinite(prior_bid) and px <= prior_bid:
            trade_direction = -1
        if trade_direction == 0 or np.sign(trade_direction) != np.sign(z_val):
            continue
        rows.append(
            {
                "timestamp": t,
                "detector": "signed_ofi_z",
                "direction": trade_direction,
                "price": px,
                "mid": float(b.iloc[idx]["mid"]) if np.isfinite(b.iloc[idx]["mid"]) else float("nan"),
                "meta_json": json.dumps(
                    {
                        "ofi_z": float(z_val),
                        "ofi": float(ofi.iloc[idx]),
                        "qty": int(row["quantity"]),
                    }
                ),
            }
        )
    return emit_frame(rows, day)


# ---------------------------------------------------------------------------
# liquidity_spike — postings strictly INSIDE the wall spread
# ---------------------------------------------------------------------------

LIQUIDITY_SPIKE_WALL_MIN_QTY = 10


def _wall_level(
    row_px: list[float], row_vol: list[float], min_qty: int
) -> float | None:
    """First level with |vol| >= min_qty, else None."""
    for p, v in zip(row_px, row_vol):
        if pd.isna(p) or pd.isna(v):
            continue
        if abs(float(v)) >= min_qty:
            return float(p)
    return None


@register("liquidity_spike")
def detect_liquidity_spike(
    day: DayFrame, wall_min_qty: int = LIQUIDITY_SPIKE_WALL_MIN_QTY
) -> pd.DataFrame:
    """Emit when a bid/ask level exists STRICTLY INSIDE the wall spread.

    Wall spread = (wall_bid, wall_ask) where wall_{bid,ask} is the first
    per-side level with |qty| >= wall_min_qty. A spike is any bid level with
    price > wall_bid (direction=+1) or any ask level with price < wall_ask
    (direction=-1). Emits one event per side per tick (most-aggressive wins).

    Meta: side, qty, dist_to_wall_mid, dist_to_next_level, wall_qty_bid,
    wall_qty_ask, wall_bid, wall_ask.
    """
    pxdf = day.prices_df
    if pxdf is None or pxdf.empty:
        return emit_frame([], day)

    g = pxdf.sort_values("timestamp").reset_index(drop=True)
    bpx = [pd.to_numeric(g.get(f"bid_price_{k}"), errors="coerce") for k in (1, 2, 3)]
    bvl = [pd.to_numeric(g.get(f"bid_volume_{k}"), errors="coerce").fillna(0) for k in (1, 2, 3)]
    apx = [pd.to_numeric(g.get(f"ask_price_{k}"), errors="coerce") for k in (1, 2, 3)]
    avl = [pd.to_numeric(g.get(f"ask_volume_{k}"), errors="coerce").fillna(0) for k in (1, 2, 3)]

    rows: list[dict] = []
    for i in range(len(g)):
        b_px_row = [bpx[k].iloc[i] for k in range(3)]
        b_vl_row = [bvl[k].iloc[i] for k in range(3)]
        a_px_row = [apx[k].iloc[i] for k in range(3)]
        a_vl_row = [avl[k].iloc[i] for k in range(3)]

        wall_bid = _wall_level(b_px_row, b_vl_row, wall_min_qty)
        wall_ask = _wall_level(a_px_row, a_vl_row, wall_min_qty)
        if wall_bid is None or wall_ask is None or wall_bid >= wall_ask:
            continue

        wall_mid = (wall_bid + wall_ask) / 2.0
        wall_qty_bid = next(
            (int(abs(v)) for p, v in zip(b_px_row, b_vl_row)
             if not pd.isna(p) and float(p) == wall_bid),
            0,
        )
        wall_qty_ask = next(
            (int(abs(v)) for p, v in zip(a_px_row, a_vl_row)
             if not pd.isna(p) and float(p) == wall_ask),
            0,
        )
        ts = int(g.loc[i, "timestamp"])
        mid_val = (
            float(g.loc[i, "mid_price"])
            if "mid_price" in g.columns and not pd.isna(g.loc[i, "mid_price"])
            else float("nan")
        )

        # Bid-side spike: any bid level strictly inside (wall_bid, wall_ask).
        bid_inside = [
            (float(p), int(abs(v)))
            for p, v in zip(b_px_row, b_vl_row)
            if not pd.isna(p) and wall_bid < float(p) < wall_ask
        ]
        if bid_inside:
            spike_px, spike_qty = max(bid_inside, key=lambda kv: kv[0])
            below = [
                float(p) for p in b_px_row
                if not pd.isna(p) and float(p) < spike_px
            ]
            nxt = float(spike_px - max(below)) if below else float("nan")
            rows.append({
                "timestamp": ts,
                "detector": "liquidity_spike",
                "direction": 1,
                "price": spike_px,
                "mid": mid_val,
                "meta_json": json.dumps({
                    "side": "bid",
                    "qty": spike_qty,
                    "dist_to_wall_mid": float(spike_px - wall_mid),
                    "dist_to_next_level": nxt,
                    "wall_qty_bid": wall_qty_bid,
                    "wall_qty_ask": wall_qty_ask,
                    "wall_bid": float(wall_bid),
                    "wall_ask": float(wall_ask),
                }),
            })

        # Ask-side spike: any ask level strictly inside (wall_bid, wall_ask).
        ask_inside = [
            (float(p), int(abs(v)))
            for p, v in zip(a_px_row, a_vl_row)
            if not pd.isna(p) and wall_bid < float(p) < wall_ask
        ]
        if ask_inside:
            spike_px, spike_qty = min(ask_inside, key=lambda kv: kv[0])
            above = [
                float(p) for p in a_px_row
                if not pd.isna(p) and float(p) > spike_px
            ]
            nxt = float(min(above) - spike_px) if above else float("nan")
            rows.append({
                "timestamp": ts,
                "detector": "liquidity_spike",
                "direction": -1,
                "price": spike_px,
                "mid": mid_val,
                "meta_json": json.dumps({
                    "side": "ask",
                    "qty": spike_qty,
                    "dist_to_wall_mid": float(wall_mid - spike_px),
                    "dist_to_next_level": nxt,
                    "wall_qty_bid": wall_qty_bid,
                    "wall_qty_ask": wall_qty_ask,
                    "wall_bid": float(wall_bid),
                    "wall_ask": float(wall_ask),
                }),
            })
    return emit_frame(rows, day)
