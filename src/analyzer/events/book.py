"""Derive per-tick best-bid / best-ask / BBO-volume frames from raw prices.

The raw CSVs carry up to three bid and three ask levels. Detectors that
reason about L1 microstructure need a compact view keyed by timestamp.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


BOOK_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "best_bid",
    "best_ask",
    "best_bid_size",
    "best_ask_size",
    "mid",
    "spread",
    "wall_bid",
    "wall_ask",
    "wall_mid",
)


WALL_MIN_QTY_DEFAULT = 10


def _first_level_with_qty(
    prices: list[pd.Series], volumes: list[pd.Series], min_qty: int
) -> pd.Series:
    """Per-row: first level whose |volume| >= min_qty. NaN otherwise."""
    out = pd.Series(np.nan, index=prices[0].index, dtype="float64")
    for px, vol in zip(prices, volumes):
        mask = out.isna() & px.notna() & vol.abs().ge(min_qty)
        out = out.where(~mask, px)
    return out


def build_book_df(prices_df: pd.DataFrame, wall_min_qty: int = WALL_MIN_QTY_DEFAULT) -> pd.DataFrame:
    """Return a book frame with one row per timestamp for a single product.

    Assumes `prices_df` has already been filtered to the target symbol and
    sorted by timestamp. Gracefully handles missing L2/L3 columns.
    """
    if prices_df.empty:
        return pd.DataFrame({c: pd.Series(dtype="float64") for c in BOOK_COLUMNS})

    g = prices_df.sort_values("timestamp").reset_index(drop=True)

    best_bid = pd.to_numeric(g["bid_price_1"], errors="coerce")
    best_ask = pd.to_numeric(g["ask_price_1"], errors="coerce")
    best_bid_size = pd.to_numeric(g["bid_volume_1"], errors="coerce").fillna(0).astype("int64")
    best_ask_size = pd.to_numeric(g["ask_volume_1"], errors="coerce").fillna(0).astype("int64").abs()

    # Prefer the CSV-provided mid_price, but synthesize from L1 when it is
    # zero/NaN (IMC writes mid=0 for empty-book rows).
    mid_raw = pd.to_numeric(g.get("mid_price"), errors="coerce") if "mid_price" in g.columns else pd.Series(
        np.nan, index=g.index
    )
    synth_mid = (best_bid + best_ask) / 2.0
    mid = mid_raw.where(mid_raw.notna() & (mid_raw != 0), synth_mid)

    spread = best_ask - best_bid

    # --- wall_mid: first-level-per-side with |qty| >= wall_min_qty, ---
    # then forward-fill across ticks where both sides are missing.
    bid_prices = [pd.to_numeric(g.get(f"bid_price_{k}"), errors="coerce") for k in (1, 2, 3)]
    bid_vols = [pd.to_numeric(g.get(f"bid_volume_{k}"), errors="coerce").fillna(0) for k in (1, 2, 3)]
    ask_prices = [pd.to_numeric(g.get(f"ask_price_{k}"), errors="coerce") for k in (1, 2, 3)]
    ask_vols = [pd.to_numeric(g.get(f"ask_volume_{k}"), errors="coerce").fillna(0) for k in (1, 2, 3)]
    wall_bid = _first_level_with_qty(bid_prices, bid_vols, wall_min_qty)
    wall_ask = _first_level_with_qty(ask_prices, ask_vols, wall_min_qty)
    wall_mid_raw = (wall_bid + wall_ask) / 2.0
    wall_mid = wall_mid_raw.ffill()  # carry last valid wall_mid forward

    return pd.DataFrame(
        {
            "timestamp": g["timestamp"].astype("int64").values,
            "best_bid": best_bid.values,
            "best_ask": best_ask.values,
            "best_bid_size": best_bid_size.values,
            "best_ask_size": best_ask_size.values,
            "mid": mid.values,
            "spread": spread.values,
            "wall_bid": wall_bid.values,
            "wall_ask": wall_ask.values,
            "wall_mid": wall_mid.values,
        }
    )
