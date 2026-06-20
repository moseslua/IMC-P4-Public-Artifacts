"""Tab 2: Raw Inspector — book snapshots and CSV row viewer."""

from __future__ import annotations

import pandas as pd


def build_book_snapshot(
    prices_df: pd.DataFrame,
    timestamp: int,
    product: str,
) -> dict:
    """Return structured order book data at a given timestamp.

    Returns dict with keys: 'bids' and 'asks', each a list of
    {'level': int, 'price': float, 'volume': float} sorted by level.
    Also includes 'spread' and 'mid_price'.
    """
    row = prices_df[
        (prices_df["product"] == product) & (prices_df["timestamp"] == timestamp)
    ]
    if row.empty:
        return {"bids": [], "asks": [], "spread": None, "mid_price": None}

    row = row.iloc[0]
    bids = []
    asks = []
    for i in range(1, 4):
        bp = f"bid_price_{i}"
        bv = f"bid_volume_{i}"
        ap = f"ask_price_{i}"
        av = f"ask_volume_{i}"
        if bp in row and pd.notna(row[bp]):
            bids.append({"level": i, "price": float(row[bp]), "volume": abs(float(row[bv]))})
        if ap in row and pd.notna(row[ap]):
            asks.append({"level": i, "price": float(row[ap]), "volume": abs(float(row[av]))})

    best_bid = bids[0]["price"] if bids else None
    best_ask = asks[0]["price"] if asks else None
    spread = (best_ask - best_bid) if (best_bid is not None and best_ask is not None) else None
    mid = (best_bid + best_ask) / 2 if spread is not None else None

    return {"bids": bids, "asks": asks, "spread": spread, "mid_price": mid}


def get_trades_at(
    trades_df: pd.DataFrame | None,
    timestamp: int,
    product: str,
) -> list[dict]:
    """Return list of trade dicts at a given timestamp."""
    if trades_df is None or trades_df.empty:
        return []

    col = "symbol" if "symbol" in trades_df.columns else "product"
    tdf = trades_df[
        (trades_df[col] == product) & (trades_df["timestamp"] == timestamp)
    ]
    return tdf.to_dict("records")


def get_raw_csv_row(
    prices_df: pd.DataFrame,
    timestamp: int,
    product: str,
) -> dict:
    """Return the raw CSV fields as a dict."""
    row = prices_df[
        (prices_df["product"] == product) & (prices_df["timestamp"] == timestamp)
    ]
    if row.empty:
        return {}
    return row.iloc[0].to_dict()


def get_timestamps(prices_df: pd.DataFrame, product: str) -> list[int]:
    """Return sorted list of unique timestamps for a product."""
    ts = prices_df[prices_df["product"] == product]["timestamp"].unique()
    return sorted(int(t) for t in ts)
