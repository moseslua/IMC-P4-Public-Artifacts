"""Infer trade aggressor direction from raw CSVs.

The Prosperity 4 trades CSV omits an explicit aggressor/taker field. We
approximate it by comparing the trade price to the prior-tick best-bid
/ best-ask snapshot. A trade at the prior best-ask is an aggressive buy
(+1); at the prior best-bid an aggressive sell (-1); otherwise we fall
back to the sign of (trade_price - prior_mid).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def infer_trade_direction(trades_df: pd.DataFrame, book_df: pd.DataFrame) -> pd.Series:
    """Return a +1/-1/0 Series indexed like ``trades_df``.

    Ties and unmatched trades get 0, not NaN, so downstream filters are
    stable.
    """
    if trades_df.empty:
        return pd.Series(dtype="int8")

    b = book_df.sort_values("timestamp").reset_index(drop=True)
    ts_arr = b["timestamp"].to_numpy()
    bid_arr = b["best_bid"].to_numpy()
    ask_arr = b["best_ask"].to_numpy()
    mid_arr = b["mid"].to_numpy()

    out: list[int] = []
    for _, tr in trades_df.iterrows():
        t = int(tr["timestamp"])
        # Prior-tick index: strictly less than t.
        idx = np.searchsorted(ts_arr, t, side="left") - 1
        if idx < 0:
            out.append(0)
            continue
        prior_ask = ask_arr[idx]
        prior_bid = bid_arr[idx]
        prior_mid = mid_arr[idx]
        px = float(tr["price"])
        if np.isfinite(prior_ask) and px >= prior_ask:
            out.append(1)
        elif np.isfinite(prior_bid) and px <= prior_bid:
            out.append(-1)
        elif np.isfinite(prior_mid):
            if px > prior_mid:
                out.append(1)
            elif px < prior_mid:
                out.append(-1)
            else:
                out.append(0)
        else:
            out.append(0)
    return pd.Series(out, index=trades_df.index, dtype="int8")


def mid_at_trade(trades_df: pd.DataFrame, book_df: pd.DataFrame) -> pd.Series:
    """Return the prior-or-same-tick mid-price for each trade in ``trades_df``."""
    if trades_df.empty:
        return pd.Series(dtype="float64")
    b = book_df.sort_values("timestamp").reset_index(drop=True)
    ts_arr = b["timestamp"].to_numpy()
    mid_arr = b["mid"].to_numpy()
    # Snap each trade timestamp to the nearest prior-or-equal book tick.
    idx = np.searchsorted(ts_arr, trades_df["timestamp"].to_numpy(), side="right") - 1
    idx = np.clip(idx, 0, len(ts_arr) - 1)
    return pd.Series(mid_arr[idx], index=trades_df.index, dtype="float64")
