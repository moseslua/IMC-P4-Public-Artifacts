"""Liquidity-event detectors and future-return correlation analysis.

Two event types are isolated per spec
`openspec/changes/round2-lift-stack/specs/liquidity-event-analysis/`:

1. `depth_vanishing`  — a populated L2/L3 level becomes empty on the next tick.
2. `depth_narrowing`  — best-bid or best-ask moves >1 tick INSIDE the prior
                         wall while the prior wall persists at its old price.

Both return DataFrames of event records, plus helpers to correlate post-event
Δmid over {100, 500, 2000}-tick horizons against a same-length baseline.

Pure functions — no imports from `strategies/`. Safe to run offline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TICK_TS = 100  # one tick = 100 ts in Prosperity 4


def detect_depth_vanishing(prices_df: pd.DataFrame) -> pd.DataFrame:
    """Emit a record for every (product, side, level, tick) where qty>0 at t
    transitions to qty=0/missing at t+1.

    Schema: day, product, timestamp, side, level, vanished_qty, mid_at_event.
    """
    out: list[dict] = []
    for product, g in prices_df.groupby("product"):
        g = g.sort_values("timestamp").reset_index(drop=True)
        for level in (2, 3):
            for side in ("bid", "ask"):
                vcol = f"{side}_volume_{level}"
                if vcol not in g.columns:
                    continue
                prev_vol = g[vcol].shift(1).fillna(0)
                curr_vol = g[vcol].fillna(0)
                mask = (prev_vol > 0) & (curr_vol == 0)
                if not mask.any():
                    continue
                rows = g.loc[mask, ["day", "timestamp", "mid_price"]].copy()
                rows["product"] = product
                rows["side"] = side
                rows["level"] = level
                rows["vanished_qty"] = prev_vol[mask].astype(int).values
                rows = rows.rename(columns={"mid_price": "mid_at_event"})
                out.append(rows[["day", "product", "timestamp", "side", "level",
                                 "vanished_qty", "mid_at_event"]])
    if not out:
        return pd.DataFrame(
            columns=["day", "product", "timestamp", "side", "level",
                     "vanished_qty", "mid_at_event"]
        )
    return pd.concat(out, ignore_index=True)


def detect_depth_narrowing(prices_df: pd.DataFrame) -> pd.DataFrame:
    """Emit a record for every (product, side, tick) where best_bid/best_ask
    moves strictly inside the prior wall by >1 tick AND the prior wall remains
    observable at its old price on tick t+1.

    Schema: day, product, timestamp, side, prior_bbo, new_bbo, inside_qty,
            mid_at_event.
    """
    out: list[dict] = []
    for product, g in prices_df.groupby("product"):
        g = g.sort_values("timestamp").reset_index(drop=True)

        # BID side: new_bbo > prior_bbo and prior_bbo still observable among bid_prices_{1,2,3}
        prev_bid = g["bid_price_1"].shift(1)
        curr_bid = g["bid_price_1"]
        delta_bid = curr_bid - prev_bid
        prior_wall_present_bid = (
            (g["bid_price_1"] == prev_bid)
            | (g.get("bid_price_2", pd.Series(np.nan, index=g.index)) == prev_bid)
            | (g.get("bid_price_3", pd.Series(np.nan, index=g.index)) == prev_bid)
        )
        mask_bid = (
            (delta_bid > 1)
            & prev_bid.notna()
            & curr_bid.notna()
            & prior_wall_present_bid
        )
        if mask_bid.any():
            rows = g.loc[mask_bid, ["day", "timestamp", "mid_price", "bid_volume_1"]].copy()
            rows["product"] = product
            rows["side"] = "bid"
            rows["prior_bbo"] = prev_bid[mask_bid].astype(int).values
            rows["new_bbo"] = curr_bid[mask_bid].astype(int).values
            rows["inside_qty"] = rows["bid_volume_1"].fillna(0).astype(int)
            rows = rows.rename(columns={"mid_price": "mid_at_event"})
            out.append(rows[["day", "product", "timestamp", "side", "prior_bbo",
                             "new_bbo", "inside_qty", "mid_at_event"]])

        # ASK side: new_bbo < prior_bbo and prior_bbo still observable among ask_prices_{1,2,3}
        prev_ask = g["ask_price_1"].shift(1)
        curr_ask = g["ask_price_1"]
        delta_ask = prev_ask - curr_ask
        prior_wall_present_ask = (
            (g["ask_price_1"] == prev_ask)
            | (g.get("ask_price_2", pd.Series(np.nan, index=g.index)) == prev_ask)
            | (g.get("ask_price_3", pd.Series(np.nan, index=g.index)) == prev_ask)
        )
        mask_ask = (
            (delta_ask > 1)
            & prev_ask.notna()
            & curr_ask.notna()
            & prior_wall_present_ask
        )
        if mask_ask.any():
            rows = g.loc[mask_ask, ["day", "timestamp", "mid_price", "ask_volume_1"]].copy()
            rows["product"] = product
            rows["side"] = "ask"
            rows["prior_bbo"] = prev_ask[mask_ask].astype(int).values
            rows["new_bbo"] = curr_ask[mask_ask].astype(int).values
            rows["inside_qty"] = rows["ask_volume_1"].fillna(0).astype(int)
            rows = rows.rename(columns={"mid_price": "mid_at_event"})
            out.append(rows[["day", "product", "timestamp", "side", "prior_bbo",
                             "new_bbo", "inside_qty", "mid_at_event"]])
    if not out:
        return pd.DataFrame(
            columns=["day", "product", "timestamp", "side", "prior_bbo",
                     "new_bbo", "inside_qty", "mid_at_event"]
        )
    return pd.concat(out, ignore_index=True)


def compute_post_event_return(
    events_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    horizon_ticks: int,
) -> pd.DataFrame:
    """For each event, compute Δmid over the given horizon (in ticks).
    Returns events_df with an added `delta_mid_{horizon}` column."""
    if events_df.empty:
        return events_df.assign(**{f"delta_mid_{horizon_ticks}": pd.Series(dtype=float)})
    h_ts = horizon_ticks * TICK_TS
    out_rows = []
    for product, ev_g in events_df.groupby("product"):
        p_g = prices_df[prices_df["product"] == product].sort_values("timestamp")
        ts_to_mid = dict(zip(p_g["timestamp"].values, p_g["mid_price"].values))
        ts_sorted = np.array(sorted(ts_to_mid.keys()))
        mids_sorted = np.array([ts_to_mid[t] for t in ts_sorted])
        for _, ev in ev_g.iterrows():
            target_ts = ev["timestamp"] + h_ts
            idx = np.searchsorted(ts_sorted, target_ts)
            if idx >= len(ts_sorted):
                delta = np.nan
            else:
                delta = mids_sorted[idx] - ev["mid_at_event"]
            r = ev.to_dict()
            r[f"delta_mid_{horizon_ticks}"] = delta
            out_rows.append(r)
    return pd.DataFrame(out_rows)


def baseline_return_distribution(
    prices_df: pd.DataFrame,
    horizon_ticks: int,
    sample_rate: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    """Sample non-event ticks at `sample_rate`, compute Δmid over `horizon_ticks`,
    return per-product mean/std/n."""
    rng = np.random.default_rng(random_state)
    h_ts = horizon_ticks * TICK_TS
    rows = []
    for product, g in prices_df.groupby("product"):
        g = g.sort_values("timestamp").reset_index(drop=True)
        ts = g["timestamp"].values
        mids = g["mid_price"].values
        n = len(g)
        n_sample = int(n * sample_rate)
        if n_sample < 10:
            continue
        idxs = rng.choice(n, size=n_sample, replace=False)
        deltas = []
        for i in idxs:
            target = ts[i] + h_ts
            j = np.searchsorted(ts, target)
            if j < n:
                deltas.append(mids[j] - mids[i])
        if deltas:
            arr = np.array(deltas)
            rows.append({
                "product": product,
                "horizon": horizon_ticks,
                "baseline_mean": float(arr.mean()),
                "baseline_std": float(arr.std()),
                "baseline_n": len(arr),
            })
    return pd.DataFrame(rows)


def summarize_event_returns(
    events_with_ret: pd.DataFrame,
    horizon_ticks: int,
) -> pd.DataFrame:
    """Aggregate post-event Δmid by (product, side) for a single horizon."""
    col = f"delta_mid_{horizon_ticks}"
    if events_with_ret.empty or col not in events_with_ret.columns:
        return pd.DataFrame()
    g = events_with_ret.dropna(subset=[col]).groupby(["day", "product", "side"])
    return g.agg(
        n_events=(col, "size"),
        mean_delta=(col, "mean"),
        std_delta=(col, "std"),
    ).reset_index().assign(horizon=horizon_ticks)
