"""Flow toxicity and order-book imbalance detector.

Aggregates per-strike normalized chain data to timestamp-level metrics
that quantify directional pressure and book thinness.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_flow_toxicity(chain_df: pd.DataFrame) -> pd.DataFrame:
    """Return per-timestamp flow-toxicity metrics.

    Columns returned
    ----------------
    timestamp, mean_bid_ask_ratio, mean_depth_imbalance, max_depth_imbalance,
    net_flow, total_depth, toxicity_score, n_trades

    Parameters
    ----------
    chain_df:
        Normalized option-chain DataFrame (``OPTION_CHAIN_SCHEMA``).

    Returns
    -------
    pd.DataFrame
        One row per unique ``timestamp`` in *chain_df*.
    """
    out_cols = [
        "timestamp",
        "mean_bid_ask_ratio",
        "mean_depth_imbalance",
        "max_depth_imbalance",
        "net_flow",
        "total_depth",
        "toxicity_score",
        "n_trades",
    ]

    if chain_df.empty:
        return pd.DataFrame({col: pd.Series(dtype="float64") for col in out_cols}).astype(
            {"timestamp": "int64", "n_trades": "int64"}
        )

    df = chain_df.copy()

    # ------------------------------------------------------------------
    # 1. Per-strike bid/ask depth ratio
    # ------------------------------------------------------------------
    df["bid_ask_ratio"] = df["depth_bid"] / (df["depth_ask"] + 1)

    # ------------------------------------------------------------------
    # 2. Depth imbalance (per strike)
    # ------------------------------------------------------------------
    df["depth_imbalance"] = (df["depth_bid"] - df["depth_ask"]) / (
        df["depth_bid"] + df["depth_ask"] + 1
    )

    # ------------------------------------------------------------------
    # 3. Signed trade flow
    # ------------------------------------------------------------------
    def _signed_qty(row: pd.Series) -> float:
        side = row["last_trade_side"]
        qty = row["last_trade_qty"]
        if pd.isna(side) or pd.isna(qty):
            return 0.0
        if side == "BUY":
            return float(qty)
        if side == "SELL":
            return -float(qty)
        return 0.0

    df["signed_qty"] = df.apply(_signed_qty, axis=1)

    # ------------------------------------------------------------------
    # 4. Aggregate to timestamp level
    # ------------------------------------------------------------------
    grouped = df.groupby("timestamp", sort=True)

    agg = pd.DataFrame(
        {
            "mean_bid_ask_ratio": grouped["bid_ask_ratio"].mean(),
            "mean_depth_imbalance": grouped["depth_imbalance"].mean(),
            "max_depth_imbalance": grouped["depth_imbalance"].apply(
                lambda x: np.max(np.abs(x))
            ),
            "net_flow": grouped["signed_qty"].sum(),
            "total_depth": grouped.apply(
                lambda g: (g["depth_bid"] + g["depth_ask"]).sum(), include_groups=False
            ),
            "n_trades": grouped["last_trade_qty"].apply(lambda x: x.notna().sum()),
        }
    ).reset_index()

    agg["toxicity_score"] = np.abs(agg["net_flow"]) / (agg["total_depth"] + 1)

    # Ensure column order and dtypes
    agg = agg[out_cols]
    agg["timestamp"] = agg["timestamp"].astype("int64")
    agg["n_trades"] = agg["n_trades"].astype("int64")

    return agg
