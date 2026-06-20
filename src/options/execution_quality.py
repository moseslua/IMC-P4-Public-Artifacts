"""Execution quality and market impact estimator for option chains.

Computes per-row metrics that proxy how favorable an execution would be
given current chain state and optional historical fill data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def estimate_execution_quality(
    chain_df: pd.DataFrame,
    fills_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return per-row execution metrics for an option chain.

    Metrics
    -------
    queue_position : float
        Proxy for position in the order book queue.
        ``depth_bid / (depth_bid + depth_ask)`` for buys,
        ``depth_ask / (depth_bid + depth_ask)`` for sells.
        Trade direction is inferred from ``side`` ("C" = buy, "P" = sell).
    time_to_fill_est : float
        Estimated time to fill: ``spread / (depth + 1)``.
    slippage_est : float
        Expected slippage.  Actual fill slippage is used when ``fills_df``
        provides matching rows; otherwise the heuristic from
        ``execution.py`` is applied.
    execution_score : float
        ``1.0 - (slippage_est / spread)``.  Higher is better.

    Parameters
    ----------
    chain_df :
        Option chain DataFrame.  Must contain at least
        ``timestamp``, ``strike``, ``side``, ``bid``, ``ask``, ``mid``,
        ``spread``, ``depth_bid``, ``depth_ask``.
    fills_df :
        Optional fill-level DataFrame with columns
        ``timestamp``, ``strike``, ``side``, ``fill_price``.
        When provided it is merged on ``(timestamp, strike, side)`` and
        the mean fill slippage per row is used.

    Returns
    -------
    pd.DataFrame
        DataFrame with the four execution columns (same row count as input).
    """
    out_cols = ["queue_position", "time_to_fill_est", "slippage_est", "execution_score"]

    if chain_df.empty:
        return pd.DataFrame(columns=out_cols)

    df = chain_df.copy()

    # Defensive defaults for missing columns
    for col, default in (
        ("depth_bid", 1),
        ("depth_ask", 1),
        ("spread", 1.0),
        ("mid", 0.0),
    ):
        if col not in df.columns:
            df[col] = default

    # Fill missing depth with 1 (as specified)
    df["depth_bid"] = df["depth_bid"].fillna(1).astype(float)
    df["depth_ask"] = df["depth_ask"].fillna(1).astype(float)

    total_depth = df["depth_bid"] + df["depth_ask"]

    # Queue position: C = buy, P = sell (mirrors execution.py heuristic)
    is_buy = df["side"] == "C"
    df["queue_position"] = np.where(
        is_buy,
        df["depth_bid"] / total_depth,
        df["depth_ask"] / total_depth,
    )

    # Time-to-fill estimate
    df["time_to_fill_est"] = df["spread"] / (total_depth + 1.0)

    # Slippage estimate --------------------------------------------------
    if fills_df is not None and not fills_df.empty:
        merged = pd.merge(
            fills_df,
            df[["timestamp", "strike", "side", "mid"]],
            on=["timestamp", "strike", "side"],
            how="left",
        )
        merged["fill_slippage"] = merged["fill_price"] - merged["mid"]
        slippage_by_row = (
            merged.groupby(["timestamp", "strike", "side"])["fill_slippage"]
            .mean()
            .reset_index()
            .rename(columns={"fill_slippage": "slippage_est"})
        )
        df = df.merge(
            slippage_by_row,
            on=["timestamp", "strike", "side"],
            how="left",
        )
        # Rows without matching fills fall back to heuristic
        size_proxy = df.get("last_trade_qty", pd.Series(1.0, index=df.index)).fillna(1)
        heuristic = df["spread"] * (1.0 + size_proxy / (total_depth + 1.0))
        df["slippage_est"] = df["slippage_est"].fillna(heuristic)
    else:
        size_proxy = df.get("last_trade_qty", pd.Series(1.0, index=df.index)).fillna(1)
        df["slippage_est"] = df["spread"] * (1.0 + size_proxy / (total_depth + 1.0))

    # Execution score
    df["execution_score"] = np.where(
        df["spread"] == 0,
        1.0,
        1.0 - (df["slippage_est"] / df["spread"]),
    )

    return df[out_cols].copy()
