"""Opportunity ranking feed for the options analytics layer."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.options.schema import Opportunity


def rank_opportunities(
    chain_df: pd.DataFrame,
    positions_df: pd.DataFrame | None = None,
    position_limit: int = 80,
    min_confidence: float = 0.3,
    top_n: int = 10,
) -> pd.DataFrame:
    """
    Rank trading opportunities per timestamp by residual edge, spread cost,
    depth, and position headroom.

    Returns a DataFrame whose columns match the :class:`Opportunity` schema.
    """
    if chain_df.empty:
        return _empty_opportunities_df()

    df = chain_df.copy()

    # Must have the columns needed for scoring.
    required = ["timestamp", "strike", "side", "spread", "depth_bid", "depth_ask", "smile_residual"]
    for col in required:
        if col not in df.columns:
            return _empty_opportunities_df()

    # Keep rows with valid IV and residual.
    if "iv" not in df.columns:
        return _empty_opportunities_df()

    df = df[df["iv"].notna() & df["smile_residual"].notna()].copy()
    if df.empty:
        return _empty_opportunities_df()

    # Core metrics.
    df["expected_edge"] = df["smile_residual"].abs()
    df["residual_mag"] = df["smile_residual"].abs()
    df["spread_cost"] = df["spread"]
    df["depth_score"] = df[["depth_bid", "depth_ask"]].min(axis=1).astype(float)
    df["confidence"] = df["residual_mag"] / (df["residual_mag"] + df["spread_cost"] / 100.0)

    # Position headroom.
    if positions_df is not None and not positions_df.empty:
        pos = positions_df[["timestamp", "strike", "side", "position"]].copy()
        df = df.merge(pos, on=["timestamp", "strike", "side"], how="left")
        df["position"] = df["position"].fillna(0)
    else:
        df["position"] = 0

    df["headroom"] = (position_limit - df["position"].abs()).astype(int)

    # Composite score.
    df["score"] = (
        df["expected_edge"]
        * df["confidence"]
        * np.log1p(df["depth_score"])
        / (df["spread_cost"] + 1.0)
    )

    # Filters.
    df = df[df["confidence"] >= min_confidence]
    df = df[df["headroom"] > 0]
    df = df[df["spread_cost"] <= df["expected_edge"] * 2]

    if df.empty:
        return _empty_opportunities_df()

    # Opp-type classification.
    sign_counts = (
        df.groupby("timestamp")["smile_residual"]
        .agg(pos=lambda s: (s > 0).sum(), neg=lambda s: (s < 0).sum())
        .reset_index()
    )
    df = df.merge(sign_counts, on="timestamp", how="left")

    cond_cross = (
        ((df["smile_residual"] > 0) & (df["pos"] >= 2))
        | ((df["smile_residual"] < 0) & (df["neg"] >= 2))
    )
    df["opp_type"] = np.where(cond_cross, "cross_strike_arb", "smile_scalp")
    df = df.drop(columns=["pos", "neg"])

    # Top N per timestamp.
    df = df.sort_values(["timestamp", "score"], ascending=[True, False])
    df = df.groupby("timestamp", group_keys=False).head(top_n)

    # Output formatting.
    df["opp_id"] = (
        df["timestamp"].astype(str) + "_" + df["strike"].astype(str) + "_" + df["side"].astype(str)
    )
    df["strikes"] = df["strike"].apply(lambda x: [int(x)])
    df["sides"] = df["side"].apply(lambda x: [x])
    df["expected_halflife"] = np.nan

    out_cols = [f.name for f in Opportunity.__dataclass_fields__.values()]
    out = df[out_cols].copy()
    return out


def _empty_opportunities_df() -> pd.DataFrame:
    """Return an empty opportunities DataFrame with the Opportunity schema."""
    columns = [f.name for f in Opportunity.__dataclass_fields__.values()]
    return pd.DataFrame(columns=columns)
