"""Option chain normalizer: raw market data → clean normalized chain."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.analyzer.options_pricer import (
    compute_moneyness,
    implied_vol,
    implied_vol_put,
)
from src.options.schema import OPTION_CHAIN_SCHEMA

_INPUT_COLUMNS = [
    "timestamp",
    "underlying_mid",
    "strike",
    "side",
    "tte",
    "bid",
    "ask",
    "depth_bid",
    "depth_ask",
    "last_trade_price",
    "last_trade_qty",
    "last_trade_side",
]


def _normalize_side(side: str) -> str:
    s = str(side).strip().upper()
    if s in ("CALL", "C"):
        return "C"
    if s in ("PUT", "P"):
        return "P"
    return s


def _compute_iv(mid: float, S: float, K: float, T: float, side: str) -> float | None:
    if T <= 0:
        return None
    if side == "C":
        return implied_vol(market_price=mid, S=S, K=K, T=T, r=0.0)
    return implied_vol_put(market_price=mid, S=S, K=K, T=T, r=0.0)

def normalize_chain(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a raw option-chain DataFrame to the canonical schema.

    Parameters
    ----------
    raw_df:
        DataFrame with at least the columns listed in ``_INPUT_COLUMNS``.

    Returns
    -------
    pd.DataFrame
        DataFrame matching ``OPTION_CHAIN_SCHEMA``.

    Raises
    ------
    ValueError
        If required input columns are missing or if ``side`` contains
        un-normalizable values.

    Note
    ----
    IV is computed with r=0.0 (risk-free rate unknown at normalization time).
    """
    if raw_df.empty:
        return pd.DataFrame({col: pd.Series(dtype=dtype) for col, dtype in OPTION_CHAIN_SCHEMA.items()})

    missing = [c for c in _INPUT_COLUMNS if c not in raw_df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = raw_df[_INPUT_COLUMNS].copy()
    df["side"] = df["side"].apply(_normalize_side)

    invalid_sides = df.loc[~df["side"].isin(["C", "P"]), "side"].unique().tolist()
    if invalid_sides:
        raise ValueError(f"Invalid side values: {invalid_sides}")

    df["mid"] = (df["bid"] + df["ask"]) / 2.0
    df["spread"] = df["ask"] - df["bid"]
    tte = df["tte"].values
    mask = tte > 0
    m = np.zeros_like(tte, dtype=float)
    m[mask] = np.log(df["strike"].values[mask] / df["underlying_mid"].values[mask]) / np.sqrt(tte[mask])
    df["moneyness"] = m
    df["iv"] = list(
        map(
            _compute_iv,
            df["mid"],
            df["underlying_mid"],
            df["strike"],
            df["tte"],
            df["side"],
        )
    )
    df["smile_residual"] = np.nan
    df["theo_residual"] = np.nan

    out = df[list(OPTION_CHAIN_SCHEMA.keys())].copy()
    for col, dtype in OPTION_CHAIN_SCHEMA.items():
        if dtype == "Int64":
            out[col] = out[col].astype("Int64")
        else:
            out[col] = out[col].astype(dtype)

    return out
