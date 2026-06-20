"""Portfolio greeks computation per options-todolist.md item #13.

Depends on src/analyzer/options_pricer for closed-form Black-Scholes greeks
and src/options/schema for DataFrame schemas.
"""

from __future__ import annotations

import pandas as pd

from src.analyzer.options_pricer import (
    bs_call,
    bs_charm,
    bs_gamma,
    bs_put,
    bs_theta,
    bs_vanna,
    bs_vega,
)
from src.options.schema import GREEKS_SCHEMA


def compute_greeks(
    chain_df: pd.DataFrame,
    positions_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return a DataFrame with GREEKS_SCHEMA columns.

    Each row corresponds to one (timestamp, strike, side) from *chain_df*.
    If *positions_df* is supplied it must contain at minimum the columns
    ``timestamp``, ``strike``, ``side`` and ``position``.  Any option in
    *chain_df* without a matching row in *positions_df* is treated as having
    position ``0``.

    Edge-case handling:
    * ``iv`` is None → all greeks are ``0.0``.
    * ``T <= 0`` or ``sigma <= 0`` → boundary values (intrinsic-only delta,
      zero gamma/theta/vega/vanna/charm).
    * Empty input → empty output with the correct schema.
    """
    if chain_df.empty:
        return pd.DataFrame({col: pd.Series(dtype=dtype) for col, dtype in GREEKS_SCHEMA.items()})

    df = chain_df[["timestamp", "underlying_mid", "strike", "side", "tte", "mid", "iv"]].copy()

    # Merge positions (default 0)
    if positions_df is not None and not positions_df.empty:
        pos = positions_df[["timestamp", "strike", "side", "position"]].copy()
        df = df.merge(pos, on=["timestamp", "strike", "side"], how="left")
    else:
        df["position"] = 0

    df["position"] = df["position"].fillna(0).astype("int64")

    # Scalar greeks per row
    def _row_greeks(row: pd.Series) -> dict[str, float]:
        S = float(row["underlying_mid"])
        K = int(row["strike"])
        T = float(row["tte"])
        sigma = row["iv"]
        side = row["side"]
        pos = int(row["position"])

        if sigma is None or pd.isna(sigma):
            return {
                "position": pos,
                "delta": 0.0,
                "gamma": 0.0,
                "theta": 0.0,
                "vega": 0.0,
                "vanna": 0.0,
                "charm": 0.0,
                "notional": 0.0,
            }

        sigma = float(sigma)

        if side == "C":
            price, delta = bs_call(S, K, T, sigma)
        else:
            price, delta = bs_put(S, K, T, sigma)

        gamma = bs_gamma(S, K, T, sigma)
        theta = bs_theta(S, K, T, sigma, side=side)
        vega = bs_vega(S, K, T, sigma)
        vanna = bs_vanna(S, K, T, sigma)
        charm = bs_charm(S, K, T, sigma, side=side)

        notional = pos * S  # standard notional definition

        return {
            "position": pos,
            "delta": delta * pos,
            "gamma": gamma * pos,
            "theta": theta * pos,
            "vega": vega * pos,
            "vanna": vanna * pos,
            "charm": charm * pos,
            "notional": notional,
        }

    greeks = df.apply(_row_greeks, axis=1, result_type="expand")
    out = pd.concat([df[["timestamp", "strike", "side"]], greeks], axis=1)

    # Ensure column order and dtypes match schema
    out = out[list(GREEKS_SCHEMA.keys())]
    for col, dtype in GREEKS_SCHEMA.items():
        if dtype == "str":
            out[col] = out[col].astype("object")
        else:
            out[col] = out[col].astype(dtype)

    return out
