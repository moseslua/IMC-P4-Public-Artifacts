"""Inventory skew adjuster per options-todolist.md item #14.

Given current portfolio greeks and the current option chain, compute
quote skew and size adjustments to reduce unwanted directional or
convexity exposure.
"""

from __future__ import annotations

import pandas as pd


def compute_inventory_skew(
    greeks_df: pd.DataFrame,
    chain_df: pd.DataFrame,
    delta_skew_factor: float = 0.5,
    gamma_size_cap: float = 10.0,
    vega_size_cap: float = 50.0,
    delta_threshold: float = 5.0,
    base_size: float = 1.0,
) -> pd.DataFrame:
    """Return per-strike adjustments merged with *chain_df* columns.

    Columns added to the output:
        bid_offset      – additive adjustment to the bid quote.
        ask_offset      – additive adjustment to the ask quote.
        max_size        – cap on quote size after gamma/vega concentration
                          scaling.
        skew_direction  – ``"bullish"``, ``"bearish"`` or ``"neutral"``.

    Parameters
    ----------
    greeks_df:
        DataFrame with at minimum ``delta``, ``gamma``, ``vega`` columns.
        Typically the output of :func:`src.options.greeks.compute_greeks`.
    chain_df:
        DataFrame representing the current option chain.  Must contain
        ``timestamp``, ``strike``, ``side`` for row alignment.
    delta_skew_factor:
        Multiplier converting portfolio delta into bid/ask offsets.
    gamma_size_cap:
        Gamma level at which quote size is driven to zero.
    vega_size_cap:
        Vega level at which quote size is driven to zero.
    delta_threshold:
        Absolute delta level that triggers a non-``"neutral"``
        ``skew_direction`` label.
    base_size:
        Default quote size before gamma/vega scaling.

    Raises
    ------
    ValueError
        If required columns are missing from *greeks_df* or *chain_df*.
    """
    # -- Validate inputs ---------------------------------------------------
    required_greeks = {"delta", "gamma", "vega"}
    missing_greeks = required_greeks - set(greeks_df.columns)
    if missing_greeks:
        raise ValueError(f"greeks_df missing required columns: {missing_greeks}")

    required_chain = {"timestamp", "strike", "side"}
    missing_chain = required_chain - set(chain_df.columns)
    if missing_chain:
        raise ValueError(f"chain_df missing required columns: {missing_chain}")
    if gamma_size_cap <= 0:
        raise ValueError("gamma_size_cap must be positive")
    if vega_size_cap <= 0:
        raise ValueError("vega_size_cap must be positive")

    # -- Portfolio-level aggregation ---------------------------------------
    if greeks_df.empty:
        portfolio_delta = 0.0
        portfolio_gamma = 0.0
        portfolio_vega = 0.0
    else:
        portfolio_delta = float(greeks_df["delta"].sum())
        portfolio_gamma = float(greeks_df["gamma"].sum())
        portfolio_vega = float(greeks_df["vega"].sum())

    # -- Direction label ---------------------------------------------------
    if portfolio_delta > delta_threshold:
        skew_direction = "bearish"
    elif portfolio_delta < -delta_threshold:
        skew_direction = "bullish"
    else:
        skew_direction = "neutral"

    # -- Delta skew offsets ------------------------------------------------
    bid_offset = -portfolio_delta * delta_skew_factor
    ask_offset = portfolio_delta * delta_skew_factor

    # -- Size caps ---------------------------------------------------------
    gamma_scalar = max(0.0, 1.0 - abs(portfolio_gamma) / gamma_size_cap)
    vega_scalar = max(0.0, 1.0 - abs(portfolio_vega) / vega_size_cap)
    max_size = base_size * min(gamma_scalar, vega_scalar)

    # -- Merge with chain --------------------------------------------------
    out = chain_df.copy()
    out["bid_offset"] = bid_offset
    out["ask_offset"] = ask_offset
    out["max_size"] = max_size
    out["skew_direction"] = skew_direction

    return out
