"""Execution cost and liquidity analytics for option chains.

- Slippage model fitting (heuristic or regression)
- Liquidity scoring per chain row
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def fit_slippage_model(
    chain_df: pd.DataFrame,
    fills_df: pd.DataFrame | None = None,
) -> dict:
    """Fit a slippage model to option chain (and optionally fill) data.

    With ``fills_df`` a linear regression is run on:
    ``fill_slippage = fill_price - mid`` regressed on
    ``spread``, ``1/depth``, and ``|moneyness|``.

    Without fills a heuristic formula is returned:
    ``expected_slippage = spread * (1 + size / (depth + 1))``.

    Parameters
    ----------
    chain_df:
        Option chain DataFrame.  Must contain at least the columns
        ``timestamp``, ``strike``, ``side``, ``bid``, ``ask``, ``mid``,
        ``spread``, ``moneyness``, ``depth_bid``, ``depth_ask``.
    fills_df:
        Optional fill-level DataFrame.  When provided must contain
        ``timestamp``, ``strike``, ``side``, ``fill_price``, ``size``.
        It is merged against ``chain_df`` on ``(timestamp, strike, side)``.

    Returns
    -------
    dict
        ``{"type": "heuristic" | "regression", "coeffs": {...}, "formula": str}``
    """
    if fills_df is None or fills_df.empty:
        return {
            "type": "heuristic",
            "coeffs": {},
            "formula": "spread * (1 + size / (depth + 1))",
        }

    # Merge fills with chain to obtain mid / spread / depth / moneyness
    merged = pd.merge(
        fills_df,
        chain_df[[
            "timestamp", "strike", "side",
            "mid", "spread", "moneyness",
            "depth_bid", "depth_ask",
        ]],
        on=["timestamp", "strike", "side"],
        how="inner",
    )

    if merged.empty:
        return {
            "type": "heuristic",
            "coeffs": {},
            "formula": "spread * (1 + size / (depth + 1))",
        }

    # Side-appropriate depth: ask depth when buying, bid depth when selling
    merged["depth"] = np.where(
        merged["side"] == "C",
        merged["depth_ask"],
        merged["depth_bid"],
    )
    merged["depth"] = merged["depth"].clip(lower=1)

    merged["fill_slippage"] = merged["fill_price"] - merged["mid"]
    merged["inverse_depth"] = 1.0 / merged["depth"]
    merged["abs_moneyness"] = merged["moneyness"].abs()

    # Simple linear regression via least-squares (numpy)
    X = np.column_stack([
        np.ones(len(merged)),
        merged["spread"].to_numpy(),
        merged["inverse_depth"].to_numpy(),
        merged["abs_moneyness"].to_numpy(),
    ])
    y = merged["fill_slippage"].to_numpy()

    coeffs, *_ = np.linalg.lstsq(X, y, rcond=None)
    intercept, beta_spread, beta_inv_depth, beta_abs_moneyness = coeffs

    return {
        "type": "regression",
        "coeffs": {
            "intercept": float(intercept),
            "spread": float(beta_spread),
            "inverse_depth": float(beta_inv_depth),
            "abs_moneyness": float(beta_abs_moneyness),
        },
        "formula": (
            f"{intercept:.4f} + {beta_spread:.4f}*spread + "
            f"{beta_inv_depth:.4f}*(1/depth) + "
            f"{beta_abs_moneyness:.4f}*|moneyness|"
        ),
    }


def score_liquidity(chain_df: pd.DataFrame) -> pd.DataFrame:
    """Compute liquidity metrics for every row of the option chain.

    Metrics computed:
    - ``liquidity_score`` = depth / (spread + 1)   (higher is better)
    - ``time_to_fill_est`` = spread / (depth + 1)   (lower is better)
    - ``depth_decay_rate`` = (depth[t-1] - depth[t]) / depth[t-1]

    ``depth`` is ``depth_bid + depth_ask`` (total displayed depth).
    ``depth_decay_rate`` is computed within each ``(strike, side)`` group
    and is ``NaN`` for the first observation of each group.

    Parameters
    ----------
    chain_df:
        Option chain DataFrame.  Must contain at least
        ``timestamp``, ``strike", "side", "spread", "depth_bid", "depth_ask"``.

    Returns
    -------
    pd.DataFrame
        DataFrame with the three liquidity columns (same row count as input).
    """
    if chain_df.empty:
        return pd.DataFrame(
            columns=["liquidity_score", "time_to_fill_est", "depth_decay_rate"]
        )

    df = chain_df.copy()
    df["depth"] = df["depth_bid"] + df["depth_ask"]

    # Ensure depth is non-negative
    df["depth"] = df["depth"].clip(lower=0)

    df["liquidity_score"] = df["depth"] / (df["spread"] + 1.0)
    df["time_to_fill_est"] = df["spread"] / (df["depth"] + 1.0)

    # Depth decay rate per (strike, side) group
    df = df.sort_values(["strike", "side", "timestamp"])
    df["depth_decay_rate"] = (
        df.groupby(["strike", "side"])["depth"]
        .transform(lambda s: s.shift(1).sub(s).div(s.shift(1)))
    )

    return df[["liquidity_score", "time_to_fill_est", "depth_decay_rate"]].copy()
