"""Scenario simulator / stress tester per options-todolist.md item #15.

Revalues the full option book under underlying and IV shocks using
Black-Scholes.  Returns a scenario grid with total P&L and a simplified
Taylor decomposition into delta, gamma, vega and theta components.
"""

from __future__ import annotations

import itertools

import pandas as pd

from src.analyzer.options_pricer import bs_call, bs_gamma, bs_put, bs_theta, bs_vega
from src.options.schema import validate_chain_df


def _bs_price(S: float, K: float, T: float, sigma: float, side: str) -> float:
    """Scalar Black-Scholes price (call or put)."""
    if side == "C":
        return bs_call(S, K, T, sigma)[0]
    return bs_put(S, K, T, sigma)[0]


def _compute_row_greeks(row: pd.Series) -> pd.Series:
    """Return price, delta, gamma, theta, vega for a single chain row."""
    S = float(row["underlying_mid"])
    K = float(row["strike"])
    T = float(row["tte"])
    sigma = float(row["iv"])
    side = row["side"]

    if side == "C":
        price, delta = bs_call(S, K, T, sigma)
        theta = bs_theta(S, K, T, sigma, side="C")
    else:
        price, delta = bs_put(S, K, T, sigma)
        theta = bs_theta(S, K, T, sigma, side="P")

    gamma = bs_gamma(S, K, T, sigma)
    vega = bs_vega(S, K, T, sigma)

    return pd.Series({
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "theta": theta,
        "vega": vega,
    })


def run_scenarios(
    chain_df: pd.DataFrame,
    positions_df: pd.DataFrame,
    s_shocks: list[float] | None = None,
    iv_shocks: list[float] | None = None,
    dt: float = 1.0 / 252.0,
) -> pd.DataFrame:
    """Return a scenario grid with P&L and Taylor-decomposed greek contributions.

    For every combination of *s_shocks* and *iv_shocks* the book is re-priced
    with:

        S'  = S * (1 + s_shock)
        IV' = IV * (1 + iv_shock)
        T'  = max(T - dt, 0)

    The total P&L is ``position * (new_price - old_price)`` summed across
    all legs.  The simplified Taylor components are:

        delta_pnl ≈ Σ position_i * delta_i * dS_i
        gamma_pnl ≈ Σ position_i * 0.5 * gamma_i * dS_i²
        vega_pnl  ≈ Σ position_i * vega_i * dIV_i
        theta_pnl ≈ Σ position_i * theta_i * dt

    where ``dS_i = S_i * s_shock`` and ``dIV_i = IV_i * iv_shock``.

    Edge cases
    ----------
    * Empty *chain_df* or *positions_df* → empty DataFrame with the correct
      columns.
    * Missing required columns → empty DataFrame.
    * T=0 after decay or IV=0 → BS functions return intrinsic value.
    """
    columns = [
        "s_shock",
        "iv_shock",
        "total_pnl",
        "delta_pnl",
        "gamma_pnl",
        "vega_pnl",
        "theta_pnl",
    ]

    if chain_df.empty or positions_df.empty:
        return pd.DataFrame({col: pd.Series(dtype="float64") for col in columns})

    if s_shocks is None:
        s_shocks = [-0.10, -0.05, 0.0, 0.05, 0.10]
    if iv_shocks is None:
        iv_shocks = [-0.20, -0.10, 0.0, 0.10, 0.20]

    # Cap grid size to prevent accidental CPU exhaustion
    _MAX_GRID = 10_000
    if len(s_shocks) * len(iv_shocks) > _MAX_GRID:
        raise ValueError(
            f"Scenario grid too large: {len(s_shocks)} x {len(iv_shocks)} = "
            f"{len(s_shocks) * len(iv_shocks)} > {_MAX_GRID}. Reduce shocks."
        )

    # Normalise chain and keep only columns we need
    chain = validate_chain_df(chain_df)
    chain_cols = ["underlying_mid", "strike", "side", "tte", "iv"]
    if "timestamp" in chain.columns:
        chain_cols.insert(0, "timestamp")

    missing_chain = [c for c in chain_cols if c not in chain.columns]
    if missing_chain:
        return pd.DataFrame({col: pd.Series(dtype="float64") for col in columns})

    chain = chain[chain_cols].copy()

    # Normalise positions
    pos_cols = ["strike", "side", "position"]
    if "timestamp" in positions_df.columns:
        pos_cols.insert(0, "timestamp")

    missing_pos = [c for c in pos_cols if c not in positions_df.columns]
    if missing_pos:
        return pd.DataFrame({col: pd.Series(dtype="float64") for col in columns})

    pos = positions_df[pos_cols].copy()

    # Merge on common keys
    merge_keys = ["strike", "side"]
    if "timestamp" in chain.columns and "timestamp" in pos.columns:
        merge_keys.insert(0, "timestamp")

    df = chain.merge(pos, on=merge_keys, how="inner")
    if df.empty:
        return pd.DataFrame({col: pd.Series(dtype="float64") for col in columns})

    # Coerce numeric types
    df["iv"] = pd.to_numeric(df["iv"], errors="coerce").fillna(0.0)
    df["tte"] = pd.to_numeric(df["tte"], errors="coerce").fillna(0.0)
    df["underlying_mid"] = pd.to_numeric(df["underlying_mid"], errors="coerce")
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
    df["position"] = pd.to_numeric(df["position"], errors="coerce").fillna(0).astype(int)

    # Precompute current BS price and greeks
    greeks = df.apply(_compute_row_greeks, axis=1)
    df = pd.concat([df.reset_index(drop=True), greeks.reset_index(drop=True)], axis=1)

    results: list[dict[str, float]] = []
    for s_shock, iv_shock in itertools.product(s_shocks, iv_shocks):
        dS = df["underlying_mid"] * s_shock
        dIV = df["iv"] * iv_shock

        # Full revaluation under shocked parameters
        new_prices: list[float] = []
        for _, row in df.iterrows():
            new_S = row["underlying_mid"] * (1.0 + s_shock)
            new_T = max(row["tte"] - dt, 0.0)
            new_sigma = row["iv"] * (1.0 + iv_shock)
            new_prices.append(_bs_price(new_S, row["strike"], new_T, new_sigma, row["side"]))

        total_pnl = (df["position"] * (pd.Series(new_prices) - df["price"])).sum()

        delta_pnl = (df["position"] * df["delta"] * dS).sum()
        gamma_pnl = (df["position"] * 0.5 * df["gamma"] * dS ** 2).sum()
        vega_pnl = (df["position"] * df["vega"] * dIV).sum()
        theta_pnl = (df["position"] * df["theta"] * dt).sum()

        results.append({
            "s_shock": float(s_shock),
            "iv_shock": float(iv_shock),
            "total_pnl": float(total_pnl),
            "delta_pnl": float(delta_pnl),
            "gamma_pnl": float(gamma_pnl),
            "vega_pnl": float(vega_pnl),
            "theta_pnl": float(theta_pnl),
        })

    out = pd.DataFrame(results)
    return out[columns]
