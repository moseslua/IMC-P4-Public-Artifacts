"""P&L attribution for options positions per options-todolist.md item #22.

Decomposes tick-to-tick P&L into delta, gamma, theta, and vega components
using a second-order Taylor expansion.
"""

from __future__ import annotations

import pandas as pd


# Columns returned by attribute_pnl
PNL_ATTRIBUTION_COLUMNS = [
    "timestamp",
    "delta_pnl",
    "gamma_pnl",
    "theta_pnl",
    "vega_pnl",
    "model_pnl",
    "actual_pnl",
    "residual_pnl",
]


def attribute_pnl(
    chain_df: pd.DataFrame,
    positions_df: pd.DataFrame,
    greeks_df: pd.DataFrame,
) -> pd.DataFrame:
    """Decompose P&L into greek-driven components.

    For each (strike, side) transition ``t -> t+1``:

    * ``dS``   = underlying_mid(t+1) - underlying_mid(t)
    * ``dIV``  = iv(t+1) - iv(t)
    * ``dt``   = 1
    * ``delta_pnl``  = delta(t) * dS
    * ``gamma_pnl``  = 0.5 * gamma(t) * dS ** 2
    * ``theta_pnl``  = theta(t) * dt
    * ``vega_pnl``   = vega(t) * dIV
    * ``model_pnl``  = sum of the four greek P&Ls
    * ``actual_pnl`` = position(t) * (mid(t+1) - mid(t))
    * ``residual_pnl`` = actual_pnl - model_pnl

    Results are aggregated by ``timestamp`` (the later timestamp, i.e. t+1).

    Edge cases:
    * Any empty input → empty DataFrame with the correct columns.
    * Single unique timestamp → empty (no transitions possible).
    * ``iv`` is None/NaN at time ``t`` → all model components are zero;
      residual equals actual_pnl.
    * ``position`` is 0 → actual_pnl and model_pnl are both zero.
    """
    if chain_df.empty or positions_df.empty or greeks_df.empty:
        return pd.DataFrame({col: pd.Series(dtype="float64") for col in PNL_ATTRIBUTION_COLUMNS})

    # ------------------------------------------------------------------
    # 1. Select and merge the minimal column set
    # ------------------------------------------------------------------
    chain = chain_df[
        ["timestamp", "strike", "side", "underlying_mid", "mid", "iv"]
    ].copy()
    pos = positions_df[["timestamp", "strike", "side", "position"]].copy()
    greeks = greeks_df[
        ["timestamp", "strike", "side", "delta", "gamma", "theta", "vega"]
    ].copy()

    df = chain.merge(pos, on=["timestamp", "strike", "side"], how="left")
    df["position"] = df["position"].fillna(0).astype("int64")

    df = df.merge(greeks, on=["timestamp", "strike", "side"], how="left")
    for col in ("delta", "gamma", "theta", "vega"):
        df[col] = df[col].fillna(0.0)

    # ------------------------------------------------------------------
    # 2. Sort and compute lagged values per (strike, side) series
    # ------------------------------------------------------------------
    df = df.sort_values(["strike", "side", "timestamp"]).reset_index(drop=True)

    group_cols = ["strike", "side"]
    df["S_prev"] = df.groupby(group_cols)["underlying_mid"].shift(1)
    df["mid_prev"] = df.groupby(group_cols)["mid"].shift(1)
    df["iv_prev"] = df.groupby(group_cols)["iv"].shift(1)
    df["position_prev"] = df.groupby(group_cols)["position"].shift(1)
    df["delta_prev"] = df.groupby(group_cols)["delta"].shift(1)
    df["gamma_prev"] = df.groupby(group_cols)["gamma"].shift(1)
    df["theta_prev"] = df.groupby(group_cols)["theta"].shift(1)
    df["vega_prev"] = df.groupby(group_cols)["vega"].shift(1)

    # Drop rows that have no predecessor (no transition possible)
    df = df.dropna(subset=["S_prev", "mid_prev"]).copy()

    if df.empty:
        return pd.DataFrame({col: pd.Series(dtype="float64") for col in PNL_ATTRIBUTION_COLUMNS})

    # ------------------------------------------------------------------
    # 3. Compute changes and P&L components
    # ------------------------------------------------------------------
    df["dS"] = df["underlying_mid"] - df["S_prev"]
    df["dIV"] = (df["iv"] - df["iv_prev"]).fillna(0.0)
    dt = 1.0

    df["actual_pnl"] = df["position_prev"] * (df["mid"] - df["mid_prev"])

    df["delta_pnl"] = df["delta_prev"] * df["dS"]
    df["gamma_pnl"] = 0.5 * df["gamma_prev"] * df["dS"] * df["dS"]
    df["theta_pnl"] = df["theta_prev"] * dt
    df["vega_pnl"] = df["vega_prev"] * df["dIV"]

    # Missing greeks at time t (iv was None) → model components must be zero
    missing_greeks = df["iv_prev"].isna()
    df.loc[missing_greeks, ["delta_pnl", "gamma_pnl", "theta_pnl", "vega_pnl"]] = 0.0

    df["model_pnl"] = (
        df["delta_pnl"] + df["gamma_pnl"] + df["theta_pnl"] + df["vega_pnl"]
    )
    df["residual_pnl"] = df["actual_pnl"] - df["model_pnl"]

    # ------------------------------------------------------------------
    # 4. Aggregate by timestamp (t+1) across all positions
    # ------------------------------------------------------------------
    agg = (
        df.groupby("timestamp")
        .agg(
            delta_pnl=("delta_pnl", "sum"),
            gamma_pnl=("gamma_pnl", "sum"),
            theta_pnl=("theta_pnl", "sum"),
            vega_pnl=("vega_pnl", "sum"),
            model_pnl=("model_pnl", "sum"),
            actual_pnl=("actual_pnl", "sum"),
            residual_pnl=("residual_pnl", "sum"),
        )
        .reset_index()
    )

    # Ensure column order matches contract
    return agg[PNL_ATTRIBUTION_COLUMNS]
