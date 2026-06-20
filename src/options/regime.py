"""Market regime classifier per options-todolist.md item #23."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.options.schema import REGIME_SCHEMA


def _autocorr_lag1(x: np.ndarray) -> float:
    """Lag-1 autocorrelation of a 1-D array."""
    n = len(x)
    if n < 2:
        return np.nan
    x_demeaned = x - np.mean(x)
    c0 = np.dot(x_demeaned, x_demeaned)
    if c0 < 1e-12:
        return 0.0
    c1 = np.dot(x_demeaned[:-1], x_demeaned[1:])
    return float(c1 / c0)


def _classify_smile_regime(r2: float, max_residual: float) -> str:
    if r2 > 0.85 and max_residual < 0.05:
        return "stable"
    if r2 > 0.70:
        return "transitioning"
    return "broken"


def _classify_market_regime(mean_spread_mid_ratio: float) -> str:
    if np.isnan(mean_spread_mid_ratio):
        return "normal"
    if mean_spread_mid_ratio > 0.005:
        return "wide"
    if mean_spread_mid_ratio < 0.001:
        return "tight"
    return "normal"


def _strategy_gate(smile_regime: str, market_regime: str) -> str:
    if smile_regime == "stable" and market_regime != "wide":
        return "smile_scalp"
    if smile_regime == "broken" and market_regime == "wide":
        return "cross_strike_arb"
    return "no_trade"


def _compute_underlying_regime(prices: pd.Series) -> str:
    """Classify the underlying regime from a price series.

    Uses simple returns and lag-1 autocorrelation on the available window
    (at most the last 20 ticks).
    """
    clean = prices.dropna().values
    if len(clean) < 2:
        return "choppy"
    returns = np.diff(clean) / np.where(clean[:-1] != 0, clean[:-1], np.nan)
    if len(returns) < 2:
        return "choppy"
    acf = _autocorr_lag1(returns)
    if np.isnan(acf):
        return "choppy"
    if acf > 0.3:
        return "trending"
    if acf < -0.1:
        return "mean_reverting"
    return "choppy"


def detect_regimes(
    chain_df: pd.DataFrame,
    fit_quality_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Classify smile, underlying, market regimes and derive strategy gate.

    Parameters
    ----------
    chain_df:
        Normalized option chain (see ``OPTION_CHAIN_SCHEMA``).
    fit_quality_df:
        Optional pre-computed smile fit quality with columns
        ``timestamp``, ``r2``, ``max_residual``.  If ``None`` it is
        computed internally via ``src.options.smile.fit_smiles``.

    Returns
    -------
    pd.DataFrame
        One row per timestamp with columns matching ``REGIME_SCHEMA``.
    """
    if chain_df.empty:
        return pd.DataFrame({
            col: pd.Series(dtype=dtype) for col, dtype in REGIME_SCHEMA.items()
        })


    if fit_quality_df is None:
        from src.options.smile import fit_smiles
        _updated_chain, fit_quality_df = fit_smiles(chain_df)

    # Per-timestamp aggregates needed for market and underlying regimes.
    ts_agg = (
        chain_df.groupby("timestamp")
        .agg(mean_spread=("spread", "mean"), mean_mid=("mid", "mean"))
        .reset_index()
    )

    # Underlying mid should be constant per timestamp; take first non-null.
    underlying_mid = (
        chain_df.groupby("timestamp")["underlying_mid"]
        .apply(lambda s: s.dropna().iloc[0] if s.dropna().size > 0 else np.nan)
        .reset_index(name="underlying_mid")
    )
    ts_agg = ts_agg.merge(underlying_mid, on="timestamp")

    # Market regime.
    ts_agg["spread_mid_ratio"] = np.where(
        ts_agg["mean_mid"] > 0,
        ts_agg["mean_spread"] / ts_agg["mean_mid"],
        np.nan,
    )
    ts_agg["market_regime"] = ts_agg["spread_mid_ratio"].apply(_classify_market_regime)

    # Underlying regime with rolling window (last 20 ticks or all available).
    ts_agg = ts_agg.sort_values("timestamp").reset_index(drop=True)
    underlying_regimes: list[str] = []
    for i in range(len(ts_agg)):
        start = max(0, i - 19)          # inclusive start -> 20 values max
        window = ts_agg.iloc[start : i + 1]["underlying_mid"]
        underlying_regimes.append(_compute_underlying_regime(window))
    ts_agg["underlying_regime"] = underlying_regimes

    # Smile regime from fit quality.
    result = ts_agg.merge(fit_quality_df, on="timestamp", how="left")
    result["r2"] = result["r2"].fillna(0.0)
    result["max_residual"] = result["max_residual"].fillna(np.inf)

    result["smile_regime"] = result.apply(
        lambda row: _classify_smile_regime(row["r2"], row["max_residual"]),
        axis=1,
    )

    # Strategy gate.
    result["strategy_gate"] = result.apply(
        lambda row: _strategy_gate(row["smile_regime"], row["market_regime"]),
        axis=1,
    )

    out = result[list(REGIME_SCHEMA.keys())].copy()
    for col, dtype in REGIME_SCHEMA.items():
        out[col] = out[col].astype(dtype)
    return out
