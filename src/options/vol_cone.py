"""Volatility cone — current IV vs historical distribution (#8)."""

from __future__ import annotations

import numpy as np
import pandas as pd


_ATM_DELTA = 0.05  # tolerance for selecting ATM rows


def _extract_atm_iv(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per timestamp with the ATM IV (moneyness closest to 0)."""
    if df.empty:
        return pd.DataFrame(
            columns=["timestamp", "underlying_mid", "iv"], dtype="float64"
        )

    atm_rows: list[pd.Series] = []
    for ts, grp in df.groupby("timestamp", sort=True):
        # Select row with |moneyness| closest to 0 among rows with valid IV.
        valid = grp[grp["iv"].notna()]
        if valid.empty:
            continue
        idx = valid["moneyness"].abs().idxmin()
        row = valid.loc[idx]
        atm_rows.append(row)

    if not atm_rows:
        return pd.DataFrame(
            columns=["timestamp", "underlying_mid", "iv"], dtype="float64"
        )

    atm_df = pd.DataFrame(atm_rows)[["timestamp", "underlying_mid", "iv"]].copy()
    atm_df = atm_df.sort_values("timestamp").reset_index(drop=True)
    atm_df = atm_df.rename(columns={"iv": "atm_iv"})
    return atm_df


def _realized_vol(underlying: pd.Series, window: int) -> pd.Series:
    """Annualized realized volatility from a sorted underlying-mid series."""
    if len(underlying) < 2:
        return pd.Series(index=underlying.index, dtype="float64")
    log_returns = np.log(underlying / underlying.shift(1))
    # Annualize assuming ~252 trading days per year.
    ann_factor = np.sqrt(252)
    rv = log_returns.rolling(window=window, min_periods=2).std() * ann_factor
    return rv


def _iv_percentile(series: pd.Series) -> pd.Series:
    """Percentile rank of each value within its own series (inclusive)."""
    if series.empty or series.nunique() <= 1:
        return pd.Series(np.nan, index=series.index)
    # Use scipy-like percentile: proportion of values strictly less than current
    # plus half the proportion equal to current.
    sorted_vals = np.sort(series.values)
    n = len(sorted_vals)
    ranks = []
    for v in series.values:
        lower = np.searchsorted(sorted_vals, v, side="left")
        upper = np.searchsorted(sorted_vals, v, side="right")
        pct = (lower + (upper - lower) / 2.0) / n
        ranks.append(pct)
    return pd.Series(ranks, index=series.index)


def _iv_rank(series: pd.Series) -> pd.Series:
    """(current - min) / (max - min) over the full series."""
    s_min = series.min()
    s_max = series.max()
    denom = s_max - s_min
    if denom == 0 or pd.isna(denom):
        return pd.Series(np.nan, index=series.index)
    return (series - s_min) / denom


def compute_vol_cone(
    chain_df: pd.DataFrame,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """Returns per-timestamp: iv_rank, iv_percentile, rv_20d, rv_60d, atm_iv.

    Parameters
    ----------
    chain_df:
        Normalized option chain. Must contain ``timestamp``,
        ``underlying_mid``, ``moneyness``, and ``iv``.
    windows:
        Rolling windows (in observations) for realized-vol computation.
        Defaults to ``[20, 60]``.

    Returns
    -------
    pd.DataFrame
        One row per unique timestamp with columns
        ``timestamp``, ``iv_rank``, ``iv_percentile``,
        ``rv_20d``, ``rv_60d``, ``atm_iv``.
    """
    if windows is None:
        windows = [20, 60]

    # Ensure the canonical output columns are always computed.
    all_windows = sorted(set(windows + [20, 60]))

    if chain_df.empty:
        cols = ["timestamp", "iv_rank", "iv_percentile", "rv_20d", "rv_60d", "atm_iv"]
        return pd.DataFrame({col: pd.Series(dtype="float64") for col in cols})

    atm_df = _extract_atm_iv(chain_df)
    if atm_df.empty:
        cols = ["timestamp", "iv_rank", "iv_percentile", "rv_20d", "rv_60d", "atm_iv"]
        return pd.DataFrame({col: pd.Series(dtype="float64") for col in cols})

    # Realized vol per window.
    for w in all_windows:
        col_name = f"rv_{w}d"
        atm_df[col_name] = _realized_vol(atm_df["underlying_mid"], w)
    # IV rank & percentile over the full session (all timestamps observed).
    atm_df["iv_rank"] = _iv_rank(atm_df["atm_iv"])
    atm_df["iv_percentile"] = _iv_percentile(atm_df["atm_iv"])

    result = atm_df[[
        "timestamp",
        "iv_rank",
        "iv_percentile",
        "rv_20d",
        "rv_60d",
        "atm_iv",
    ]].copy()

    for col in result.columns:
        result[col] = result[col].astype("float64")

    return result.reset_index(drop=True)
