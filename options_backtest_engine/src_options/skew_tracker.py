"""Skew tracker — smile shape metrics over time (#9)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _nearest_moneyness_iv(
    grp: pd.DataFrame, target: float, side: str
) -> float | None:
    """Return IV of the row with moneyness closest to *target* for a given side."""
    sub = grp[(grp["side"] == side) & grp["iv"].notna()]
    if sub.empty:
        return None
    idx = (sub["moneyness"] - target).abs().idxmin()
    return float(sub.loc[idx, "iv"])


def _atm_iv(grp: pd.DataFrame) -> float | None:
    """Return IV of the row with moneyness closest to 0 (any side)."""
    valid = grp[grp["iv"].notna()]
    if valid.empty:
        return None
    idx = valid["moneyness"].abs().idxmin()
    return float(valid.loc[idx, "iv"])


def _butterfly_metric(grp: pd.DataFrame) -> float | None:
    """Discrete second derivative around ATM: (IV_low - 2*IV_atm + IV_high) / dK^2."""
    valid = grp[grp["iv"].notna()].copy()
    if valid.empty:
        return None

    # Find ATM row.
    atm_idx = valid["moneyness"].abs().idxmin()
    atm_row = valid.loc[atm_idx]
    atm_strike = float(atm_row["strike"])
    atm_iv = float(atm_row["iv"])

    # Nearest strike below ATM with valid IV.
    lower = valid[valid["strike"] < atm_strike]
    if lower.empty:
        return None
    low_row = lower.loc[lower["strike"].idxmax()]
    low_strike = float(low_row["strike"])
    low_iv = float(low_row["iv"])

    # Nearest strike above ATM with valid IV.
    upper = valid[valid["strike"] > atm_strike]
    if upper.empty:
        return None
    high_row = upper.loc[upper["strike"].idxmin()]
    high_strike = float(high_row["strike"])
    high_iv = float(high_row["iv"])

    dK = (high_strike - low_strike) / 2.0
    if dK == 0:
        return None

    return (low_iv - 2.0 * atm_iv + high_iv) / (dK ** 2)


def _skewness(grp: pd.DataFrame) -> float | None:
    """Standardized third moment of the IV distribution."""
    ivs = grp["iv"].dropna()
    if len(ivs) < 3:
        return None
    mean = ivs.mean()
    std = ivs.std(ddof=1)
    if std == 0 or pd.isna(std):
        return None
    n = len(ivs)
    # Unbiased skewness estimator (Fisher-Pearson).
    m3 = ((ivs - mean) ** 3).mean()
    return (np.sqrt(n * (n - 1)) / (n - 2)) * (m3 / (std ** 3))


def track_skew(chain_df: pd.DataFrame) -> pd.DataFrame:
    """Returns per-timestamp: risk_reversal_25d, butterfly_metric, skewness.

    Parameters
    ----------
    chain_df:
        Normalized option chain. Must contain ``timestamp``, ``side``,
        ``moneyness``, ``strike``, and ``iv``.

    Returns
    -------
    pd.DataFrame
        One row per unique timestamp with columns
        ``timestamp``, ``risk_reversal_25d``, ``butterfly_metric``, ``skewness``.
    """
    if chain_df.empty:
        cols = ["timestamp", "risk_reversal_25d", "butterfly_metric", "skewness"]
        return pd.DataFrame({col: pd.Series(dtype="float64") for col in cols})

    rows: list[dict] = []
    for ts, grp in chain_df.groupby("timestamp", sort=True):
        put_iv_25 = _nearest_moneyness_iv(grp, -0.5, "P")
        call_iv_25 = _nearest_moneyness_iv(grp, 0.5, "C")

        if put_iv_25 is not None and call_iv_25 is not None:
            risk_reversal = put_iv_25 - call_iv_25
        else:
            risk_reversal = np.nan

        butterfly = _butterfly_metric(grp)
        skew = _skewness(grp)

        rows.append({
            "timestamp": float(ts),
            "risk_reversal_25d": risk_reversal,
            "butterfly_metric": butterfly,
            "skewness": skew,
        })

    result = pd.DataFrame(rows)
    if result.empty:
        cols = ["timestamp", "risk_reversal_25d", "butterfly_metric", "skewness"]
        return pd.DataFrame({col: pd.Series(dtype="float64") for col in cols})

    for col in result.columns:
        result[col] = result[col].astype("float64")

    return result.reset_index(drop=True)
