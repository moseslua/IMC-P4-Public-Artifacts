"""Term structure analyzer — options-todolist.md item #7.

Fits ATM IV as a function of time-to-expiry and extracts calendar-spread
residuals, slope, and curvature per timestamp.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


_TERM_STRUCTURE_SCHEMA = {
    "timestamp": "int64",
    "tte": "float64",
    "atm_iv": "float64",
    "fitted_iv": "float64",
    "residual": "float64",
    "slope": "float64",
    "curvature": "float64",
}


def analyze_term_structure(chain_df: pd.DataFrame) -> pd.DataFrame:
    """Return per-(timestamp, tte) term-structure metrics.

    For each timestamp with multiple tenors:

    1. Group by ``tte`` and pick the strike closest to ``underlying_mid`` as
       the ATM strike; its ``iv`` becomes the ATM IV for that tenor.
    2. Fit ``IV(tte) = a + b * tte`` via ordinary least squares across all
       valid ATM IVs at that timestamp.
    3. Compute ``residual = observed ATM_IV - fitted_IV`` for each tenor.
    4. ``slope = b`` (NaN if fewer than 2 tenors).
    5. ``curvature = mean of discrete second differences`` (NaN if fewer than
       3 tenors).

    Parameters
    ----------
    chain_df:
        Normalized option chain.  Must contain ``timestamp``,
        ``underlying_mid``, ``strike``, ``tte``, and ``iv``.

    Returns
    -------
    pd.DataFrame
        One row per ``(timestamp, tte)`` with columns ``timestamp``, ``tte``,
        ``atm_iv``, ``fitted_iv``, ``residual``, ``slope``, ``curvature``.
        Empty input yields an empty DataFrame with the correct schema.
    """
    if chain_df.empty:
        return pd.DataFrame(
            {col: pd.Series(dtype=dtype) for col, dtype in _TERM_STRUCTURE_SCHEMA.items()}
        )

    df = chain_df.copy()

    if "tte" not in df.columns:
        return pd.DataFrame(
            {col: pd.Series(dtype=dtype) for col, dtype in _TERM_STRUCTURE_SCHEMA.items()}
        )
    df = df[df["iv"].notna()].copy()
    if df.empty:
        return pd.DataFrame(
            {col: pd.Series(dtype=dtype) for col, dtype in _TERM_STRUCTURE_SCHEMA.items()}
        )

    rows: list[dict] = []

    for ts, grp in df.groupby("timestamp", sort=False):
        # --- 1. ATM IV per tte -------------------------------------------
        atm_rows: list[dict] = []
        for tte, tte_grp in grp.groupby("tte", sort=False):
            # Strike closest to underlying_mid at this (timestamp, tte).
            idx = (tte_grp["strike"] - tte_grp["underlying_mid"]).abs().idxmin()
            atm_iv = float(tte_grp.loc[idx, "iv"])
            atm_rows.append({"timestamp": ts, "tte": float(tte), "atm_iv": atm_iv})

        if not atm_rows:
            continue

        atm_df = pd.DataFrame(atm_rows).sort_values("tte").reset_index(drop=True)
        n_tenors = len(atm_df)

        # Single expiry → no term structure to fit.
        if n_tenors < 2:
            continue

        # --- 2. Linear fit IV(tte) = a + b*tte ---------------------------
        ttes = atm_df["tte"].to_numpy(dtype=float)
        ivs = atm_df["atm_iv"].to_numpy(dtype=float)
        try:
            coeffs = np.polyfit(ttes, ivs, 1)
            slope = float(coeffs[0])
            intercept = float(coeffs[1])
            fitted = intercept + slope * ttes
        except (np.linalg.LinAlgError, ValueError):
            slope = np.nan
            fitted = np.full(n_tenors, np.nan)

        atm_df["fitted_iv"] = fitted
        atm_df["residual"] = atm_df["atm_iv"] - atm_df["fitted_iv"]
        atm_df["slope"] = slope

        # --- 3. Curvature (mean of second differences) ------------------
        if n_tenors >= 3:
            ivs = atm_df["atm_iv"].to_numpy(dtype=float)
            second_diffs = ivs[2:] - 2 * ivs[1:-1] + ivs[:-2]
            curvature = float(np.mean(second_diffs))
        else:
            curvature = np.nan

        atm_df["curvature"] = curvature

        rows.extend(atm_df.to_dict("records"))

    result = pd.DataFrame(rows)
    if result.empty:
        return pd.DataFrame(
            {col: pd.Series(dtype=dtype) for col, dtype in _TERM_STRUCTURE_SCHEMA.items()}
        )

    # Reorder / coerce to schema.
    result = result[list(_TERM_STRUCTURE_SCHEMA.keys())]
    for col, dtype in _TERM_STRUCTURE_SCHEMA.items():
        result[col] = result[col].astype(dtype)

    return result
