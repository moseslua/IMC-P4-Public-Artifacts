"""Smile monitor and residual heatmap — options-todolist.md item #6."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.analyzer.options_pricer import (
    bs_call,
    bs_put,
    fit_smile,
    smile_iv,
)

_FIT_QUALITY_SCHEMA = {
    "timestamp": "int64",
    "r2": "float64",
    "rmse": "float64",
    "max_residual": "float64",
    "n_points": "int64",
    "a": "float64",
    "b": "float64",
    "c": "float64",
}


def fit_smiles(chain_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit a parabolic smile per timestamp and compute residuals.

    For each timestamp the smile ``IV(m) = a·m² + b·m + c`` is fitted to all
    rows with a valid (non-NaN) ``iv``.  Timestamps with fewer than three valid
    points are skipped.

    Parameters
    ----------
    chain_df:
        Normalized option chain.  Must contain at minimum ``timestamp``,
        ``underlying_mid``, ``strike``, ``side``, ``tte``, ``mid``, ``iv`` and
        ``moneyness``.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(updated_chain_df, fit_quality_df)`` where *updated_chain_df* is
        *chain_df* with ``smile_residual`` and ``theo_residual`` populated,
        and *fit_quality_df* holds one row per fitted timestamp with columns
        ``timestamp``, ``r2``, ``rmse``, ``n_points``, ``a``, ``b``, ``c``.
    """
    if chain_df.empty:
        empty_chain = chain_df.copy()
        for col in ("smile_residual", "theo_residual"):
            if col not in empty_chain.columns:
                empty_chain[col] = pd.Series(dtype="float64")
        empty_fit = pd.DataFrame(
            {col: pd.Series(dtype=dtype) for col, dtype in _FIT_QUALITY_SCHEMA.items()}
        )
        return empty_chain, empty_fit

    df = chain_df.copy()
    for col in ("smile_residual", "theo_residual"):
        if col not in df.columns:
            df[col] = np.nan

    fit_rows: list[dict] = []

    group_cols = ["day", "timestamp"] if "day" in df.columns else ["timestamp"]
    for key, grp in df.groupby(group_cols, sort=False):
        ts = key[-1] if isinstance(key, tuple) else key
        valid_mask = grp["iv"].notna()
        valid = grp[valid_mask]
        n_valid = len(valid)

        if n_valid < 3:
            continue

        try:
            coeffs = fit_smile(valid["moneyness"].tolist(), valid["iv"].tolist())
        except (ValueError, np.linalg.LinAlgError):
            continue

        a, b, c = coeffs

        # Fitted IV evaluated at every row's moneyness in this timestamp.
        fitted_ivs = grp["moneyness"].apply(lambda m: smile_iv(m, coeffs))

        # smile_residual only where iv is valid.
        smile_res = grp.loc[valid_mask, "iv"] - fitted_ivs[valid_mask]
        df.loc[smile_res.index, "smile_residual"] = smile_res

        # theo_residual for every row in the timestamp (fitted smile is a
        # property of the timestamp, not the individual row).
        def _theo_residual(row: pd.Series) -> float:
            S = float(row["underlying_mid"])
            K = int(row["strike"])
            T = float(row["tte"])
            mid = float(row["mid"])
            fitted = smile_iv(float(row["moneyness"]), coeffs)
            if row["side"] == "C":
                theo, _ = bs_call(S, K, T, fitted)
            else:
                theo, _ = bs_put(S, K, T, fitted)
            return mid - theo

        theo_res = grp.apply(_theo_residual, axis=1)
        df.loc[theo_res.index, "theo_residual"] = theo_res

        # Fit quality from the valid points used for the fit.
        preds = valid["moneyness"].apply(lambda m: smile_iv(m, coeffs))
        residuals = valid["iv"] - preds
        rmse = math.sqrt((residuals ** 2).mean())
        ss_res = float(np.sum((valid["iv"] - preds) ** 2))
        ss_tot = float(np.sum((valid["iv"] - valid["iv"].mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0


        fit_rows.append(
            {
                "timestamp": ts,
                "r2": r2,
                "rmse": rmse,
                "max_residual": float(np.max(np.abs(residuals))),
                "n_points": n_valid,
                "a": a,
                "b": b,
                "c": c,
            }
        )

    fit_quality_df = pd.DataFrame(fit_rows)
    if not fit_quality_df.empty:
        fit_quality_df = fit_quality_df[list(_FIT_QUALITY_SCHEMA.keys())]
    else:
        fit_quality_df = pd.DataFrame(
            {col: pd.Series(dtype=dtype) for col, dtype in _FIT_QUALITY_SCHEMA.items()}
        )

    for col, dtype in _FIT_QUALITY_SCHEMA.items():
        if not fit_quality_df.empty:
            fit_quality_df[col] = fit_quality_df[col].astype(dtype)

    return df, fit_quality_df
