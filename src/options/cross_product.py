"""Cross-product correlation monitor for multi-product options analytics.

Tracks realized correlation, implied correlation proxies, and dispersion
signals across products that trade together.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd


def _derive_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Derive percentage returns from underlying_mid if returns column is absent."""
    # Guard against zero underlying prices to avoid inf in pct_change
    df = df[df["underlying_mid"] > 0].copy()
    if df.empty:
        return df
    df = df.sort_values(["product", "timestamp"]).reset_index(drop=True)
    df["returns"] = df.groupby("product")["underlying_mid"].pct_change()
    return df


def _classify_regime(corr: float) -> str:
    """Classify a correlation value into a regime bucket."""
    abs_corr = abs(corr)
    if abs_corr >= 0.7:
        return "high"
    if abs_corr >= 0.3:
        return "medium"
    return "low"


def monitor_cross_product(
    products_df: pd.DataFrame,
    window: int = 20,
) -> pd.DataFrame:
    """Compute rolling cross-product correlation and dispersion signals.

    Parameters
    ----------
    products_df:
        DataFrame with columns ``timestamp``, ``product``, ``underlying_mid``,
        and optionally ``returns``.
    window:
        Rolling window size in ticks for realized correlation.

    Returns
    -------
    pd.DataFrame
        Per-timestamp rows with columns:
        ``timestamp``, ``product_pair``, ``realized_corr``,
        ``implied_corr_proxy``, ``dispersion_signal``.
    """
    cols = ["timestamp", "product_pair", "realized_corr", "implied_corr_proxy", "dispersion_signal"]

    if products_df.empty:
        return pd.DataFrame(columns=cols)

    df = products_df.copy()

    if "returns" not in df.columns:
        df = _derive_returns(df)

    products = df["product"].dropna().unique()
    if len(products) < 2:
        return pd.DataFrame(columns=cols)

    # Wide format: timestamps as rows, products as columns, values are returns
    wide = df.pivot(index="timestamp", columns="product", values="returns").sort_index()

    pairs = list(itertools.combinations(sorted(products), 2))
    rows: list[dict] = []

    for p1, p2 in pairs:
        if p1 not in wide.columns or p2 not in wide.columns:
            continue
        corr_series = (
            wide[p1]
            .rolling(window=window, min_periods=window)
            .corr(wide[p2])
        )
        for ts, corr in corr_series.items():
            if pd.isna(corr):
                continue
            rows.append(
                {
                    "timestamp": ts,
                    "product_pair": f"{p1}/{p2}",
                    "realized_corr": float(corr),
                    "implied_corr_proxy": np.nan,
                    "dispersion_signal": _classify_regime(float(corr)),
                }
            )

    return pd.DataFrame(rows, columns=cols)
