"""Synthetic forward and cost-of-carry extraction from put-call parity."""

from __future__ import annotations

import numpy as np
import pandas as pd


def extract_forward(
    chain_df: pd.DataFrame,
    underlying_mid: pd.Series | None = None,
) -> pd.DataFrame:
    """Infer implied forward price and carry rate via put-call parity.

    For each timestamp, paired strikes (call + put at same strike) yield
    ``F_i = strike + call_mid - put_mid``.  The median ``F_i`` is taken as the
    synthetic forward.  When the spot ``S`` is known the cost-of-carry rate is
    backed out as ``r = ln(F/S) / T``.

    Parameters
    ----------
    chain_df:
        Normalized option chain.  Must contain columns ``timestamp``,
        ``strike``, ``side`` ("C" / "P"), ``mid``, ``tte``,
        ``underlying_mid``.
    underlying_mid:
        Optional ``pd.Series`` indexed by ``timestamp`` supplying an external
        spot price.  If omitted, the first ``underlying_mid`` observed in
        ``chain_df`` for that timestamp is used.

    Returns
    -------
    pd.DataFrame
        Columns: ``timestamp``, ``forward_price``, ``carry_rate``,
        ``n_strikes_used``.
    """
    if chain_df.empty:
        return pd.DataFrame(
            columns=["timestamp", "forward_price", "carry_rate", "n_strikes_used"]
        )

    # Spot per timestamp – prefer external series, else fall back to chain.
    if underlying_mid is not None:
        spot_by_ts = underlying_mid
    else:
        spot_by_ts = chain_df.groupby("timestamp")["underlying_mid"].first()

    rows = []
    for ts, grp in chain_df.groupby("timestamp"):
        calls = grp[grp["side"] == "C"][["strike", "mid", "tte"]].copy()
        puts = grp[grp["side"] == "P"][["strike", "mid", "tte"]].copy()

        paired = calls.merge(
            puts, on="strike", suffixes=("_call", "_put"), how="inner"
        )

        if paired.empty:
            rows.append(
                {
                    "timestamp": ts,
                    "forward_price": np.nan,
                    "carry_rate": np.nan,
                    "n_strikes_used": 0,
                }
            )
            continue

        # Put-call parity with r = 0  →  F = K + C - P
        paired["forward"] = paired["strike"] + paired["mid_call"] - paired["mid_put"]
        forward_price = paired["forward"].median()
        n_strikes = len(paired)
        tte = paired["tte_call"].iloc[0]

        if tte <= 0:
            spot = spot_by_ts.get(ts, np.nan)
            forward_price = spot if pd.notna(spot) else np.nan
            carry_rate = np.nan
        else:
            spot = spot_by_ts.get(ts, np.nan)
            if pd.notna(spot) and spot > 0 and pd.notna(forward_price) and forward_price > 0:
                carry_rate = np.log(forward_price / spot) / tte
            else:
                carry_rate = np.nan

        rows.append(
            {
                "timestamp": ts,
                "forward_price": forward_price,
                "carry_rate": carry_rate,
                "n_strikes_used": n_strikes,
            }
        )

    return pd.DataFrame(rows)
