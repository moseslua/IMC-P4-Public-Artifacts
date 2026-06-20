"""Options fill-model probe.

Analyzes a normalized option chain to determine whether the authoritative
:py:class:`src.backtester.fill_models.InterceptFill` assumptions hold for
options microstructure.
"""

from __future__ import annotations

import pandas as pd


BUCKETS = {
    "deep_otm": (-float("inf"), -0.3),
    "otm": (-0.3, -0.1),
    "atm": (-0.1, 0.1),
    "itm": (0.1, 0.3),
    "deep_itm": (0.3, float("inf")),
}


def _bucket_moneyness(m: float) -> str:
    """Return the moneyness bucket label for a single value."""
    for label, (low, high) in BUCKETS.items():
        if low <= m < high:
            return label
    # Edge case: exactly -0.3 falls in otm, exactly 0.1 falls in atm
    # by the <= logic above. Exactly 0.3 falls in deep_itm because
    # 0.1 < m <= 0.3 for itm, so m == 0.3 misses itm and hits deep_itm.
    # Fix deep_itm boundary: deep_itm is m > 0.3, so m == 0.3 should be itm.
    if m == 0.3:
        return "itm"
    return "deep_itm"


def _compute_mean_spread_by_moneyness(df: pd.DataFrame) -> dict[str, float]:
    """Mean spread per moneyness bucket."""
    if df.empty:
        return {}
    df = df.copy()
    df["bucket"] = df["moneyness"].apply(_bucket_moneyness)
    grouped = df.groupby("bucket")["spread"].mean()
    return grouped.to_dict()


def _compute_mean_depth_by_moneyness(df: pd.DataFrame) -> dict[str, float]:
    """Mean total depth (bid + ask) per moneyness bucket."""
    if df.empty:
        return {}
    df = df.copy()
    df["bucket"] = df["moneyness"].apply(_bucket_moneyness)
    df["total_depth"] = df["depth_bid"] + df["depth_ask"]
    grouped = df.groupby("bucket")["total_depth"].mean()
    return grouped.to_dict()


def _compute_cross_strike_flow_correlation(df: pd.DataFrame) -> float | None:
    """Cross-strike flow correlation proxy.

    Requires multiple timestamps. If unavailable, returns ``None``.
    """
    if df.empty or "last_trade_qty" not in df.columns:
        return None
    # Filter rows with trades
    traded = df[df["last_trade_qty"].notna()].copy()
    if traded.empty or traded["timestamp"].nunique() < 2:
        return None

    # Pivot: timestamp × strike, values = trade quantity (signed by side)
    side_sign = traded["last_trade_side"].map({"BUY": 1, "SELL": -1, "buy": 1, "sell": -1})
    side_sign = side_sign.fillna(0)
    traded["signed_qty"] = traded["last_trade_qty"] * side_sign

    pivot = traded.pivot_table(
        index="timestamp",
        columns="strike",
        values="signed_qty",
        aggfunc="sum",
    ).fillna(0)

    if pivot.shape[1] < 2:
        return None

    # Mean pairwise correlation across strikes
    corr_matrix = pivot.corr()
    # Extract upper triangle without diagonal
    vals = corr_matrix.where(~corr_matrix.isna() & (corr_matrix != 1.0))
    vals = vals.values
    upper = vals[~pd.isna(vals)]
    if len(upper) == 0:
        return None
    return float(upper.mean())


def probe_fill_model(
    chain_df: pd.DataFrame,
    underlying_spread: float = 2.0,
    min_depth_threshold: int = 5,
    max_spread_multiple: float = 5.0,
) -> dict:
    """Probe whether InterceptFill is adequate for options microstructure.

    Parameters
    ----------
    chain_df:
        Normalized option chain. Must contain ``moneyness``, ``spread``,
        ``depth_bid``, ``depth_ask`` columns.
    underlying_spread:
        Typical spread of the underlying asset (in same units as option
        spread, e.g. ticks).
    min_depth_threshold:
        Depth below which queue-position dominates fill probability.
    max_spread_multiple:
        If option spread exceeds ``max_spread_multiple * underlying_spread``,
        interception is considered less effective.

    Returns
    -------
    dict
        ``{"recommendation": str, "mean_spread_by_moneyness": dict,
        "mean_depth_by_moneyness": dict,
        "intercept_effectiveness_score": float, "notes": str}``
    """
    if chain_df.empty:
        return {
            "recommendation": "intercept_adequate",
            "mean_spread_by_moneyness": {},
            "mean_depth_by_moneyness": {},
            "intercept_effectiveness_score": 1.0,
            "notes": "Empty input — no data to probe.",
        }

    required = {"moneyness", "spread", "depth_bid", "depth_ask"}
    missing = required - set(chain_df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if underlying_spread <= 0:
        raise ValueError("underlying_spread must be positive")
    if min_depth_threshold <= 0:
        raise ValueError("min_depth_threshold must be positive")

    mean_spread = _compute_mean_spread_by_moneyness(chain_df)
    mean_depth = _compute_mean_depth_by_moneyness(chain_df)

    # Determine recommendation
    spread_threshold = max_spread_multiple * underlying_spread

    wide_spread_buckets = [
        b for b, s in mean_spread.items() if s > spread_threshold
    ]
    low_depth_buckets = [
        b for b, d in mean_depth.items() if d < min_depth_threshold
    ]

    if wide_spread_buckets:
        recommendation = "widen_threshold"
        notes = (
            f"Wide spreads detected in {', '.join(wide_spread_buckets)} "
            f"(>{max_spread_multiple}x underlying={spread_threshold}). "
            f"Passive orders inside the spread may not effectively intercept "
            f"late-taker flow."
        )
    elif low_depth_buckets and len(low_depth_buckets) == len(mean_depth):
        # Low depth everywhere (all buckets that have data)
        recommendation = "add_queue_penalty"
        notes = (
            f"Depth below {min_depth_threshold} in all moneyness buckets. "
            f"Queue position matters more than interception."
        )
    else:
        recommendation = "intercept_adequate"
        notes = "Spread and depth profiles suggest standard InterceptFill is adequate."

    # Compute intercept effectiveness score (0–1)
    if not mean_spread:
        score = 1.0
    else:
        penalties = []
        for bucket in mean_spread:
            spread = mean_spread[bucket]
            depth = mean_depth.get(bucket, float("inf"))

            # Spread penalty: linear from 0 at threshold to 1 at 2x threshold
            spread_penalty = max(0.0, min(1.0, (spread - spread_threshold) / spread_threshold))

            # Depth penalty: linear from 0 at threshold to 1 at 0 depth
            depth_penalty = max(0.0, min(1.0, (min_depth_threshold - depth) / min_depth_threshold))

            penalties.append(max(spread_penalty, depth_penalty))
        score = max(0.0, 1.0 - sum(penalties) / len(penalties))

    return {
        "recommendation": recommendation,
        "mean_spread_by_moneyness": mean_spread,
        "mean_depth_by_moneyness": mean_depth,
        "intercept_effectiveness_score": round(score, 4),
        "notes": notes,
    }
