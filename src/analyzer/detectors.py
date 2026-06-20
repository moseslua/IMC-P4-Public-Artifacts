"""Pure-function pattern detectors for trade flow analysis.

All detectors accept DataFrames and return result dicts with scores/confidence.
No Dash or Plotly imports — safe to use from strategies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def detect_iso_size(
    trades_df: pd.DataFrame | None,
    product: str,
    min_count: int = 5,
    z_threshold: float = 2.0,
) -> dict:
    """Detect trade quantities that appear with unusual frequency.

    Returns:
        {
            'spikes': [{'qty': int, 'count': int, 'z_score': float}, ...],
            'total_trades': int,
            'size_distribution': dict[int, int],
        }
    """
    if trades_df is None or trades_df.empty:
        return {"spikes": [], "total_trades": 0, "size_distribution": {}}

    col = "symbol" if "symbol" in trades_df.columns else "product"
    tdf = trades_df[trades_df[col] == product]

    if tdf.empty:
        return {"spikes": [], "total_trades": 0, "size_distribution": {}}

    counts = tdf["quantity"].value_counts()
    dist = {int(k): int(v) for k, v in counts.items()}

    if len(counts) < 3:
        return {"spikes": [], "total_trades": len(tdf), "size_distribution": dist}

    mean = counts.mean()
    std = counts.std()
    if std == 0:
        return {"spikes": [], "total_trades": len(tdf), "size_distribution": dist}

    spikes = []
    for qty, count in counts.items():
        z = (count - mean) / std
        if z >= z_threshold and count >= min_count:
            spikes.append({"qty": int(qty), "count": int(count), "z_score": round(float(z), 2)})

    spikes.sort(key=lambda x: -x["z_score"])
    return {"spikes": spikes, "total_trades": len(tdf), "size_distribution": dist}


def detect_iso_interval(
    trades_df: pd.DataFrame | None,
    product: str,
    max_lag: int = 100,
) -> dict:
    """Detect regular trading intervals via autocorrelation of inter-arrival times.

    Returns:
        {
            'peaks': [{'lag': int, 'interval_ms': int, 'strength': float}, ...],
            'inter_arrival_times': list[int],
            'autocorrelation': list[float],
        }
    """
    if trades_df is None or trades_df.empty:
        return {"peaks": [], "inter_arrival_times": [], "autocorrelation": []}

    col = "symbol" if "symbol" in trades_df.columns else "product"
    tdf = trades_df[trades_df[col] == product].sort_values("timestamp")

    if len(tdf) < 10:
        return {"peaks": [], "inter_arrival_times": [], "autocorrelation": []}

    timestamps = tdf["timestamp"].values
    iat = np.diff(timestamps).astype(float)
    iat_centered = iat - iat.mean()

    if iat_centered.std() == 0:
        return {"peaks": [], "inter_arrival_times": iat.tolist(), "autocorrelation": []}

    # Compute autocorrelation
    n = len(iat_centered)
    max_lag = min(max_lag, n - 1)
    autocorr = np.correlate(iat_centered, iat_centered, mode="full")
    autocorr = autocorr[n - 1:]  # positive lags only
    autocorr = autocorr / autocorr[0] if autocorr[0] != 0 else autocorr
    autocorr = autocorr[:max_lag + 1].tolist()

    # Find significant peaks (above 2/sqrt(n) threshold)
    threshold = 2.0 / np.sqrt(n)
    peaks = []
    for lag in range(2, min(max_lag + 1, len(autocorr))):
        if autocorr[lag] > threshold:
            # Check it's a local max
            if (lag == 1 or autocorr[lag] > autocorr[lag - 1]) and \
               (lag == len(autocorr) - 1 or autocorr[lag] > autocorr[lag + 1]):
                mean_iat = float(iat.mean())
                peaks.append({
                    "lag": lag,
                    "interval_ms": int(mean_iat * lag),
                    "strength": round(float(autocorr[lag]), 3),
                })

    peaks.sort(key=lambda x: -x["strength"])
    return {
        "peaks": peaks[:10],
        "inter_arrival_times": iat.tolist(),
        "autocorrelation": autocorr,
    }


def detect_iso_time(
    trades_df: pd.DataFrame | None,
    product: str,
    period: int = 10000,
) -> dict:
    """Analyze trade timestamps modulo a period to find time patterns.

    Returns:
        {
            'period': int,
            'bins': dict[int, int],  # offset -> trade count
            'concentration_score': float,  # 0=uniform, 1=all in one bin
        }
    """
    if trades_df is None or trades_df.empty:
        return {"period": period, "bins": {}, "concentration_score": 0.0}

    col = "symbol" if "symbol" in trades_df.columns else "product"
    tdf = trades_df[trades_df[col] == product]

    if tdf.empty:
        return {"period": period, "bins": {}, "concentration_score": 0.0}

    offsets = tdf["timestamp"].values % period
    # Bin into 100ms buckets
    bucket_size = max(100, period // 100)
    binned = (offsets // bucket_size) * bucket_size
    counts = pd.Series(binned).value_counts().sort_index()
    bins = {int(k): int(v) for k, v in counts.items()}

    # Concentration: how non-uniform is the distribution?
    total = sum(bins.values())
    n_bins = period // bucket_size
    if total == 0 or n_bins <= 1:
        return {"period": period, "bins": bins, "concentration_score": 0.0}

    expected = total / n_bins
    chi2 = sum((v - expected) ** 2 / expected for v in bins.values())
    # Normalize to [0, 1]
    max_chi2 = total * (n_bins - 1)
    score = min(1.0, chi2 / max_chi2) if max_chi2 > 0 else 0.0

    return {"period": period, "bins": bins, "concentration_score": round(score, 3)}


def detect_extrema(
    trades_df: pd.DataFrame | None,
    prices_df: pd.DataFrame,
    product: str,
    window: int = 50,
) -> dict:
    """Correlate trades with local price min/max.

    Returns:
        {
            'near_min_count': int,
            'near_max_count': int,
            'total_trades': int,
            'min_ratio': float,  # fraction of trades near a local min
            'max_ratio': float,
            'extrema_points': list[dict],  # timestamp, type, price
        }
    """
    if trades_df is None or trades_df.empty:
        return {"near_min_count": 0, "near_max_count": 0, "total_trades": 0,
                "min_ratio": 0.0, "max_ratio": 0.0, "extrema_points": []}

    col = "symbol" if "symbol" in trades_df.columns else "product"
    tdf = trades_df[trades_df[col] == product]
    pdf = prices_df[prices_df["product"] == product].sort_values("timestamp")

    if tdf.empty or pdf.empty or "mid_price" not in pdf.columns:
        return {"near_min_count": 0, "near_max_count": 0, "total_trades": 0,
                "min_ratio": 0.0, "max_ratio": 0.0, "extrema_points": []}

    mid = pdf.set_index("timestamp")["mid_price"]
    rolling_min = mid.rolling(window, center=True, min_periods=1).min()
    rolling_max = mid.rolling(window, center=True, min_periods=1).max()

    # Find local extrema points
    is_min = (mid == rolling_min) & (mid.shift(1) != mid)
    is_max = (mid == rolling_max) & (mid.shift(1) != mid)

    extrema_points = []
    for ts in is_min[is_min].index:
        extrema_points.append({"timestamp": int(ts), "type": "min", "price": float(mid[ts])})
    for ts in is_max[is_max].index:
        extrema_points.append({"timestamp": int(ts), "type": "max", "price": float(mid[ts])})

    # Count trades near extrema (within window/2 timesteps)
    half = window * 100 // 2  # convert to ms
    near_min = 0
    near_max = 0
    min_timestamps = set(is_min[is_min].index)
    max_timestamps = set(is_max[is_max].index)

    for _, trade in tdf.iterrows():
        t = trade["timestamp"]
        for mt in min_timestamps:
            if abs(t - mt) <= half:
                near_min += 1
                break
        for mt in max_timestamps:
            if abs(t - mt) <= half:
                near_max += 1
                break

    total = len(tdf)
    return {
        "near_min_count": near_min,
        "near_max_count": near_max,
        "total_trades": total,
        "min_ratio": round(near_min / total, 3) if total else 0.0,
        "max_ratio": round(near_max / total, 3) if total else 0.0,
        "extrema_points": extrema_points[:200],
    }


def detect_twap(
    trades_df: pd.DataFrame | None,
    product: str,
    size_tolerance: float = 0.3,
    min_sequence: int = 5,
) -> dict:
    """Identify sequences of evenly-spaced, similar-sized trades.

    Returns:
        {
            'sequences': [{'start_ts': int, 'end_ts': int, 'count': int,
                          'avg_interval': float, 'avg_size': float,
                          'regularity_score': float}, ...],
        }
    """
    if trades_df is None or trades_df.empty:
        return {"sequences": []}

    col = "symbol" if "symbol" in trades_df.columns else "product"
    tdf = trades_df[trades_df[col] == product].sort_values("timestamp")

    if len(tdf) < min_sequence:
        return {"sequences": []}

    timestamps = tdf["timestamp"].values
    quantities = tdf["quantity"].values
    intervals = np.diff(timestamps).astype(float)

    sequences = []
    i = 0
    while i < len(intervals):
        # Try to extend a sequence starting at i
        seq_start = i
        ref_interval = intervals[i]
        ref_size = quantities[i]

        if ref_interval == 0 or ref_size == 0:
            i += 1
            continue

        j = i + 1
        while j < len(intervals):
            int_ok = abs(intervals[j] - ref_interval) / ref_interval < size_tolerance
            size_ok = abs(quantities[j] - ref_size) / ref_size < size_tolerance
            if int_ok and size_ok:
                j += 1
            else:
                break

        seq_len = j - seq_start + 1
        if seq_len >= min_sequence:
            seq_intervals = intervals[seq_start:j]
            seq_sizes = quantities[seq_start:j + 1]
            cv_interval = np.std(seq_intervals) / np.mean(seq_intervals) if np.mean(seq_intervals) > 0 else 1
            cv_size = np.std(seq_sizes) / np.mean(seq_sizes) if np.mean(seq_sizes) > 0 else 1
            regularity = max(0.0, 1.0 - (cv_interval + cv_size) / 2)

            sequences.append({
                "start_ts": int(timestamps[seq_start]),
                "end_ts": int(timestamps[j]),
                "count": seq_len,
                "avg_interval": round(float(np.mean(seq_intervals)), 1),
                "avg_size": round(float(np.mean(seq_sizes)), 1),
                "regularity_score": round(regularity, 3),
            })

        i = j if j > i + 1 else i + 1

    sequences.sort(key=lambda x: -x["regularity_score"])
    return {"sequences": sequences[:20]}


def detect_vwap(
    trades_df: pd.DataFrame | None,
    prices_df: pd.DataFrame,
    product: str,
) -> dict:
    """Test whether trade sizes correlate with depth at the trade price level.

    Returns:
        {
            'correlation': float,  # pearson correlation between trade size and depth
            'sample_size': int,
            'pairs': list[dict],  # trade_size, depth_at_price for each trade
        }
    """
    if trades_df is None or trades_df.empty:
        return {"correlation": 0.0, "sample_size": 0, "pairs": []}

    col = "symbol" if "symbol" in trades_df.columns else "product"
    tdf = trades_df[trades_df[col] == product]
    pdf = prices_df[prices_df["product"] == product]

    if tdf.empty or pdf.empty:
        return {"correlation": 0.0, "sample_size": 0, "pairs": []}

    pairs = []
    for _, trade in tdf.iterrows():
        ts = trade["timestamp"]
        price = trade["price"]
        qty = trade["quantity"]

        row = pdf[pdf["timestamp"] == ts]
        if row.empty:
            continue
        row = row.iloc[0]

        # Find depth at this price across all levels
        depth = 0
        for i in range(1, 4):
            for side in ["bid", "ask"]:
                pcol = f"{side}_price_{i}"
                vcol = f"{side}_volume_{i}"
                if pcol in row and pd.notna(row[pcol]) and float(row[pcol]) == price:
                    depth = abs(float(row[vcol]))

        if depth > 0:
            pairs.append({"trade_size": float(qty), "depth_at_price": depth})

    if len(pairs) < 5:
        return {"correlation": 0.0, "sample_size": len(pairs), "pairs": pairs}

    sizes = np.array([p["trade_size"] for p in pairs])
    depths = np.array([p["depth_at_price"] for p in pairs])

    if sizes.std() == 0 or depths.std() == 0:
        return {"correlation": 0.0, "sample_size": len(pairs), "pairs": pairs}

    corr = float(np.corrcoef(sizes, depths)[0, 1])
    return {"correlation": round(corr, 3), "sample_size": len(pairs), "pairs": pairs[:100]}


def detect_orderbook_spikes(
    prices_df: pd.DataFrame,
    product: str,
    spread_threshold: float | None = None,
) -> dict:
    """Detect timestamps where the spread narrows significantly below its median.

    Returns:
        {
            'spikes': [{'timestamp': int, 'day': int, 'spread': float,
                        'bid': float, 'ask': float, 'type': str}, ...],
            'total_timestamps': int,
            'typical_spread': float,
            'spike_types': dict[str, int],  # type -> count
        }
    """
    pdf = prices_df[prices_df["product"] == product].sort_values(["day", "timestamp"])

    if pdf.empty or "bid_price_1" not in pdf.columns or "ask_price_1" not in pdf.columns:
        return {"spikes": [], "total_timestamps": 0, "typical_spread": 0.0, "spike_types": {}}

    spread = pdf["ask_price_1"] - pdf["bid_price_1"]
    typical = float(spread.median())

    if spread_threshold is None:
        spread_threshold = typical

    narrow_mask = spread < spread_threshold
    narrow = pdf[narrow_mask]

    spikes = []
    type_counts: dict[str, int] = {}
    for _, row in narrow.iterrows():
        s = float(row["ask_price_1"] - row["bid_price_1"])
        bid = float(row["bid_price_1"])
        ask = float(row["ask_price_1"])

        # Classify: did bid move up or ask move down relative to typical levels?
        # Use the median bid/ask as reference
        if bid > pdf["bid_price_1"].median():
            spike_type = "bid_up"
        elif ask < pdf["ask_price_1"].median():
            spike_type = "ask_down"
        else:
            spike_type = "both"

        type_counts[spike_type] = type_counts.get(spike_type, 0) + 1
        spikes.append({
            "timestamp": int(row["timestamp"]),
            "day": int(row["day"]) if "day" in row else 0,
            "spread": s,
            "bid": bid,
            "ask": ask,
            "type": spike_type,
        })

    return {
        "spikes": spikes,
        "total_timestamps": len(pdf),
        "typical_spread": typical,
        "spike_types": type_counts,
    }


def classify_aggressive_trades(
    trades_df: pd.DataFrame | None,
    prices_df: pd.DataFrame,
    product: str,
) -> dict:
    """Classify each trade as aggressive buy, aggressive sell, or passive.

    A trade is an aggressive buy if price >= best ask, aggressive sell if price <= best bid,
    passive otherwise (inside spread).

    Returns:
        {
            'trades': [{'timestamp': int, 'price': float, 'quantity': int,
                        'side': str, 'mid': float}, ...],
            'summary': {'AGG_BUY': {'count': int, 'volume': int},
                        'AGG_SELL': {'count': int, 'volume': int},
                        'PASSIVE': {'count': int, 'volume': int}},
        }
    """
    if trades_df is None or trades_df.empty:
        return {"trades": [], "summary": {}}

    col = "symbol" if "symbol" in trades_df.columns else "product"
    tdf = trades_df[trades_df[col] == product].sort_values("timestamp")
    pdf = prices_df[prices_df["product"] == product].sort_values("timestamp")

    if tdf.empty or pdf.empty:
        return {"trades": [], "summary": {}}

    classified = []
    summary: dict[str, dict[str, int]] = {
        "AGG_BUY": {"count": 0, "volume": 0},
        "AGG_SELL": {"count": 0, "volume": 0},
        "PASSIVE": {"count": 0, "volume": 0},
    }

    for _, trade in tdf.iterrows():
        ts = trade["timestamp"]
        ob = pdf[pdf["timestamp"] == ts]
        if ob.empty:
            continue
        ob = ob.iloc[0]
        bid1 = float(ob["bid_price_1"])
        ask1 = float(ob["ask_price_1"])
        mid = float(ob["mid_price"]) if "mid_price" in ob else (bid1 + ask1) / 2
        price = float(trade["price"])
        qty = int(trade["quantity"])

        if price >= ask1:
            side = "AGG_BUY"
        elif price <= bid1:
            side = "AGG_SELL"
        else:
            side = "PASSIVE"

        summary[side]["count"] += 1
        summary[side]["volume"] += qty
        classified.append({
            "timestamp": int(ts),
            "price": price,
            "quantity": qty,
            "side": side,
            "mid": mid,
        })

    return {"trades": classified, "summary": summary}
