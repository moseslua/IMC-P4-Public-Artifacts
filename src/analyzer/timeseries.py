"""Pure-function timeseries statistical analyzers for market data exploration.

All functions accept numpy arrays or DataFrames and return result dicts.
No Plotly or Dash imports — safe to use from strategies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_acf(series: np.ndarray, max_lag: int = 20) -> dict:
    """Compute autocorrelation function of a 1-D array.

    Returns:
        {
            'lags': list[int],
            'acf': list[float],
            'significance': float,  # 95% threshold (±1.96/sqrt(N))
            'significant_lags': list[int],  # lags where |ACF| > threshold
        }
    """
    series = np.asarray(series, dtype=float)
    series = series[~np.isnan(series)]
    n = len(series)

    if n < 10:
        return {"lags": [], "acf": [], "significance": 0.0, "significant_lags": []}

    mean = np.mean(series)
    var = np.var(series)
    if var == 0:
        return {"lags": [], "acf": [], "significance": 0.0, "significant_lags": []}

    sig = 1.96 / np.sqrt(n)
    lags = list(range(1, min(max_lag + 1, n)))
    acf_vals = []
    significant = []

    for lag in lags:
        c = np.sum((series[lag:] - mean) * (series[:n - lag] - mean)) / (n * var)
        acf_vals.append(float(c))
        if abs(c) > sig:
            significant.append(lag)

    return {
        "lags": lags,
        "acf": acf_vals,
        "significance": float(sig),
        "significant_lags": significant,
    }


def variance_ratio_test(
    series: np.ndarray,
    periods: list[int] | None = None,
) -> dict:
    """Compute variance ratio VR(k) = Var(k-returns) / (k * Var(1-returns)).

    VR < 1 → mean-reverting, VR = 1 → random walk, VR > 1 → trending.

    Returns:
        {'periods': list[int], 'vr': list[float]}
    """
    series = np.asarray(series, dtype=float)
    series = series[~np.isnan(series)]

    if len(series) < 20:
        return {"periods": [], "vr": []}

    if periods is None:
        periods = [2, 5, 10, 20, 50]

    returns_1 = np.diff(series)
    var_1 = np.var(returns_1)
    if var_1 == 0:
        return {"periods": periods, "vr": [0.0] * len(periods)}

    vr_vals = []
    for k in periods:
        if k >= len(series):
            vr_vals.append(float("nan"))
            continue
        returns_k = series[k:] - series[:-k]
        vr_vals.append(float(np.var(returns_k) / (k * var_1)))

    return {"periods": periods, "vr": vr_vals}


def hurst_exponent(
    series: np.ndarray,
    min_block: int = 16,
    max_block: int = 512,
) -> dict:
    """Estimate Hurst exponent via rescaled range (R/S) method.

    H < 0.5 → mean-reverting, H = 0.5 → random walk, H > 0.5 → trending.

    Returns:
        {'H': float, 'block_sizes': list[int], 'rs_values': list[float]}
    """
    series = np.asarray(series, dtype=float)
    series = series[~np.isnan(series)]

    if len(series) < min_block * 2:
        return {"H": float("nan"), "block_sizes": [], "rs_values": []}

    block_sizes = []
    rs_values = []
    n_sub = min_block

    while n_sub <= min(max_block, len(series) // 2):
        num_blocks = len(series) // n_sub
        rs_list = []
        for i in range(num_blocks):
            block = series[i * n_sub : (i + 1) * n_sub]
            mean_b = np.mean(block)
            cumdev = np.cumsum(block - mean_b)
            R = np.max(cumdev) - np.min(cumdev)
            S = np.std(block, ddof=1)
            if S > 0:
                rs_list.append(R / S)
        if rs_list:
            block_sizes.append(n_sub)
            rs_values.append(float(np.mean(rs_list)))
        n_sub *= 2

    if len(block_sizes) < 2:
        return {"H": float("nan"), "block_sizes": block_sizes, "rs_values": rs_values}

    log_n = np.log(block_sizes)
    log_rs = np.log(rs_values)
    H = float(np.polyfit(log_n, log_rs, 1)[0])

    return {"H": H, "block_sizes": block_sizes, "rs_values": rs_values}


def mean_reversion_sweep(
    mid_prices: np.ndarray,
    windows: range | None = None,
    thresholds: list[float] | None = None,
    max_position: int = 50,
) -> dict:
    """Simulate a simple mean-reversion strategy across a parameter grid.

    Strategy: buy when mid < rolling_mean - threshold, sell when mid > rolling_mean + threshold.

    Returns:
        {
            'results': [{'window': int, 'threshold': float, 'pnl': float,
                          'trades': int, 'final_pos': int, 'pnl_per_trade': float}, ...],
            'best': dict,  # the result with highest pnl
        }
    """
    mid = np.asarray(mid_prices, dtype=float)

    if windows is None:
        windows = range(10, 201, 10)
    if thresholds is None:
        thresholds = [1.0, 2.0, 3.0, 4.0, 5.0]

    results = []
    for window in windows:
        rolling_mean = pd.Series(mid).rolling(window).mean().values
        for threshold in thresholds:
            position = 0
            pnl = 0.0
            trades = 0
            for i in range(window, len(mid)):
                dev = mid[i] - rolling_mean[i]
                if dev < -threshold and position < max_position:
                    position += 1
                    pnl -= mid[i]
                    trades += 1
                elif dev > threshold and position > -max_position:
                    position -= 1
                    pnl += mid[i]
                    trades += 1
            # Mark to market
            pnl += position * mid[-1]
            ppt = pnl / trades if trades > 0 else 0.0
            results.append({
                "window": int(window),
                "threshold": float(threshold),
                "pnl": float(pnl),
                "trades": trades,
                "final_pos": position,
                "pnl_per_trade": float(ppt),
            })

    best = max(results, key=lambda r: r["pnl"]) if results else {}
    return {"results": results, "best": best}
