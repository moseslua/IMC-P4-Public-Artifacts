"""Residual mean-reversion lab — options-todolist.md item #10."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_residual_stats(
    chain_df: pd.DataFrame,
    residual_col: str = "smile_residual",
) -> pd.DataFrame:
    """Per-strike stats: strike, side, autocorr_lag1, half_life, mean_residual, std_residual."""
    out_cols = ["strike", "side", "autocorr_lag1", "half_life", "mean_residual", "std_residual"]

    if chain_df.empty:
        return pd.DataFrame({c: pd.Series(dtype="float64" if c != "strike" and c != "side" else "object") for c in out_cols})

    needed = [residual_col, "strike", "side", "timestamp"]
    missing = [c for c in needed if c not in chain_df.columns]
    if missing:
        return pd.DataFrame({c: pd.Series(dtype="float64" if c != "strike" and c != "side" else "object") for c in out_cols})

    df = chain_df[needed].copy()
    df = df.dropna(subset=[residual_col])
    if df.empty:
        return pd.DataFrame({c: pd.Series(dtype="float64" if c != "strike" and c != "side" else "object") for c in out_cols})

    df = df.sort_values("timestamp")

    rows: list[dict] = []
    for (strike, side), grp in df.groupby(["strike", "side"]):
        x = grp[residual_col].to_numpy(dtype=float)
        n = len(x)

        mean_residual = float(np.mean(x))
        std_residual = float(np.std(x, ddof=1)) if n > 1 else 0.0

        if n < 2:
            autocorr = np.nan
            hl = np.inf
        else:
            # Lag-1 autocorrelation via Pearson correlation.
            if np.std(x[:-1]) == 0 or np.std(x[1:]) == 0:
                autocorr = np.nan
            else:
                autocorr = float(np.corrcoef(x[:-1], x[1:])[0, 1])

            # OU half-life: regress dx on x[t-1].
            dx = x[1:] - x[:-1]
            x_lag = x[:-1]
            if len(dx) >= 2 and np.var(x_lag) > 0:
                beta = np.cov(dx, x_lag)[0, 1] / np.var(x_lag)
                theta = -beta
                if theta > 1e-12:
                    hl = float(np.log(2) / theta)
                else:
                    hl = np.inf
            else:
                hl = np.inf

        rows.append(
            {
                "strike": strike,
                "side": side,
                "autocorr_lag1": autocorr,
                "half_life": hl,
                "mean_residual": mean_residual,
                "std_residual": std_residual,
            }
        )

    result = pd.DataFrame(rows)
    if result.empty:
        return pd.DataFrame({c: pd.Series(dtype="float64" if c != "strike" and c != "side" else "object") for c in out_cols})

    # Preserve strike/side types where possible.
    if not result.empty and result["strike"].notna().all():
        result["strike"] = result["strike"].astype(int)
    return result[out_cols]


def sweep_thresholds(
    chain_df: pd.DataFrame,
    residual_col: str = "smile_residual",
    open_thresholds: np.ndarray | None = None,
    close_thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Grid sweep. Columns: open_thresh, close_thresh, n_trades, sharpe, total_pnl, win_rate."""
    out_cols = ["open_thresh", "close_thresh", "n_trades", "sharpe", "total_pnl", "win_rate"]

    if open_thresholds is None:
        open_thresholds = np.linspace(0.001, 0.05, 10)
    if close_thresholds is None:
        close_thresholds = np.linspace(0.0, 0.03, 10)

    if chain_df.empty:
        return pd.DataFrame({c: pd.Series(dtype="float64" if c != "n_trades" else "int64") for c in out_cols})

    needed = [residual_col, "strike", "side", "timestamp"]
    missing = [c for c in needed if c not in chain_df.columns]
    if missing:
        return pd.DataFrame({c: pd.Series(dtype="float64" if c != "n_trades" else "int64") for c in out_cols})

    df = chain_df[needed].copy()
    df = df.dropna(subset=[residual_col])
    if df.empty:
        return pd.DataFrame({c: pd.Series(dtype="float64" if c != "n_trades" else "int64") for c in out_cols})

    df = df.sort_values("timestamp")

    rows: list[dict] = []
    for open_t in open_thresholds:
        for close_t in close_thresholds:
            all_returns: list[float] = []
            all_trades_pnl: list[float] = []

            for (_strike, _side), grp in df.groupby(["strike", "side"]):
                x = grp[residual_col].to_numpy(dtype=float)
                if len(x) < 2:
                    continue

                position = 0
                trade_pnl = 0.0

                for i in range(len(x) - 1):
                    # Open if flat and residual exceeds threshold.
                    if position == 0 and abs(x[i]) > open_t:
                        position = 1 if x[i] < 0 else -1

                    # Realise return for bar i -> i+1 if holding a position.
                    if position != 0:
                        ret = position * (x[i + 1] - x[i])
                        all_returns.append(ret)
                        trade_pnl += ret

                    # Close logic evaluated at the *next* residual.
                    if position != 0:
                        should_close = abs(x[i + 1]) < close_t
                        sign_flipped = (position > 0 and x[i + 1] > 0) or (position < 0 and x[i + 1] < 0)
                        if should_close or sign_flipped:
                            position = 0
                            all_trades_pnl.append(trade_pnl)
                            trade_pnl = 0.0

            n_trades = len(all_trades_pnl)
            total_pnl = float(np.sum(all_trades_pnl)) if all_trades_pnl else 0.0
            win_rate = (
                sum(1 for p in all_trades_pnl if p > 0) / n_trades if n_trades > 0 else 0.0
            )

            if len(all_returns) > 1 and np.std(all_returns, ddof=1) > 0:
                sharpe = float(np.mean(all_returns) / np.std(all_returns, ddof=1))
            else:
                sharpe = 0.0

            rows.append(
                {
                    "open_thresh": float(open_t),
                    "close_thresh": float(close_t),
                    "n_trades": n_trades,
                    "sharpe": sharpe,
                    "total_pnl": total_pnl,
                    "win_rate": win_rate,
                }
            )

    result = pd.DataFrame(rows)
    if result.empty:
        return pd.DataFrame({c: pd.Series(dtype="float64" if c != "n_trades" else "int64") for c in out_cols})
    return result[out_cols]
