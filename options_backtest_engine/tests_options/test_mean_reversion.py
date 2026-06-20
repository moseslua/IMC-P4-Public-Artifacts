"""Tests for src/options/mean_reversion.py."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.options.mean_reversion import compute_residual_stats, sweep_thresholds
from src.options.schema import OPTION_CHAIN_SCHEMA


def _make_chain(rows: list[dict]) -> pd.DataFrame:
    """Build a chain DataFrame with all OPTION_CHAIN_SCHEMA columns."""
    df = pd.DataFrame(rows)
    defaults = {
        "bid": 0,
        "ask": 1,
        "spread": 1,
        "depth_bid": 10,
        "depth_ask": 10,
        "underlying_mid": 100.0,
        "tte": 0.25,
        "mid": 1.0,
        "iv": 0.2,
        "moneyness": 0.0,
    }
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val

    for col in ("smile_residual", "theo_residual"):
        if col not in df.columns:
            df[col] = np.nan

    for col in ("last_trade_price", "last_trade_qty"):
        if col not in df.columns:
            df[col] = pd.NA

    if "last_trade_side" not in df.columns:
        df["last_trade_side"] = pd.NA

    df = df[list(OPTION_CHAIN_SCHEMA.keys())]
    for col, dtype in OPTION_CHAIN_SCHEMA.items():
        if dtype == "Int64":
            df[col] = df[col].astype("Int64")
        elif dtype == "str":
            df[col] = df[col].astype("object")
        else:
            df[col] = df[col].astype(dtype)
    return df


class TestComputeResidualStatsEmpty:
    def test_empty_input(self):
        empty = pd.DataFrame(columns=list(OPTION_CHAIN_SCHEMA.keys()))
        out = compute_residual_stats(empty)
        assert out.empty
        assert list(out.columns) == [
            "strike", "side", "autocorr_lag1", "half_life",
            "mean_residual", "std_residual",
        ]

    def test_empty_no_columns(self):
        out = compute_residual_stats(pd.DataFrame())
        assert out.empty

    def test_all_na_residuals(self):
        rows = [
            {"timestamp": 1, "strike": 100, "side": "C", "smile_residual": np.nan},
            {"timestamp": 2, "strike": 100, "side": "C", "smile_residual": np.nan},
        ]
        chain = _make_chain(rows)
        out = compute_residual_stats(chain)
        assert out.empty


class TestComputeResidualStatsEdgeCases:
    def test_single_timestamp(self):
        rows = [
            {"timestamp": 1, "strike": 100, "side": "C", "smile_residual": 0.02},
        ]
        chain = _make_chain(rows)
        out = compute_residual_stats(chain)
        assert len(out) == 1
        assert pd.isna(out.iloc[0]["autocorr_lag1"])
        assert out.iloc[0]["half_life"] == np.inf
        assert out.iloc[0]["mean_residual"] == pytest.approx(0.02)
        assert out.iloc[0]["std_residual"] == 0.0

    def test_all_identical_residuals(self):
        rows = [
            {"timestamp": t, "strike": 100, "side": "C", "smile_residual": 0.05}
            for t in range(1, 6)
        ]
        chain = _make_chain(rows)
        out = compute_residual_stats(chain)
        assert len(out) == 1
        assert pd.isna(out.iloc[0]["autocorr_lag1"])
        assert out.iloc[0]["half_life"] == np.inf
        assert out.iloc[0]["std_residual"] == 0.0

    def test_perfect_mean_reversion(self):
        # Strong negative autocorrelation: oscillating series.
        residuals = [0.1, -0.1, 0.1, -0.1, 0.1, -0.1]
        rows = [
            {"timestamp": t + 1, "strike": 100, "side": "C", "smile_residual": r}
            for t, r in enumerate(residuals)
        ]
        chain = _make_chain(rows)
        out = compute_residual_stats(chain)
        assert len(out) == 1
        assert out.iloc[0]["autocorr_lag1"] < -0.95
        assert out.iloc[0]["mean_residual"] == pytest.approx(0.0, abs=1e-9)
        assert out.iloc[0]["std_residual"] > 0

    def test_momentum_positive_autocorr(self):
        # Positive autocorrelation: trending series.
        residuals = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
        rows = [
            {"timestamp": t + 1, "strike": 100, "side": "C", "smile_residual": r}
            for t, r in enumerate(residuals)
        ]
        chain = _make_chain(rows)
        out = compute_residual_stats(chain)
        assert len(out) == 1
        assert out.iloc[0]["autocorr_lag1"] > 0.9

    def test_ou_synthetic_half_life(self):
        np.random.seed(42)
        theta = 0.1  # OU speed
        true_hl = math.log(2) / theta
        n = 5000
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = (1 - theta) * x[t - 1] + np.random.normal(0, 0.01)

        rows = [
            {"timestamp": t + 1, "strike": 100, "side": "C", "smile_residual": float(v)}
            for t, v in enumerate(x)
        ]
        chain = _make_chain(rows)
        out = compute_residual_stats(chain)
        assert len(out) == 1
        # Half-life estimate should be within ~20% of true value for long series.
        assert out.iloc[0]["half_life"] == pytest.approx(true_hl, rel=0.2)
        # Autocorrelation should be positive (mean-reverting but not oscillating).
        assert out.iloc[0]["autocorr_lag1"] > 0.0
        assert out.iloc[0]["autocorr_lag1"] < 1.0

    def test_multiple_strikes_sides(self):
        rows = []
        for strike in [100, 105]:
            for side in ["C", "P"]:
                for t in range(1, 6):
                    rows.append({
                        "timestamp": t,
                        "strike": strike,
                        "side": side,
                        "smile_residual": 0.01 * t + 0.001 * strike,
                    })
        chain = _make_chain(rows)
        out = compute_residual_stats(chain)
        assert len(out) == 4
        assert set(out["strike"].tolist()) == {100, 105}
        assert set(out["side"].tolist()) == {"C", "P"}


class TestSweepThresholdsEmpty:
    def test_empty_input(self):
        empty = pd.DataFrame(columns=list(OPTION_CHAIN_SCHEMA.keys()))
        out = sweep_thresholds(empty)
        assert out.empty
        assert list(out.columns) == [
            "open_thresh", "close_thresh", "n_trades", "sharpe",
            "total_pnl", "win_rate",
        ]

    def test_all_na_residuals(self):
        rows = [
            {"timestamp": 1, "strike": 100, "side": "C", "smile_residual": np.nan},
        ]
        chain = _make_chain(rows)
        out = sweep_thresholds(chain)
        assert out.empty


class TestSweepThresholdsBasic:
    def test_perfect_mean_reversion_strategy(self):
        # Residuals oscillate: strategy should capture profit by fading extremes.
        residuals = [0.06, -0.06, 0.06, -0.06, 0.06, -0.06]
        rows = [
            {"timestamp": t + 1, "strike": 100, "side": "C", "smile_residual": r}
            for t, r in enumerate(residuals)
        ]
        chain = _make_chain(rows)
        open_thresh = np.array([0.05])
        close_thresh = np.array([0.01])
        out = sweep_thresholds(chain, open_thresholds=open_thresh, close_thresholds=close_thresh)
        assert len(out) == 1
        assert out.iloc[0]["n_trades"] > 0
        assert out.iloc[0]["total_pnl"] != 0.0

    def test_no_trades_when_threshold_too_high(self):
        residuals = [0.01, -0.01, 0.01, -0.01]
        rows = [
            {"timestamp": t + 1, "strike": 100, "side": "C", "smile_residual": r}
            for t, r in enumerate(residuals)
        ]
        chain = _make_chain(rows)
        open_thresh = np.array([0.1])  # never exceeded
        close_thresh = np.array([0.0])
        out = sweep_thresholds(chain, open_thresholds=open_thresh, close_thresholds=close_thresh)
        assert len(out) == 1
        assert out.iloc[0]["n_trades"] == 0
        assert out.iloc[0]["total_pnl"] == 0.0
        assert out.iloc[0]["sharpe"] == 0.0
        assert out.iloc[0]["win_rate"] == 0.0

    def test_grid_shape_defaults(self):
        residuals = np.random.normal(0, 0.02, 20)
        rows = [
            {"timestamp": t + 1, "strike": 100, "side": "C", "smile_residual": float(r)}
            for t, r in enumerate(residuals)
        ]
        chain = _make_chain(rows)
        out = sweep_thresholds(chain)
        assert len(out) == 100  # 10 x 10 grid
        assert set(out["open_thresh"].unique()).__len__() == 10
        assert set(out["close_thresh"].unique()).__len__() == 10

    def test_identical_residuals_zero_sharpe(self):
        rows = [
            {"timestamp": t, "strike": 100, "side": "C", "smile_residual": 0.05}
            for t in range(1, 6)
        ]
        chain = _make_chain(rows)
        open_thresh = np.array([0.01])
        close_thresh = np.array([0.1])
        out = sweep_thresholds(chain, open_thresholds=open_thresh, close_thresholds=close_thresh)
        assert out.iloc[0]["sharpe"] == 0.0
        assert out.iloc[0]["total_pnl"] == 0.0

    def test_sign_flip_close(self):
        # Residual goes from positive to negative: short position should be closed by sign flip.
        residuals = [0.06, -0.06, 0.0]
        rows = [
            {"timestamp": t + 1, "strike": 100, "side": "C", "smile_residual": r}
            for t, r in enumerate(residuals)
        ]
        chain = _make_chain(rows)
        open_thresh = np.array([0.05])
        close_thresh = np.array([0.0])  # close_threshold 0 so only sign flip triggers
        out = sweep_thresholds(chain, open_thresholds=open_thresh, close_thresholds=close_thresh)
        assert out.iloc[0]["n_trades"] == 1
        # Short at 0.06, close at -0.06: PnL = -1 * (-0.06 - 0.06) = 0.12
        assert out.iloc[0]["total_pnl"] == pytest.approx(0.12)

    def test_multiple_strikes_aggregate(self):
        rows = []
        for strike in [100, 105]:
            for t in range(1, 5):
                rows.append({
                    "timestamp": t,
                    "strike": strike,
                    "side": "C",
                    "smile_residual": 0.06 if t % 2 == 1 else -0.06,
                })
        chain = _make_chain(rows)
        open_thresh = np.array([0.05])
        close_thresh = np.array([0.01])
        out = sweep_thresholds(chain, open_thresholds=open_thresh, close_thresholds=close_thresh)
        assert out.iloc[0]["n_trades"] > 0
