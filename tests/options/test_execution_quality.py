"""Tests for src/options/execution_quality.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.options.execution_quality import estimate_execution_quality


class TestEstimateExecutionQuality:
    """Tests for estimate_execution_quality."""

    def test_empty_input_returns_empty_df(self):
        result = estimate_execution_quality(pd.DataFrame())
        assert result.empty
        assert list(result.columns) == [
            "queue_position",
            "time_to_fill_est",
            "slippage_est",
            "execution_score",
        ]

    def test_no_fills_uses_heuristic_slippage(self):
        chain = pd.DataFrame({
            "timestamp": [1, 1],
            "strike": [100, 100],
            "side": ["C", "P"],
            "bid": [1.0, 2.0],
            "ask": [2.0, 3.0],
            "mid": [1.5, 2.5],
            "spread": [1.0, 1.0],
            "depth_bid": [9, 19],
            "depth_ask": [1, 1],
            "last_trade_qty": [5, 10],
        })
        result = estimate_execution_quality(chain)

        # queue_position: C=buy → depth_bid/total, P=sell → depth_ask/total
        assert pytest.approx(result.loc[0, "queue_position"]) == 9 / 10
        assert pytest.approx(result.loc[1, "queue_position"]) == 1 / 20

        # time_to_fill_est = spread / (depth + 1)
        assert pytest.approx(result.loc[0, "time_to_fill_est"]) == 1.0 / 11
        assert pytest.approx(result.loc[1, "time_to_fill_est"]) == 1.0 / 21

        # heuristic slippage = spread * (1 + size / (depth + 1))
        expected_slip_0 = 1.0 * (1 + 5 / 11)
        expected_slip_1 = 1.0 * (1 + 10 / 21)
        assert pytest.approx(result.loc[0, "slippage_est"]) == expected_slip_0
        assert pytest.approx(result.loc[1, "slippage_est"]) == expected_slip_1

        # execution_score = 1.0 - slippage / spread
        assert pytest.approx(result.loc[0, "execution_score"]) == 1.0 - expected_slip_0 / 1.0
        assert pytest.approx(result.loc[1, "execution_score"]) == 1.0 - expected_slip_1 / 1.0

    def test_with_fills_uses_actual_slippage(self):
        chain = pd.DataFrame({
            "timestamp": [1, 2],
            "strike": [100, 100],
            "side": ["C", "C"],
            "bid": [1.0, 1.0],
            "ask": [2.0, 2.0],
            "mid": [1.5, 1.5],
            "spread": [1.0, 1.0],
            "depth_bid": [10, 10],
            "depth_ask": [10, 10],
            "last_trade_qty": [1, 1],
        })
        fills = pd.DataFrame({
            "timestamp": [1, 1, 2],
            "strike": [100, 100, 100],
            "side": ["C", "C", "C"],
            "fill_price": [1.6, 1.7, 1.8],
        })
        result = estimate_execution_quality(chain, fills_df=fills)

        # Row 0: mean fill slippage = ((1.6 - 1.5) + (1.7 - 1.5)) / 2 = 0.15
        assert pytest.approx(result.loc[0, "slippage_est"]) == 0.15
        # Row 1: fill slippage = 1.8 - 1.5 = 0.3
        assert pytest.approx(result.loc[1, "slippage_est"]) == 0.3

        # Scores reflect actual slippage
        assert pytest.approx(result.loc[0, "execution_score"]) == 1.0 - 0.15 / 1.0
        assert pytest.approx(result.loc[1, "execution_score"]) == 1.0 - 0.3 / 1.0

    def test_partial_fills_fallback_to_heuristic(self):
        chain = pd.DataFrame({
            "timestamp": [1, 2],
            "strike": [100, 100],
            "side": ["C", "C"],
            "bid": [1.0, 1.0],
            "ask": [2.0, 2.0],
            "mid": [1.5, 1.5],
            "spread": [1.0, 1.0],
            "depth_bid": [10, 10],
            "depth_ask": [10, 10],
            "last_trade_qty": [5, 5],
        })
        fills = pd.DataFrame({
            "timestamp": [1],
            "strike": [100],
            "side": ["C"],
            "fill_price": [1.6],
        })
        result = estimate_execution_quality(chain, fills_df=fills)

        # Row 0 has a fill → actual slippage
        assert pytest.approx(result.loc[0, "slippage_est"]) == 0.1

        # Row 1 has no fill → heuristic
        expected_heuristic = 1.0 * (1 + 5 / 21)
        assert pytest.approx(result.loc[1, "slippage_est"]) == expected_heuristic

    def test_missing_depth_defaults_to_one(self):
        chain = pd.DataFrame({
            "timestamp": [1],
            "strike": [100],
            "side": ["C"],
            "bid": [1.0],
            "ask": [2.0],
            "mid": [1.5],
            "spread": [1.0],
        })
        result = estimate_execution_quality(chain)

        # depth defaults to 1 for both bid and ask → total = 2
        assert pytest.approx(result.loc[0, "queue_position"]) == 1 / 2
        assert pytest.approx(result.loc[0, "time_to_fill_est"]) == 1.0 / 3

        # heuristic slippage with default size=1 (last_trade_qty missing)
        assert pytest.approx(result.loc[0, "slippage_est"]) == 1.0 * (1 + 1 / 3)
        assert pytest.approx(result.loc[0, "execution_score"]) == 1.0 - (4 / 3) / 1.0

    def test_zero_spread_avoids_division_by_zero(self):
        chain = pd.DataFrame({
            "timestamp": [1],
            "strike": [100],
            "side": ["C"],
            "bid": [1.0],
            "ask": [1.0],
            "mid": [1.0],
            "spread": [0.0],
            "depth_bid": [10],
            "depth_ask": [10],
        })
        result = estimate_execution_quality(chain)

        assert result.loc[0, "execution_score"] == 1.0

    def test_nan_depth_treated_as_one(self):
        chain = pd.DataFrame({
            "timestamp": [1],
            "strike": [100],
            "side": ["C"],
            "bid": [1.0],
            "ask": [2.0],
            "mid": [1.5],
            "spread": [1.0],
            "depth_bid": [np.nan],
            "depth_ask": [np.nan],
        })
        result = estimate_execution_quality(chain)

        # NaN depth should be treated as 1
        assert pytest.approx(result.loc[0, "queue_position"]) == 1 / 2
        assert pytest.approx(result.loc[0, "time_to_fill_est"]) == 1.0 / 3
