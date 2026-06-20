"""Tests for src/options/execution.py slippage and liquidity functions."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.options.execution import fit_slippage_model, score_liquidity


class TestFitSlippageModel:
    """Tests for fit_slippage_model."""

    def test_empty_chain_returns_heuristic(self):
        result = fit_slippage_model(pd.DataFrame())
        assert result["type"] == "heuristic"
        assert result["coeffs"] == {}
        assert "spread" in result["formula"]

    def test_no_fills_returns_heuristic(self):
        chain = pd.DataFrame({
            "timestamp": [1],
            "strike": [100],
            "side": ["C"],
            "bid": [1.0],
            "ask": [2.0],
            "mid": [1.5],
            "spread": [1.0],
            "moneyness": [0.0],
            "depth_bid": [10],
            "depth_ask": [10],
        })
        result = fit_slippage_model(chain)
        assert result["type"] == "heuristic"
        assert result["coeffs"] == {}
        assert result["formula"] == "spread * (1 + size / (depth + 1))"

    def test_empty_fills_returns_heuristic(self):
        chain = pd.DataFrame({
            "timestamp": [1],
            "strike": [100],
            "side": ["C"],
            "bid": [1.0],
            "ask": [2.0],
            "mid": [1.5],
            "spread": [1.0],
            "moneyness": [0.0],
            "depth_bid": [10],
            "depth_ask": [10],
        })
        result = fit_slippage_model(chain, fills_df=pd.DataFrame())
        assert result["type"] == "heuristic"

    def test_regression_with_synthetic_fills(self):
        # Build a deterministic chain where we know the relationship.
        np.random.seed(42)
        n = 200
        timestamps = np.arange(1, n + 1)
        strikes = np.random.choice([95, 100, 105], size=n)
        sides = np.random.choice(["C", "P"], size=n)
        spread = np.random.uniform(0.5, 2.0, size=n)
        depth_bid = np.random.randint(5, 50, size=n)
        depth_ask = np.random.randint(5, 50, size=n)
        moneyness = np.random.uniform(-0.05, 0.05, size=n)
        mid = 100.0 + moneyness * 1000.0  # fake mid price

        chain = pd.DataFrame({
            "timestamp": timestamps,
            "strike": strikes,
            "side": sides,
            "bid": mid - spread / 2,
            "ask": mid + spread / 2,
            "mid": mid,
            "spread": spread,
            "moneyness": moneyness,
            "depth_bid": depth_bid,
            "depth_ask": depth_ask,
        })

        # Generate synthetic fills: slippage = 0.1 + 0.3*spread + 2.0/depth + 0.5*|moneyness| + noise
        fills = chain.copy()
        fills["fill_price"] = (
            fills["mid"]
            + 0.1
            + 0.3 * fills["spread"]
            + 2.0 / np.where(fills["side"] == "C", fills["depth_ask"], fills["depth_bid"])
            + 0.5 * fills["moneyness"].abs()
            + np.random.normal(0, 0.01, size=n)
        )
        fills["size"] = np.random.randint(1, 10, size=n)
        fills = fills[["timestamp", "strike", "side", "fill_price", "size"]]

        result = fit_slippage_model(chain, fills_df=fills)
        assert result["type"] == "regression"
        coeffs = result["coeffs"]
        assert "intercept" in coeffs
        assert "spread" in coeffs
        assert "inverse_depth" in coeffs
        assert "abs_moneyness" in coeffs

        # Coefficients should be close to the ground-truth values
        assert pytest.approx(coeffs["intercept"], abs=0.05) == 0.1
        assert pytest.approx(coeffs["spread"], abs=0.05) == 0.3
        assert pytest.approx(coeffs["inverse_depth"], abs=0.2) == 2.0
        assert pytest.approx(coeffs["abs_moneyness"], abs=0.1) == 0.5
        # Formula should contain the fitted intercept value
        assert str(round(coeffs["intercept"], 2)) in result["formula"]

    def test_fills_with_no_merge_matches_returns_heuristic(self):
        chain = pd.DataFrame({
            "timestamp": [1],
            "strike": [100],
            "side": ["C"],
            "bid": [1.0],
            "ask": [2.0],
            "mid": [1.5],
            "spread": [1.0],
            "moneyness": [0.0],
            "depth_bid": [10],
            "depth_ask": [10],
        })
        fills = pd.DataFrame({
            "timestamp": [2],  # different timestamp → no merge match
            "strike": [100],
            "side": ["C"],
            "fill_price": [2.0],
            "size": [5],
        })
        result = fit_slippage_model(chain, fills_df=fills)
        assert result["type"] == "heuristic"


class TestScoreLiquidity:
    """Tests for score_liquidity."""

    def test_empty_chain_returns_empty_df(self):
        result = score_liquidity(pd.DataFrame())
        assert result.empty
        assert list(result.columns) == [
            "liquidity_score",
            "time_to_fill_est",
            "depth_decay_rate",
        ]

    def test_liquidity_score_and_time_to_fill(self):
        chain = pd.DataFrame({
            "timestamp": [1, 1, 2, 2],
            "strike": [100, 100, 100, 100],
            "side": ["C", "P", "C", "P"],
            "spread": [1.0, 2.0, 1.0, 2.0],
            "depth_bid": [9, 19, 9, 19],
            "depth_ask": [1, 1, 1, 1],
        })
        result = score_liquidity(chain)
        # depth = depth_bid + depth_ask → [10, 20, 10, 20]
        # liquidity_score = depth / (spread + 1)
        assert pytest.approx(result.loc[0, "liquidity_score"]) == 10 / 2
        assert pytest.approx(result.loc[1, "liquidity_score"]) == 20 / 3
        # time_to_fill_est = spread / (depth + 1)
        assert pytest.approx(result.loc[0, "time_to_fill_est"]) == 1.0 / 11
        assert pytest.approx(result.loc[1, "time_to_fill_est"]) == 2.0 / 21

    def test_depth_decay_rate_per_strike_side(self):
        chain = pd.DataFrame({
            "timestamp": [1, 2, 3, 1, 2],
            "strike": [100, 100, 100, 105, 105],
            "side": ["C", "C", "C", "P", "P"],
            "spread": [1.0, 1.0, 1.0, 2.0, 2.0],
            "depth_bid": [10, 8, 6, 20, 15],
            "depth_ask": [0, 0, 0, 0, 0],
        })
        result = score_liquidity(chain)
        # Group (100, C): depth = [10, 8, 6]
        #   decay at t=2: (10 - 8) / 10 = 0.2
        #   decay at t=3: (8 - 6) / 8 = 0.25
        # Group (105, P): depth = [20, 15]
        #   decay at t=2: (20 - 15) / 20 = 0.25
        mask_100c = (chain["strike"] == 100) & (chain["side"] == "C")
        mask_105p = (chain["strike"] == 105) & (chain["side"] == "P")

        assert math.isnan(result.loc[mask_100c & (chain["timestamp"] == 1), "depth_decay_rate"].iloc[0])
        assert pytest.approx(result.loc[mask_100c & (chain["timestamp"] == 2), "depth_decay_rate"].iloc[0]) == 0.2
        assert pytest.approx(result.loc[mask_100c & (chain["timestamp"] == 3), "depth_decay_rate"].iloc[0]) == 0.25

        assert math.isnan(result.loc[mask_105p & (chain["timestamp"] == 1), "depth_decay_rate"].iloc[0])
        assert pytest.approx(result.loc[mask_105p & (chain["timestamp"] == 2), "depth_decay_rate"].iloc[0]) == 0.25

    def test_depth_decay_rate_with_unsorted_input(self):
        chain = pd.DataFrame({
            "timestamp": [3, 1, 2],
            "strike": [100, 100, 100],
            "side": ["C", "C", "C"],
            "spread": [1.0, 1.0, 1.0],
            "depth_bid": [6, 10, 8],
            "depth_ask": [0, 0, 0],
        })
        result = score_liquidity(chain)
        # After sorting by (strike, side, timestamp): depths [10, 8, 6]
        # t=1: NaN, t=2: 0.2, t=3: 0.25
        by_ts = result.copy()
        by_ts["timestamp"] = chain["timestamp"]
        by_ts = by_ts.sort_values("timestamp").reset_index(drop=True)

        assert math.isnan(by_ts.loc[0, "depth_decay_rate"])
        assert pytest.approx(by_ts.loc[1, "depth_decay_rate"]) == 0.2
        assert pytest.approx(by_ts.loc[2, "depth_decay_rate"]) == 0.25

    def test_zero_depth_handling(self):
        chain = pd.DataFrame({
            "timestamp": [1],
            "strike": [100],
            "side": ["C"],
            "spread": [0.5],
            "depth_bid": [0],
            "depth_ask": [0],
        })
        result = score_liquidity(chain)
        assert pytest.approx(result.loc[0, "liquidity_score"]) == 0.0 / 1.5
        assert pytest.approx(result.loc[0, "time_to_fill_est"]) == 0.5 / 1.0
