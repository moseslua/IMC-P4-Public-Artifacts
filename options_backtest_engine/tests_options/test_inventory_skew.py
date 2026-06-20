"""Tests for src/options/inventory_skew.py compute_inventory_skew."""

from __future__ import annotations

import pandas as pd
import pytest

from src.options.inventory_skew import compute_inventory_skew


def _make_chain(rows: list[dict]) -> pd.DataFrame:
    """Helper to build a minimal chain DataFrame."""
    df = pd.DataFrame(rows)
    return df


def _make_greeks(rows: list[dict]) -> pd.DataFrame:
    """Helper to build a minimal greeks DataFrame."""
    df = pd.DataFrame(rows)
    return df


class TestComputeInventorySkewEmpty:
    def test_empty_greeks_returns_neutral_no_skew(self):
        chain = _make_chain([
            {"timestamp": 1, "strike": 100, "side": "C", "bid": 3.0, "ask": 4.0},
            {"timestamp": 1, "strike": 100, "side": "P", "bid": 3.0, "ask": 4.0},
        ])
        greeks = pd.DataFrame(columns=["delta", "gamma", "vega"])
        out = compute_inventory_skew(greeks, chain)

        assert (out["bid_offset"] == 0.0).all()
        assert (out["ask_offset"] == 0.0).all()
        assert (out["max_size"] == 1.0).all()
        assert (out["skew_direction"] == "neutral").all()

    def test_empty_chain_still_returns_schema(self):
        chain = pd.DataFrame(columns=["timestamp", "strike", "side"])
        greeks = _make_greeks([
            {"delta": 10.0, "gamma": 1.0, "vega": 5.0},
        ])
        out = compute_inventory_skew(greeks, chain)
        assert out.empty
        assert "bid_offset" in out.columns
        assert "ask_offset" in out.columns
        assert "max_size" in out.columns
        assert "skew_direction" in out.columns


class TestComputeInventorySkewNoPositions:
    def test_all_zero_greeks_no_skew(self):
        chain = _make_chain([
            {"timestamp": 1, "strike": 100, "side": "C"},
            {"timestamp": 1, "strike": 105, "side": "P"},
        ])
        greeks = _make_greeks([
            {"delta": 0.0, "gamma": 0.0, "vega": 0.0},
            {"delta": 0.0, "gamma": 0.0, "vega": 0.0},
        ])
        out = compute_inventory_skew(greeks, chain)

        assert (out["bid_offset"] == 0.0).all()
        assert (out["ask_offset"] == 0.0).all()
        assert (out["max_size"] == 1.0).all()
        assert (out["skew_direction"] == "neutral").all()


class TestComputeInventorySkewDelta:
    def test_long_delta_bearish_skew(self):
        chain = _make_chain([
            {"timestamp": 1, "strike": 100, "side": "C"},
            {"timestamp": 1, "strike": 100, "side": "P"},
        ])
        greeks = _make_greeks([
            {"delta": 6.0, "gamma": 0.5, "vega": 2.0},
            {"delta": 4.0, "gamma": 0.5, "vega": 2.0},
        ])
        out = compute_inventory_skew(greeks, chain, delta_threshold=5.0)

        # portfolio_delta = 10.0
        expected_bid_offset = -10.0 * 0.5  # -5.0
        expected_ask_offset = 10.0 * 0.5   # 5.0

        assert (out["bid_offset"] == expected_bid_offset).all()
        assert (out["ask_offset"] == expected_ask_offset).all()
        assert (out["skew_direction"] == "bearish").all()

    def test_short_delta_bullish_skew(self):
        chain = _make_chain([
            {"timestamp": 1, "strike": 100, "side": "C"},
        ])
        greeks = _make_greeks([
            {"delta": -8.0, "gamma": 0.2, "vega": 1.0},
        ])
        out = compute_inventory_skew(greeks, chain, delta_threshold=5.0)

        expected_bid_offset = -(-8.0) * 0.5  # 4.0
        expected_ask_offset = -8.0 * 0.5     # -4.0

        assert out.iloc[0]["bid_offset"] == pytest.approx(expected_bid_offset)
        assert out.iloc[0]["ask_offset"] == pytest.approx(expected_ask_offset)
        assert out.iloc[0]["skew_direction"] == "bullish"

    def test_delta_below_threshold_is_neutral(self):
        chain = _make_chain([
            {"timestamp": 1, "strike": 100, "side": "C"},
        ])
        greeks = _make_greeks([
            {"delta": 3.0, "gamma": 0.0, "vega": 0.0},
        ])
        out = compute_inventory_skew(greeks, chain, delta_threshold=5.0)

        # Offsets are still computed even when below threshold
        assert out.iloc[0]["bid_offset"] == pytest.approx(-3.0 * 0.5)
        assert out.iloc[0]["ask_offset"] == pytest.approx(3.0 * 0.5)
        assert out.iloc[0]["skew_direction"] == "neutral"


class TestComputeInventorySkewSize:
    def test_high_gamma_reduces_size(self):
        chain = _make_chain([
            {"timestamp": 1, "strike": 100, "side": "C"},
        ])
        greeks = _make_greeks([
            {"delta": 0.0, "gamma": 15.0, "vega": 0.0},
        ])
        out = compute_inventory_skew(
            greeks, chain, gamma_size_cap=10.0, vega_size_cap=50.0, base_size=10.0
        )

        # gamma_scalar = max(0, 1 - 15/10) = 0
        # vega_scalar = max(0, 1 - 0/50) = 1
        # max_size = 10 * min(0, 1) = 0
        assert out.iloc[0]["max_size"] == 0.0

    def test_high_vega_reduces_size(self):
        chain = _make_chain([
            {"timestamp": 1, "strike": 100, "side": "C"},
        ])
        greeks = _make_greeks([
            {"delta": 0.0, "gamma": 0.0, "vega": 75.0},
        ])
        out = compute_inventory_skew(
            greeks, chain, gamma_size_cap=10.0, vega_size_cap=50.0, base_size=10.0
        )

        # gamma_scalar = 1
        # vega_scalar = max(0, 1 - 75/50) = 0
        # max_size = 10 * min(1, 0) = 0
        assert out.iloc[0]["max_size"] == 0.0

    def test_moderate_gamma_partial_size_reduction(self):
        chain = _make_chain([
            {"timestamp": 1, "strike": 100, "side": "C"},
        ])
        greeks = _make_greeks([
            {"delta": 0.0, "gamma": 5.0, "vega": 0.0},
        ])
        out = compute_inventory_skew(
            greeks, chain, gamma_size_cap=10.0, vega_size_cap=50.0, base_size=10.0
        )

        # gamma_scalar = max(0, 1 - 5/10) = 0.5
        # vega_scalar = 1
        expected_max_size = 10.0 * 0.5
        assert out.iloc[0]["max_size"] == pytest.approx(expected_max_size)

    def test_both_greeks_both_scalars(self):
        chain = _make_chain([
            {"timestamp": 1, "strike": 100, "side": "C"},
        ])
        greeks = _make_greeks([
            {"delta": 0.0, "gamma": 2.0, "vega": 25.0},
        ])
        out = compute_inventory_skew(
            greeks, chain, gamma_size_cap=10.0, vega_size_cap=50.0, base_size=10.0
        )

        # gamma_scalar = 1 - 2/10 = 0.8
        # vega_scalar = 1 - 25/50 = 0.5
        expected_max_size = 10.0 * min(0.8, 0.5)
        assert out.iloc[0]["max_size"] == pytest.approx(expected_max_size)


class TestComputeInventorySkewColumns:
    def test_missing_greeks_columns_raises(self):
        chain = _make_chain([{"timestamp": 1, "strike": 100, "side": "C"}])
        greeks = pd.DataFrame({"delta": [1.0]})  # missing gamma, vega
        with pytest.raises(ValueError, match="greeks_df missing required columns"):
            compute_inventory_skew(greeks, chain)

    def test_missing_chain_columns_raises(self):
        chain = pd.DataFrame({"strike": [100]})  # missing timestamp, side
        greeks = _make_greeks([{"delta": 1.0, "gamma": 0.1, "vega": 0.5}])
        with pytest.raises(ValueError, match="chain_df missing required columns"):
            compute_inventory_skew(greeks, chain)


class TestComputeInventorySkewPreservesChain:
    def test_original_chain_columns_preserved(self):
        chain = _make_chain([
            {"timestamp": 1, "strike": 100, "side": "C", "extra_col": "foo"},
        ])
        greeks = _make_greeks([
            {"delta": 0.0, "gamma": 0.0, "vega": 0.0},
        ])
        out = compute_inventory_skew(greeks, chain)

        assert "extra_col" in out.columns
        assert out.iloc[0]["extra_col"] == "foo"
        assert "bid_offset" in out.columns
        assert "ask_offset" in out.columns
        assert "max_size" in out.columns
        assert "skew_direction" in out.columns
