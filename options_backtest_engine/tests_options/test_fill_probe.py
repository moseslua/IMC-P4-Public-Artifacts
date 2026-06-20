"""Tests for src/options/fill_probe.py probe_fill_model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.options.fill_probe import probe_fill_model


def _make_chain(rows: list[dict]) -> pd.DataFrame:
    """Build a minimal chain DataFrame with required columns."""
    df = pd.DataFrame(rows)
    for col, dtype in {
        "timestamp": "int64",
        "underlying_mid": "float64",
        "strike": "int64",
        "side": "str",
        "tte": "float64",
        "bid": "float64",
        "ask": "float64",
        "mid": "float64",
        "spread": "float64",
        "moneyness": "float64",
        "iv": "float64",
        "depth_bid": "int64",
        "depth_ask": "int64",
    }.items():
        if col not in df.columns:
            df[col] = pd.Series(dtype=dtype)
        else:
            df[col] = df[col].astype(dtype)
    return df


class TestEmptyInput:
    def test_empty_dataframe_returns_defaults(self):
        result = probe_fill_model(pd.DataFrame())
        assert result["recommendation"] == "intercept_adequate"
        assert result["mean_spread_by_moneyness"] == {}
        assert result["mean_depth_by_moneyness"] == {}
        assert result["intercept_effectiveness_score"] == 1.0
        assert "Empty input" in result["notes"]


class TestDeepOtmWideSpreads:
    def test_wide_spread_in_deep_otm_recommends_widen_threshold(self):
        # underlying_spread=2.0, max_spread_multiple=5.0 → threshold=10.0
        # Deep OTM with spread 15.0 > 10.0
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 70,
             "side": "P", "tte": 0.25, "bid": 0.5, "ask": 15.5, "mid": 8.0,
             "spread": 15.0, "moneyness": -0.30, "iv": 0.30,
             "depth_bid": 10, "depth_ask": 10},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 75,
             "side": "P", "tte": 0.25, "bid": 1.0, "ask": 16.0, "mid": 8.5,
             "spread": 15.0, "moneyness": -0.25, "iv": 0.28,
             "depth_bid": 10, "depth_ask": 10},
        ])
        result = probe_fill_model(chain)
        assert result["recommendation"] == "widen_threshold"
        assert "otm" in result["mean_spread_by_moneyness"] or "deep_otm" in result["mean_spread_by_moneyness"]
        assert result["intercept_effectiveness_score"] < 1.0


class TestAtmTightSpreads:
    def test_tight_atm_spread_recommends_intercept_adequate(self):
        # ATM spread of 2.0, underlying_spread=2.0, multiple=5.0 → threshold=10.0
        # Spread is well below threshold, depth is healthy
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "bid": 4.0, "ask": 6.0, "mid": 5.0,
             "spread": 2.0, "moneyness": 0.0, "iv": 0.20,
             "depth_bid": 20, "depth_ask": 20},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "P", "tte": 0.25, "bid": 3.0, "ask": 5.0, "mid": 4.0,
             "spread": 2.0, "moneyness": 0.0, "iv": 0.20,
             "depth_bid": 20, "depth_ask": 20},
        ])
        result = probe_fill_model(chain)
        assert result["recommendation"] == "intercept_adequate"
        assert "atm" in result["mean_spread_by_moneyness"]
        assert result["intercept_effectiveness_score"] == pytest.approx(1.0, abs=1e-3)


class TestLowDepthEverywhere:
    def test_low_depth_all_buckets_recommends_add_queue_penalty(self):
        # Depth < 5 in all buckets, spread below threshold
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 65,
             "side": "P", "tte": 0.25, "bid": 0.2, "ask": 1.2, "mid": 0.7,
             "spread": 1.0, "moneyness": -0.35, "iv": 0.35,
             "depth_bid": 2, "depth_ask": 2},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 80,
             "side": "P", "tte": 0.25, "bid": 1.0, "ask": 2.0, "mid": 1.5,
             "spread": 1.0, "moneyness": -0.20, "iv": 0.25,
             "depth_bid": 2, "depth_ask": 2},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "bid": 4.0, "ask": 5.0, "mid": 4.5,
             "spread": 1.0, "moneyness": 0.0, "iv": 0.20,
             "depth_bid": 2, "depth_ask": 2},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 120,
             "side": "C", "tte": 0.25, "bid": 1.0, "ask": 2.0, "mid": 1.5,
             "spread": 1.0, "moneyness": 0.20, "iv": 0.22,
             "depth_bid": 2, "depth_ask": 2},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 135,
             "side": "C", "tte": 0.25, "bid": 0.2, "ask": 1.2, "mid": 0.7,
             "spread": 1.0, "moneyness": 0.35, "iv": 0.30,
             "depth_bid": 2, "depth_ask": 2},
        ])
        result = probe_fill_model(chain)
        assert result["recommendation"] == "add_queue_penalty"
        assert result["intercept_effectiveness_score"] < 1.0
        assert "Depth below 5" in result["notes"]


class TestEdgeCases:
    def test_missing_required_columns_raises(self):
        bad_df = pd.DataFrame({"moneyness": [0.0]})
        with pytest.raises(ValueError, match="Missing required columns"):
            probe_fill_model(bad_df)

    def test_single_row(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "bid": 4.0, "ask": 6.0, "mid": 5.0,
             "spread": 2.0, "moneyness": 0.0, "iv": 0.20,
             "depth_bid": 10, "depth_ask": 10},
        ])
        result = probe_fill_model(chain)
        assert result["recommendation"] == "intercept_adequate"
        assert "atm" in result["mean_spread_by_moneyness"]
        assert "atm" in result["mean_depth_by_moneyness"]
