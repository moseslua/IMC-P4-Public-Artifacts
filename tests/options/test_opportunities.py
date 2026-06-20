"""Tests for src/options/opportunities.py rank_opportunities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.options.opportunities import rank_opportunities
from src.options.schema import OPTION_CHAIN_SCHEMA


def _make_chain(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    defaults = {"bid": 0, "ask": 1, "spread": 1, "depth_bid": 10, "depth_ask": 10}
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val
    if "mid" not in df.columns:
        df["mid"] = (df["bid"] + df["ask"]) / 2.0

    for col in ("smile_residual", "theo_residual", "iv"):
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


class TestRankOpportunitiesEmpty:
    def test_empty_input_returns_empty_with_schema(self):
        out = rank_opportunities(pd.DataFrame())
        assert out.empty
        assert list(out.columns) == [
            "timestamp", "opp_id", "opp_type", "strikes", "sides",
            "expected_edge", "residual_mag", "spread_cost", "depth_score",
            "headroom", "expected_halflife", "confidence",
        ]

    def test_no_valid_residuals_returns_empty(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "iv": 0.20, "moneyness": 0.0,
             "smile_residual": np.nan},
        ])
        out = rank_opportunities(chain)
        assert out.empty


class TestRankOpportunitiesBasic:
    def test_ranking_order_and_top_n(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "iv": 0.20, "moneyness": 0.0,
             "smile_residual": 5.0, "spread": 1, "depth_bid": 10, "depth_ask": 10},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 105,
             "side": "C", "tte": 0.25, "iv": 0.22, "moneyness": 0.05,
             "smile_residual": 2.0, "spread": 1, "depth_bid": 10, "depth_ask": 10},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 110,
             "side": "C", "tte": 0.25, "iv": 0.18, "moneyness": 0.10,
             "smile_residual": 5.0, "spread": 10, "depth_bid": 10, "depth_ask": 10},
        ])
        out = rank_opportunities(chain, top_n=2)
        assert len(out) == 2
        assert out.iloc[0]["opp_id"] == "1_100_C"
        assert out.iloc[1]["opp_id"] == "1_105_C"

    def test_cross_strike_arb_classification(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "iv": 0.20, "moneyness": 0.0,
             "smile_residual": 5.0},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 105,
             "side": "C", "tte": 0.25, "iv": 0.22, "moneyness": 0.05,
             "smile_residual": 3.0},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 110,
             "side": "P", "tte": 0.25, "iv": 0.18, "moneyness": 0.10,
             "smile_residual": -2.0},
        ])
        out = rank_opportunities(chain)
        types = dict(zip(out["opp_id"], out["opp_type"]))
        assert types["1_100_C"] == "cross_strike_arb"
        assert types["1_105_C"] == "cross_strike_arb"
        assert types["1_110_P"] == "smile_scalp"

    def test_smile_scalp_when_mixed_signs(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "iv": 0.20, "moneyness": 0.0,
             "smile_residual": 5.0},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 105,
             "side": "P", "tte": 0.25, "iv": 0.22, "moneyness": 0.05,
             "smile_residual": -3.0},
        ])
        out = rank_opportunities(chain)
        assert (out["opp_type"] == "smile_scalp").all()


class TestRankOpportunitiesHeadroom:
    def test_headroom_zero_filters_out(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "iv": 0.20, "moneyness": 0.0,
             "smile_residual": 5.0},
        ])
        positions = pd.DataFrame({
            "timestamp": [1], "strike": [100], "side": ["C"], "position": [80],
        })
        out = rank_opportunities(chain, positions_df=positions, position_limit=80)
        assert out.empty

    def test_headroom_positive_keeps_in(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "iv": 0.20, "moneyness": 0.0,
             "smile_residual": 5.0},
        ])
        positions = pd.DataFrame({
            "timestamp": [1], "strike": [100], "side": ["C"], "position": [79],
        })
        out = rank_opportunities(chain, positions_df=positions, position_limit=80)
        assert len(out) == 1
        assert out.iloc[0]["headroom"] == 1

    def test_missing_position_defaults_to_full_headroom(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "iv": 0.20, "moneyness": 0.0,
             "smile_residual": 5.0},
        ])
        positions = pd.DataFrame({
            "timestamp": [1], "strike": [100], "side": ["P"], "position": [50],
        })
        out = rank_opportunities(chain, positions_df=positions, position_limit=80)
        assert len(out) == 1
        assert out.iloc[0]["headroom"] == 80


class TestRankOpportunitiesSpreadFilter:
    def test_spread_too_wide_filters_out(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "iv": 0.20, "moneyness": 0.0,
             "smile_residual": 2.0, "spread": 5},
        ])
        out = rank_opportunities(chain)
        assert out.empty

    def test_spread_within_threshold_keeps_in(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "iv": 0.20, "moneyness": 0.0,
             "smile_residual": 2.0, "spread": 4},
        ])
        out = rank_opportunities(chain)
        assert len(out) == 1
