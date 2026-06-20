"""Unit tests for src/options/flow_toxicity.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.options.flow_toxicity import compute_flow_toxicity


def _make_chain_df(**overrides) -> pd.DataFrame:
    data = {
        "timestamp": [1, 1, 2],
        "depth_bid": [10, 5, 8],
        "depth_ask": [8, 4, 6],
        "last_trade_qty": [2, 3, 1],
        "last_trade_side": ["BUY", "SELL", "BUY"],
    }
    data.update(overrides)
    return pd.DataFrame(data)


class TestComputeFlowToxicity:
    def test_empty_dataframe(self):
        out = compute_flow_toxicity(pd.DataFrame())
        expected_cols = [
            "timestamp",
            "mean_bid_ask_ratio",
            "mean_depth_imbalance",
            "max_depth_imbalance",
            "net_flow",
            "total_depth",
            "toxicity_score",
            "n_trades",
        ]
        assert list(out.columns) == expected_cols
        assert out.empty

    def test_all_depth_zero(self):
        df = _make_chain_df(depth_bid=[0, 0, 0], depth_ask=[0, 0, 0])
        out = compute_flow_toxicity(df)
        assert out["mean_bid_ask_ratio"].tolist() == [0.0, 0.0]
        assert out["mean_depth_imbalance"].tolist() == [0.0, 0.0]
        assert out["max_depth_imbalance"].tolist() == [0.0, 0.0]

    def test_no_trades(self):
        df = _make_chain_df(
            last_trade_qty=[pd.NA, pd.NA, pd.NA],
            last_trade_side=[pd.NA, pd.NA, pd.NA],
        )
        out = compute_flow_toxicity(df)
        assert out["net_flow"].tolist() == [0.0, 0.0]
        assert out["n_trades"].tolist() == [0, 0]

    def test_buy_heavy_flow(self):
        df = _make_chain_df(
            timestamp=[1, 1, 1],
            depth_bid=[10, 10, 10],
            depth_ask=[10, 10, 10],
            last_trade_qty=[5, 3, 2],
            last_trade_side=["BUY", "BUY", "BUY"],
        )
        out = compute_flow_toxicity(df)
        assert len(out) == 1
        assert out["net_flow"].iloc[0] == 10.0
        assert out["n_trades"].iloc[0] == 3
        assert out["toxicity_score"].iloc[0] == pytest.approx(10.0 / 61.0)

    def test_sell_heavy_flow(self):
        df = _make_chain_df(
            timestamp=[1, 1, 1],
            depth_bid=[10, 10, 10],
            depth_ask=[10, 10, 10],
            last_trade_qty=[5, 3, 2],
            last_trade_side=["SELL", "SELL", "SELL"],
        )
        out = compute_flow_toxicity(df)
        assert len(out) == 1
        assert out["net_flow"].iloc[0] == -10.0
        assert out["n_trades"].iloc[0] == 3
        assert out["toxicity_score"].iloc[0] == pytest.approx(10.0 / 61.0)

    def test_balanced_book(self):
        df = _make_chain_df(
            timestamp=[1, 1],
            depth_bid=[10, 10],
            depth_ask=[10, 10],
            last_trade_qty=[5, 5],
            last_trade_side=["BUY", "SELL"],
        )
        out = compute_flow_toxicity(df)
        assert len(out) == 1
        # Book is perfectly balanced: depth_bid == depth_ask on every row
        assert out["mean_depth_imbalance"].iloc[0] == pytest.approx(0.0)
        assert out["max_depth_imbalance"].iloc[0] == pytest.approx(0.0)
        # Flow is perfectly balanced: +5 and -5
        assert out["net_flow"].iloc[0] == pytest.approx(0.0)
        assert out["toxicity_score"].iloc[0] == pytest.approx(0.0)

    def test_bid_ask_ratio_computed_correctly(self):
        df = _make_chain_df(
            timestamp=[1],
            depth_bid=[9],
            depth_ask=[2],
            last_trade_qty=[pd.NA],
            last_trade_side=[pd.NA],
        )
        out = compute_flow_toxicity(df)
        # bid_ask_ratio = 9 / (2 + 1) = 3.0
        assert out["mean_bid_ask_ratio"].iloc[0] == pytest.approx(3.0)

    def test_depth_imbalance_max_is_absolute(self):
        df = _make_chain_df(
            timestamp=[1, 1],
            depth_bid=[100, 1],
            depth_ask=[1, 100],
            last_trade_qty=[pd.NA, pd.NA],
            last_trade_side=[pd.NA, pd.NA],
        )
        out = compute_flow_toxicity(df)
        # Imbalances: (100-1)/(100+1+1) ≈ 0.9706 and (1-100)/(1+100+1) ≈ -0.9706
        assert out["mean_depth_imbalance"].iloc[0] == pytest.approx(0.0, abs=1e-6)
        assert out["max_depth_imbalance"].iloc[0] == pytest.approx(99 / 102)

    def test_total_depth_aggregated_per_timestamp(self):
        df = _make_chain_df(
            timestamp=[1, 1, 2],
            depth_bid=[10, 20, 5],
            depth_ask=[5, 10, 2],
            last_trade_qty=[pd.NA, pd.NA, pd.NA],
            last_trade_side=[pd.NA, pd.NA, pd.NA],
        )
        out = compute_flow_toxicity(df)
        # timestamp 1: (10+5) + (20+10) = 45
        # timestamp 2: (5+2) = 7
        assert out["total_depth"].tolist() == [45.0, 7.0]
