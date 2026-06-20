"""Tests for src/options/hedge_cost.py compare_hedge_policies."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.options.hedge_cost import compare_hedge_policies


class TestEmptyAndEdgeCases:
    def test_empty_inputs_returns_empty_df(self):
        result = compare_hedge_policies(
            chain_df=pd.DataFrame(),
            positions_df=pd.DataFrame(),
            greeks_df=pd.DataFrame(),
        )
        assert result.empty
        assert list(result.columns) == [
            "policy",
            "total_hedge_trades",
            "total_spread_paid",
            "slippage",
            "variance_reduced",
            "net_pnl",
        ]

    def test_single_timestamp_no_transitions(self):
        chain = pd.DataFrame({
            "timestamp": [1],
            "underlying_mid": [100.0],
        })
        greeks = pd.DataFrame({
            "timestamp": [1],
            "delta": [10.0],
        })
        result = compare_hedge_policies(chain, pd.DataFrame(), greeks)
        assert (result["total_hedge_trades"] == 0).all()
        assert (result["net_pnl"] == 0.0).all()
        assert (result["variance_reduced"] == 0.0).all()

    def test_no_delta_exposure_all_zero(self):
        chain = pd.DataFrame({
            "timestamp": [1, 2, 3, 4, 5],
            "underlying_mid": [100.0, 101.0, 102.0, 101.0, 100.0],
        })
        greeks = pd.DataFrame({
            "timestamp": [1, 2, 3, 4, 5],
            "delta": [0.0, 0.0, 0.0, 0.0, 0.0],
        })
        result = compare_hedge_policies(chain, pd.DataFrame(), greeks)
        assert (result["total_hedge_trades"] == 0).all()
        assert (result["total_spread_paid"] == 0.0).all()
        assert (result["net_pnl"] == 0.0).all()


class TestThresholdHedge:
    def test_hedges_when_delta_exceeds_threshold(self):
        # 4 timestamps → 3 periods
        # delta: [10, 3, 10] applied to periods [1→2, 2→3, 3→4]
        # price changes: [+1, +1, +1]
        chain = pd.DataFrame({
            "timestamp": [1, 2, 3, 4],
            "underlying_mid": [100.0, 101.0, 102.0, 103.0],
        })
        greeks = pd.DataFrame({
            "timestamp": [1, 2, 3, 4],
            "delta": [10.0, 3.0, 10.0, 0.0],
        })
        result = compare_hedge_policies(
            chain, pd.DataFrame(), greeks,
            delta_threshold=5.0, underlying_spread=2.0,
        )
        row = result[result["policy"] == "threshold"].iloc[0]
        # Hedge at periods 0 and 2 (|10| > 5), not at period 1 (|3| ≤ 5)
        assert row["total_hedge_trades"] == 2
        # spread paid = (10 + 10) * 2 / 2 = 20
        assert row["total_spread_paid"] == 20.0
        # delta P&L: 0 + 3*1 + 0 = 3;  net = 3 - 20 = -17
        assert row["net_pnl"] == -17.0

    def test_variance_reduced_positive_when_hedging_works(self):
        chain = pd.DataFrame({
            "timestamp": [1, 2, 3, 4],
            "underlying_mid": [100.0, 101.0, 102.0, 103.0],
        })
        greeks = pd.DataFrame({
            "timestamp": [1, 2, 3, 4],
            "delta": [10.0, 3.0, 10.0, 0.0],
        })
        result = compare_hedge_policies(
            chain, pd.DataFrame(), greeks,
            delta_threshold=5.0, underlying_spread=2.0,
        )
        threshold_row = result[result["policy"] == "threshold"].iloc[0]
        # Hedging removes extreme P&L values → variance should drop
        assert threshold_row["variance_reduced"] > 0


class TestPeriodicHedge:
    def test_hedges_every_n_ticks(self):
        # 5 timestamps → 4 periods, hedge every 2 ticks → hedge at indices 0, 2
        chain = pd.DataFrame({
            "timestamp": [1, 2, 3, 4, 5],
            "underlying_mid": [100.0, 101.0, 102.0, 101.0, 100.0],
        })
        greeks = pd.DataFrame({
            "timestamp": [1, 2, 3, 4, 5],
            "delta": [10.0, 10.0, 10.0, 10.0, 10.0],
        })
        result = compare_hedge_policies(
            chain, pd.DataFrame(), greeks,
            hedge_period=2, underlying_spread=2.0,
        )
        row = result[result["policy"] == "periodic"].iloc[0]
        assert row["total_hedge_trades"] == 2
        # Periods 0 and 2 hedged → cost = 2 * 10 * 2 / 2 = 20
        assert row["total_spread_paid"] == 20.0
        # Unhedged periods 1 and 3:
        #   P&L = 10*(102-101) + 10*(100-101) = 10 - 10 = 0
        # Net = 0 - 20 = -20
        assert row["net_pnl"] == -20.0


class TestFullHedge:
    def test_full_hedge_eliminates_delta_pnl(self):
        chain = pd.DataFrame({
            "timestamp": [1, 2, 3, 4],
            "underlying_mid": [100.0, 101.0, 102.0, 103.0],
        })
        greeks = pd.DataFrame({
            "timestamp": [1, 2, 3, 4],
            "delta": [10.0, 10.0, 10.0, 0.0],
        })
        result = compare_hedge_policies(
            chain, pd.DataFrame(), greeks,
            underlying_spread=2.0,
        )
        row = result[result["policy"] == "full"].iloc[0]
        # 3 periods, hedge at every one
        assert row["total_hedge_trades"] == 3
        # cost = 3 * 10 * 2 / 2 = 30
        assert row["total_spread_paid"] == 30.0
        # All delta P&L eliminated → net = 0 - 30 = -30
        assert row["net_pnl"] == -30.0

    def test_full_hedge_zero_variance(self):
        # When every tick is hedged, all delta P&L is zero → variance_reduced = var(unhedged)
        chain = pd.DataFrame({
            "timestamp": [1, 2, 3, 4],
            "underlying_mid": [100.0, 101.0, 102.0, 103.0],
        })
        greeks = pd.DataFrame({
            "timestamp": [1, 2, 3, 4],
            "delta": [10.0, 10.0, 10.0, 0.0],
        })
        result = compare_hedge_policies(
            chain, pd.DataFrame(), greeks,
            underlying_spread=2.0,
        )
        full_row = result[result["policy"] == "full"].iloc[0]
        unhedged_row = result[result["policy"] == "unhedged"].iloc[0]
        assert full_row["variance_reduced"] == unhedged_row["variance_reduced"]


class TestPerStrikeGreeks:
    def test_aggregates_per_strike_greeks_by_timestamp(self):
        # greeks_df with multiple strikes per timestamp
        chain = pd.DataFrame({
            "timestamp": [1, 2],
            "underlying_mid": [100.0, 101.0],
        })
        greeks = pd.DataFrame({
            "timestamp": [1, 1, 2, 2],
            "strike": [100, 105, 100, 105],
            "side": ["C", "P", "C", "P"],
            "delta": [5.0, 5.0, 3.0, 2.0],
        })
        result = compare_hedge_policies(
            chain, pd.DataFrame(), greeks,
            delta_threshold=5.0, underlying_spread=2.0,
        )
        unhedged = result[result["policy"] == "unhedged"].iloc[0]
        # Portfolio delta at t=1 = 10, at t=2 = 5
        # Unhedged P&L = 10 * (101-100) = 10
        assert unhedged["net_pnl"] == 10.0

        threshold = result[result["policy"] == "threshold"].iloc[0]
        # |10| > 5 → hedge at t=1, cost = 10 * 1 = 10
        # |5| ≤ 5 → no hedge at t=2
        # Net = 5*(101-100) - 10 = 5 - 10 = -5 ... wait
        # Actually: hedge at period 0 (t=1→2), effective delta = 0 for period 0
        # No hedge at period 1 because there's no next price after t=2
        # So hedged P&L = 0, cost = 10, net = -10
        assert threshold["net_pnl"] == -10.0
