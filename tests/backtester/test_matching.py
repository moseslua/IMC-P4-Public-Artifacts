"""Unit tests for order matching and position limits."""

import pytest

from src.core.models import Order, OrderDepth, Trade
from src.backtester.matching import (
    check_position_limits,
    match_depth_orders,
    match_market_trades,
    process_orders,
)


# ---------------------------------------------------------------------------
# Depth matching
# ---------------------------------------------------------------------------

class TestMatchDepthOrders:
    def test_buy_crosses_one_ask(self):
        od = OrderDepth(sell_orders={10008: -11})
        orders = [Order("E", 10008, 5)]
        fills, remaining = match_depth_orders(orders, od, "E")
        assert len(fills) == 1
        assert fills[0].price == 10008
        assert fills[0].quantity == 5
        assert fills[0].side == "BUY"
        assert fills[0].fill_source == "depth"

    def test_buy_crosses_multiple_levels(self):
        od = OrderDepth(sell_orders={10008: -11, 10010: -25})
        orders = [Order("E", 10010, 20)]
        fills, remaining = match_depth_orders(orders, od, "E")
        total_filled = sum(f.quantity for f in fills)
        assert total_filled == 20
        # Should fill cheapest first
        assert fills[0].price == 10008
        assert fills[0].quantity == 11
        assert fills[1].price == 10010
        assert fills[1].quantity == 9

    def test_buy_no_cross(self):
        od = OrderDepth(sell_orders={10008: -11})
        orders = [Order("E", 9990, 5)]
        fills, remaining = match_depth_orders(orders, od, "E")
        assert len(fills) == 0

    def test_sell_crosses_bid(self):
        od = OrderDepth(buy_orders={9992: 11})
        orders = [Order("E", 9992, -5)]
        fills, remaining = match_depth_orders(orders, od, "E")
        assert len(fills) == 1
        assert fills[0].price == 9992
        assert fills[0].quantity == 5
        assert fills[0].side == "SELL"

    def test_sell_no_cross(self):
        od = OrderDepth(buy_orders={9992: 11})
        orders = [Order("E", 10008, -5)]
        fills, remaining = match_depth_orders(orders, od, "E")
        assert len(fills) == 0

    def test_partial_fill(self):
        od = OrderDepth(sell_orders={10008: -3})
        orders = [Order("E", 10008, 10)]
        fills, remaining = match_depth_orders(orders, od, "E")
        assert fills[0].quantity == 3
        assert remaining[0] == 7


# ---------------------------------------------------------------------------
# Market trade matching
# ---------------------------------------------------------------------------

class TestMatchMarketTrades:
    def test_mode_none(self):
        orders = [Order("E", 10008, 5)]
        trades = [Trade("E", 10008, 5)]
        fills = match_market_trades(
            orders, {0: 5}, trades, "none", "yours", "E"
        )
        assert len(fills) == 0

    def test_mode_all(self):
        orders = [Order("E", 10005, 5)]
        trades = [Trade("E", 10003, 10)]
        fills = match_market_trades(
            orders, {0: 5}, trades, "all", "yours", "E"
        )
        assert len(fills) == 1
        assert fills[0].quantity == 5
        assert fills[0].price == 10005  # fill at order price

    def test_mode_worse_buy(self):
        orders = [Order("E", 10008, 5)]
        # Trade at 10010 is worse for the seller (higher price = better for us as buyer)
        trades = [Trade("E", 10010, 10)]
        fills = match_market_trades(
            orders, {0: 5}, trades, "worse", "yours", "E"
        )
        assert len(fills) == 1

    def test_mode_worse_buy_rejects_better_trade(self):
        orders = [Order("E", 10008, 5)]
        # Trade at 10005 < order price — not "worse" for seller
        trades = [Trade("E", 10005, 10)]
        fills = match_market_trades(
            orders, {0: 5}, trades, "worse", "yours", "E"
        )
        assert len(fills) == 0

    def test_fill_mode_realistic(self):
        orders = [Order("E", 10008, 5)]
        trades = [Trade("E", 10005, 10)]
        fills = match_market_trades(
            orders, {0: 5}, trades, "all", "realistic", "E"
        )
        assert fills[0].price == 10005  # better price for buyer

    def test_fill_mode_yours(self):
        orders = [Order("E", 10008, 5)]
        trades = [Trade("E", 10005, 10)]
        fills = match_market_trades(
            orders, {0: 5}, trades, "all", "yours", "E"
        )
        assert fills[0].price == 10008


# ---------------------------------------------------------------------------
# Position limits
# ---------------------------------------------------------------------------

class TestPositionLimits:
    def test_within_limit(self):
        orders = {"E": [Order("E", 10000, 30)]}
        result = check_position_limits(orders, {"E": 0}, {"E": 50})
        assert "E" in result

    def test_exceeds_limit_all_cancelled(self):
        orders = {"E": [Order("E", 10000, 25)]}
        result = check_position_limits(orders, {"E": 30}, {"E": 50})
        assert "E" not in result  # 30 + 25 = 55 > 50

    def test_mixed_buy_sell_short_exceeds(self):
        orders = {"E": [Order("E", 10000, 40), Order("E", 9990, -60)]}
        result = check_position_limits(orders, {"E": 0}, {"E": 50})
        # max_long = 40 (OK), max_short = -60 (exceeds -50)
        assert "E" not in result

    def test_no_limit_defined(self):
        orders = {"X": [Order("X", 100, 1000)]}
        result = check_position_limits(orders, {"X": 0}, {})
        assert "X" in result  # No limit = no restriction


# ---------------------------------------------------------------------------
# process_orders integration
# ---------------------------------------------------------------------------

class TestProcessOrders:
    def test_depth_then_market(self):
        orders = {"E": [Order("E", 10008, 20)]}
        od = {"E": OrderDepth(sell_orders={10008: -11})}
        trades = {"E": [Trade("E", 10008, 5)]}
        fills, pos = process_orders(
            orders, od, trades, {"E": 0}, {"E": 50}, "all", "yours"
        )
        # 11 from depth + 5 from market trade = 16
        total = sum(f.quantity for f in fills)
        assert total == 16
        assert pos["E"] == 16
