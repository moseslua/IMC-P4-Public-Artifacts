"""Unit tests for fill models."""

import pytest

from src.core.models import Order, OrderDepth, Trade
from src.backtester.fill_models import (
    AcceleratedFill,
    InterceptFill,
)
from src.backtester.archive.prob_queue_fill import (
    ProbQueueFill,
    PowerProbFunc,
    QueuePosition,
)


def _make_depth(bids: dict[int, int], asks: dict[int, int]) -> OrderDepth:
    """Helper: asks should have negative volumes (IMC convention)."""
    return OrderDepth(buy_orders=bids, sell_orders={p: -abs(v) for p, v in asks.items()})


class TestPowerProbFunc:
    def test_front_zero_returns_one(self):
        pf = PowerProbFunc(3.0)
        assert pf.prob(0.0, 100.0) == 1.0

    def test_back_zero_returns_zero(self):
        pf = PowerProbFunc(3.0)
        assert pf.prob(100.0, 0.0) == 0.0

    def test_equal_front_back(self):
        pf = PowerProbFunc(3.0)
        assert abs(pf.prob(100.0, 100.0) - 0.5) < 0.001

    def test_higher_power_more_conservative(self):
        """Higher n → lower prob when back > front (more conservative)."""
        p2 = PowerProbFunc(2.0)
        p5 = PowerProbFunc(5.0)
        # When back is smaller than front, higher power should give lower prob
        prob_n2 = p2.prob(200.0, 100.0)
        prob_n5 = p5.prob(200.0, 100.0)
        assert prob_n5 < prob_n2


class TestQueuePosition:
    def test_advance(self):
        qp = QueuePosition(100.0)
        qp.advance(50.0, 0.5)  # 50% behind, so (1-0.5)*50 = 25 advance
        assert abs(qp.front_q_qty - 75.0) < 0.01

    def test_consume(self):
        qp = QueuePosition(100.0)
        qp.consume(60.0)
        assert abs(qp.front_q_qty - 40.0) < 0.01

    def test_fill_on_exhaustion(self):
        qp = QueuePosition(10.0)
        qp.consume(15.0)
        assert qp.is_filled
        assert abs(qp.fill_qty - 5.0) < 0.01

    def test_no_fill_when_positive(self):
        qp = QueuePosition(100.0)
        qp.consume(50.0)
        assert not qp.is_filled

    def test_advance_clamps_to_zero(self):
        qp = QueuePosition(5.0)
        qp.advance(100.0, 0.0)  # All cancels ahead → advance by 100
        assert qp.front_q_qty == 0.0


class TestAcceleratedFill:
    def test_aggressive_buy_fills_at_ask(self):
        model = AcceleratedFill()
        od = _make_depth({9998: 100}, {10002: 50})
        orders = {"X": [Order("X", 10002, 5)]}  # buy at ask
        fills, pos = model.on_timestep(orders, {"X": od}, {"X": []}, {"X": 0}, {"X": 50})
        assert len(fills) == 1
        assert fills[0].price == 10002  # filled at ask
        assert fills[0].side == "BUY"
        assert fills[0].quantity == 5

    def test_aggressive_sell_fills_at_bid(self):
        model = AcceleratedFill()
        od = _make_depth({9998: 100}, {10002: 50})
        orders = {"X": [Order("X", 9998, -5)]}  # sell at bid
        fills, pos = model.on_timestep(orders, {"X": od}, {"X": []}, {"X": 5}, {"X": 50})
        assert len(fills) == 1
        assert fills[0].price == 9998
        assert fills[0].side == "SELL"

    def test_passive_no_fill_at_equality(self):
        model = AcceleratedFill()
        od = _make_depth({9998: 100}, {10002: 50})
        # Buy at 9997 — below best bid, definitely passive and no crossing
        orders = {"X": [Order("X", 9997, 5)]}
        fills, pos = model.on_timestep(orders, {"X": od}, {"X": []}, {"X": 0}, {"X": 50})
        assert len(fills) == 0

    def test_passive_fill_on_strict_cross(self):
        model = AcceleratedFill()
        # Best ask at 9995 — below our buy at 9998 → strict crossing
        od = _make_depth({9990: 100}, {9995: 50})
        orders = {"X": [Order("X", 9998, 5)]}
        fills, pos = model.on_timestep(orders, {"X": od}, {"X": []}, {"X": 0}, {"X": 50})
        assert len(fills) == 1
        assert fills[0].price == 9995  # aggressive: we cross, fill at ask

    def test_trade_based_crossing(self):
        model = AcceleratedFill()
        od = _make_depth({9998: 100}, {10002: 50})
        # Sell trade at 9996 < our buy at 9998 → crossing
        trades = [Trade(symbol="X", price=9996, quantity=10, buyer="BOT1", seller="BOT2")]
        orders = {"X": [Order("X", 9998, 5)]}
        fills, pos = model.on_timestep(orders, {"X": od}, {"X": trades}, {"X": 0}, {"X": 50})
        assert len(fills) == 1
        assert fills[0].price == 9998  # passive fill at our price

    def test_position_limit_breach_cancels_buys(self):
        model = AcceleratedFill()
        od = _make_depth({9998: 100}, {10002: 50})
        # Buy-only order that breaches limit
        orders = {"X": [Order("X", 10002, 5)]}
        fills, pos = model.on_timestep(orders, {"X": od}, {"X": []}, {"X": 48}, {"X": 50})
        # 48 + 5 = 53 > 50 → buys cancelled
        assert len(fills) == 0

    def test_per_side_limits_keep_valid_side(self):
        """Buys breach but sells should be kept (per-side checking)."""
        model = AcceleratedFill()
        od = _make_depth({9998: 100}, {10002: 50})
        # Buy breaches (48+5=53>50), but sell is fine (48-5=43>-50)
        orders = {"X": [Order("X", 10002, 5), Order("X", 9998, -5)]}
        fills, pos = model.on_timestep(orders, {"X": od}, {"X": []}, {"X": 48}, {"X": 50})
        # Sells kept, buys removed → sell fills at bid
        assert len(fills) == 1
        assert fills[0].side == "SELL"

    def test_per_side_limits_neither_breach(self):
        model = AcceleratedFill()
        od = _make_depth({9998: 100}, {10002: 50})
        orders = {"X": [Order("X", 10002, 5), Order("X", 9998, -5)]}
        fills, pos = model.on_timestep(orders, {"X": od}, {"X": []}, {"X": 20}, {"X": 50})
        assert len(fills) == 2


class TestProbQueueFill:
    def test_aggressive_bypasses_queue(self):
        model = ProbQueueFill(power=3.0)
        od = _make_depth({9998: 100}, {10002: 50})
        orders = {"X": [Order("X", 10002, 5)]}
        fills, pos = model.on_timestep(orders, {"X": od}, {"X": []}, {"X": 0}, {"X": 50})
        assert len(fills) == 1
        assert fills[0].price == 10002

    def test_passive_no_fill_without_trades(self):
        model = ProbQueueFill(power=3.0)
        od = _make_depth({9998: 200}, {10002: 200})
        orders = {"X": [Order("X", 9998, 5)]}  # join bid queue
        fills, pos = model.on_timestep(orders, {"X": od}, {"X": []}, {"X": 0}, {"X": 50})
        # No trades at 9998, no depth decrease → no fill
        assert len(fills) == 0

    def test_fill_when_trades_exhaust_queue(self):
        model = ProbQueueFill(power=3.0)
        # Small queue at our price
        od = _make_depth({9998: 5}, {10002: 200})
        # Big trade at our price exhausts the queue
        trades = [Trade(symbol="X", price=9998, quantity=10, buyer="BOT1", seller="BOT2")]
        orders = {"X": [Order("X", 9998, 3)]}
        fills, pos = model.on_timestep(orders, {"X": od}, {"X": trades}, {"X": 0}, {"X": 50})
        # front_q_qty starts at 5, trade of 10 → front = 5-10 = -5, fill_qty = 5 → capped at order qty 3
        assert len(fills) == 1
        assert fills[0].quantity == 3


class TestInterceptFill:
    """Tests for the Prosperity-accurate InterceptFill model."""

    # --- Aggressive fills (3.1) ---

    def test_aggressive_buy_fills_at_ask(self):
        model = InterceptFill()
        od = _make_depth({9992: 15}, {10008: 12})
        orders = {"EMERALDS": [Order("EMERALDS", 10008, 5)]}
        fills, pos = model.on_timestep(
            orders, {"EMERALDS": od}, {"EMERALDS": []}, {"EMERALDS": 0}, {"EMERALDS": 50},
        )
        assert len(fills) == 1
        assert fills[0].price == 10008
        assert fills[0].quantity == 5
        assert fills[0].side == "BUY"
        assert pos["EMERALDS"] == 5

    def test_aggressive_buy_capped_by_depth(self):
        model = InterceptFill()
        od = _make_depth({9992: 15}, {10008: 3})
        orders = {"EMERALDS": [Order("EMERALDS", 10008, 10)]}
        fills, pos = model.on_timestep(
            orders, {"EMERALDS": od}, {"EMERALDS": []}, {"EMERALDS": 0}, {"EMERALDS": 50},
        )
        assert fills[0].quantity == 3

    def test_aggressive_sell_fills_at_bid(self):
        model = InterceptFill()
        od = _make_depth({9992: 15}, {10008: 12})
        orders = {"EMERALDS": [Order("EMERALDS", 9992, -5)]}
        fills, pos = model.on_timestep(
            orders, {"EMERALDS": od}, {"EMERALDS": []}, {"EMERALDS": 5}, {"EMERALDS": 50},
        )
        assert len(fills) == 1
        assert fills[0].price == 9992
        assert fills[0].side == "SELL"
        assert pos["EMERALDS"] == 0

    def test_no_fill_when_no_depth(self):
        model = InterceptFill()
        od = OrderDepth()
        orders = {"EMERALDS": [Order("EMERALDS", 10008, 5)]}
        fills, pos = model.on_timestep(
            orders, {"EMERALDS": od}, {"EMERALDS": []}, {"EMERALDS": 0}, {"EMERALDS": 50},
        )
        assert len(fills) == 0

    # --- Passive fills (3.2) ---

    def test_passive_buy_intercepts_sell_flow(self):
        """Bot sell at 9992 should be intercepted by our bid at 9993."""
        model = InterceptFill()
        od = _make_depth({9992: 15}, {10008: 12})
        # Bot aggressive sell at 9992 (sell-side: has seller, empty buyer)
        trades = [Trade(symbol="EMERALDS", price=9992, quantity=6, buyer="", seller="BOT1")]
        orders = {"EMERALDS": [Order("EMERALDS", 9993, 15)]}
        fills, pos = model.on_timestep(
            orders, {"EMERALDS": od}, {"EMERALDS": trades}, {"EMERALDS": 0}, {"EMERALDS": 50},
        )
        assert len(fills) == 1
        assert fills[0].price == 9993
        assert fills[0].quantity == 6
        assert fills[0].side == "BUY"
        assert fills[0].fill_source == "market_trade"

    def test_passive_sell_intercepts_buy_flow(self):
        """Bot buy at 10008 should be intercepted by our ask at 10007."""
        model = InterceptFill()
        od = _make_depth({9992: 15}, {10008: 12})
        trades = [Trade(symbol="EMERALDS", price=10008, quantity=8, buyer="BOT1", seller="")]
        orders = {"EMERALDS": [Order("EMERALDS", 10007, -15)]}
        fills, pos = model.on_timestep(
            orders, {"EMERALDS": od}, {"EMERALDS": trades}, {"EMERALDS": 0}, {"EMERALDS": 50},
        )
        assert len(fills) == 1
        assert fills[0].price == 10007
        assert fills[0].quantity == 8
        assert fills[0].side == "SELL"

    def test_passive_no_fill_without_flow(self):
        model = InterceptFill()
        od = _make_depth({9992: 15}, {10008: 12})
        orders = {"EMERALDS": [Order("EMERALDS", 9993, 15)]}
        fills, pos = model.on_timestep(
            orders, {"EMERALDS": od}, {"EMERALDS": []}, {"EMERALDS": 0}, {"EMERALDS": 50},
        )
        assert len(fills) == 0

    def test_passive_multiple_trades_sum(self):
        """Only bot-bot trades that are rationally aggressable against the book
        snapshot are interceptable. Trade at 9992 (best bid) counts;
        trade at 9990 is strictly below best bid → step-3 under a different
        book state → filtered as non-interceptable."""
        model = InterceptFill()
        od = _make_depth({9992: 15}, {10008: 12})
        trades = [
            Trade(symbol="EMERALDS", price=9992, quantity=4, buyer="", seller="BOT1"),
            Trade(symbol="EMERALDS", price=9990, quantity=3, buyer="", seller="BOT2"),
        ]
        orders = {"EMERALDS": [Order("EMERALDS", 9993, 15)]}
        fills, pos = model.on_timestep(
            orders, {"EMERALDS": od}, {"EMERALDS": trades}, {"EMERALDS": 0}, {"EMERALDS": 50},
        )
        total_filled = sum(f.quantity for f in fills)
        assert total_filled == 4  # only 9992 trade; 9990 filtered as non-interceptable

    def test_passive_side_inference_from_mid(self):
        """Empty buyer/seller — infer side from price vs mid."""
        model = InterceptFill()
        od = _make_depth({9992: 15}, {10008: 12})  # mid = 10000
        # Trade at 9992 (below mid) → sell-side
        trades = [Trade(symbol="EMERALDS", price=9992, quantity=5, buyer="", seller="")]
        orders = {"EMERALDS": [Order("EMERALDS", 9993, 15)]}
        fills, pos = model.on_timestep(
            orders, {"EMERALDS": od}, {"EMERALDS": trades}, {"EMERALDS": 0}, {"EMERALDS": 50},
        )
        assert len(fills) == 1
        assert fills[0].quantity == 5

    def test_passive_flow_above_our_price_not_intercepted(self):
        """Bot sell at 9994 should NOT be intercepted by bid at 9993."""
        model = InterceptFill()
        od = _make_depth({9992: 15}, {10008: 12})
        trades = [Trade(symbol="EMERALDS", price=9994, quantity=5, buyer="", seller="BOT1")]
        orders = {"EMERALDS": [Order("EMERALDS", 9993, 15)]}
        fills, pos = model.on_timestep(
            orders, {"EMERALDS": od}, {"EMERALDS": trades}, {"EMERALDS": 0}, {"EMERALDS": 50},
        )
        assert len(fills) == 0

    # --- Position limits (3.3) ---

    def test_position_limit_cancels_orders(self):
        model = InterceptFill()
        od = _make_depth({9992: 15}, {10008: 12})
        orders = {"EMERALDS": [Order("EMERALDS", 10008, 5)]}
        fills, pos = model.on_timestep(
            orders, {"EMERALDS": od}, {"EMERALDS": []}, {"EMERALDS": 48}, {"EMERALDS": 50},
        )
        # 48 + 5 = 53 > 50 → cancelled
        assert len(fills) == 0

    def test_per_side_limits_keeps_sells(self):
        """Buys breach limit but sells should still fill."""
        model = InterceptFill()
        od = _make_depth({9992: 15}, {10008: 12})
        # pos=48, buy=5 breaches (53>50), sell=15 is fine
        orders = {"EMERALDS": [Order("EMERALDS", 10008, 5), Order("EMERALDS", 9992, -5)]}
        fills, pos = model.on_timestep(
            orders, {"EMERALDS": od}, {"EMERALDS": []}, {"EMERALDS": 48}, {"EMERALDS": 50},
        )
        assert len(fills) == 1
        assert fills[0].side == "SELL"

    def test_skips_own_trades_in_flow(self):
        """SUBMISSION trades in market_trades should not count as flow."""
        model = InterceptFill()
        od = _make_depth({9992: 15}, {10008: 12})
        trades = [Trade(symbol="EMERALDS", price=9992, quantity=6, buyer="SUBMISSION", seller="")]
        orders = {"EMERALDS": [Order("EMERALDS", 9993, 15)]}
        fills, pos = model.on_timestep(
            orders, {"EMERALDS": od}, {"EMERALDS": trades}, {"EMERALDS": 0}, {"EMERALDS": 50},
        )
        assert len(fills) == 0

    # --- Multi-level book walking (2.4) ---

    def test_aggressive_buy_walks_two_ask_levels(self):
        """Buy at 10010 should fill through ask@10008 and ask@10010."""
        model = InterceptFill()
        od = _make_depth({9992: 15}, {10008: 12, 10010: 15})
        orders = {"EMERALDS": [Order("EMERALDS", 10010, 20)]}
        fills, pos = model.on_timestep(
            orders, {"EMERALDS": od}, {"EMERALDS": []}, {"EMERALDS": 0}, {"EMERALDS": 50},
        )
        assert len(fills) == 2
        assert fills[0].price == 10008
        assert fills[0].quantity == 12
        assert fills[1].price == 10010
        assert fills[1].quantity == 8  # 20 - 12
        assert pos["EMERALDS"] == 20

    def test_aggressive_sell_walks_two_bid_levels(self):
        """Sell at 9990 should fill through bid@9992 and bid@9990."""
        model = InterceptFill()
        od = _make_depth({9992: 10, 9990: 20}, {10008: 15})
        orders = {"EMERALDS": [Order("EMERALDS", 9990, -25)]}
        fills, pos = model.on_timestep(
            orders, {"EMERALDS": od}, {"EMERALDS": []}, {"EMERALDS": 25}, {"EMERALDS": 50},
        )
        assert len(fills) == 2
        assert fills[0].price == 9992  # best bid first
        assert fills[0].quantity == 10
        assert fills[1].price == 9990
        assert fills[1].quantity == 15  # 25 - 10

    def test_aggressive_partial_fill_limited_by_depth(self):
        """Buy more than available depth → partial fill across levels."""
        model = InterceptFill()
        od = _make_depth({9992: 15}, {10008: 5, 10010: 3})
        orders = {"EMERALDS": [Order("EMERALDS", 10010, 20)]}
        fills, pos = model.on_timestep(
            orders, {"EMERALDS": od}, {"EMERALDS": []}, {"EMERALDS": 0}, {"EMERALDS": 50},
        )
        total_filled = sum(f.quantity for f in fills)
        assert total_filled == 8  # 5 + 3

    def test_depth_consumption_across_orders(self):
        """Two aggressive buy orders share the same depth level."""
        model = InterceptFill()
        od = _make_depth({9992: 15}, {10008: 10})
        orders = {"EMERALDS": [Order("EMERALDS", 10008, 7), Order("EMERALDS", 10008, 7)]}
        fills, pos = model.on_timestep(
            orders, {"EMERALDS": od}, {"EMERALDS": []}, {"EMERALDS": 0}, {"EMERALDS": 50},
        )
        total_filled = sum(f.quantity for f in fills)
        assert total_filled == 10  # depth is 10, two orders of 7 can't both fully fill

    # --- Trade consumption (3.2) ---

    def test_trade_consumption_two_passive_orders(self):
        """Two passive buy orders: queue-aware semantics.

        Book: bid 9992@15, ask 10008@12. Aggressive sell 6@9992.
        Orders: BUY 5@9993 (inside spread, no queue), BUY 5@9992 (at bid, 15 queued ahead).
        The aggressive seller would hit our 9993 first (best price) — we get 5.
        The remaining 1 unit is absorbed by the 15-unit queue at 9992 — we get 0 at 9992.
        """
        model = InterceptFill()
        od = _make_depth({9992: 15}, {10008: 12})
        trades = [Trade(symbol="EMERALDS", price=9992, quantity=6, buyer="", seller="BOT1")]
        orders = {"EMERALDS": [Order("EMERALDS", 9993, 5), Order("EMERALDS", 9992, 5)]}
        fills, pos = model.on_timestep(
            orders, {"EMERALDS": od}, {"EMERALDS": trades}, {"EMERALDS": 0}, {"EMERALDS": 50},
        )
        assert len(fills) == 1
        assert fills[0].price == 9993 and fills[0].quantity == 5

    def test_trade_consumption_single_order_full(self):
        """Single passive order gets the full trade qty."""
        model = InterceptFill()
        od = _make_depth({9992: 15}, {10008: 12})
        trades = [Trade(symbol="EMERALDS", price=9992, quantity=6, buyer="", seller="BOT1")]
        orders = {"EMERALDS": [Order("EMERALDS", 9993, 15)]}
        fills, pos = model.on_timestep(
            orders, {"EMERALDS": od}, {"EMERALDS": trades}, {"EMERALDS": 0}, {"EMERALDS": 50},
        )
        assert len(fills) == 1
        assert fills[0].quantity == 6


class TestInterceptFillQueue:
    """Queue-awareness: existing book depth at our price drains aggressive
    flow first; only the excess is available for our passive interception."""

    def test_full_consumption_by_existing_queue(self):
        """Passive BUY at bid with 10 units resting; 6 units aggressive sell — no fill for us."""
        model = InterceptFill()
        od = _make_depth({9999: 10}, {10017: 10})
        trades = [Trade(symbol="OSMIUM", price=9999, quantity=6, buyer="", seller="BOT1")]
        orders = {"OSMIUM": [Order("OSMIUM", 9999, 10)]}
        fills, pos = model.on_timestep(
            orders, {"OSMIUM": od}, {"OSMIUM": trades}, {"OSMIUM": 0}, {"OSMIUM": 80},
        )
        assert fills == []
        assert pos["OSMIUM"] == 0

    def test_excess_overflows_to_our_order(self):
        """Bid queue = 4; aggressive sell 9 units → we intercept 9-4 = 5."""
        model = InterceptFill()
        od = _make_depth({9999: 4}, {10017: 10})
        trades = [Trade(symbol="OSMIUM", price=9999, quantity=9, buyer="", seller="BOT1")]
        orders = {"OSMIUM": [Order("OSMIUM", 9999, 10)]}
        fills, pos = model.on_timestep(
            orders, {"OSMIUM": od}, {"OSMIUM": trades}, {"OSMIUM": 0}, {"OSMIUM": 80},
        )
        assert len(fills) == 1
        assert fills[0].side == "BUY"
        assert fills[0].quantity == 5
        assert fills[0].price == 9999
        assert pos["OSMIUM"] == 5

    def test_inside_spread_no_queue_full_fill(self):
        """Order at 10003 strictly inside spread (no existing depth at 10003) — full intercept."""
        model = InterceptFill()
        od = _make_depth({9999: 10}, {10017: 10})
        trades = [Trade(symbol="OSMIUM", price=10003, quantity=5, buyer="", seller="BOT1")]
        orders = {"OSMIUM": [Order("OSMIUM", 10003, 5)]}
        fills, pos = model.on_timestep(
            orders, {"OSMIUM": od}, {"OSMIUM": trades}, {"OSMIUM": 0}, {"OSMIUM": 80},
        )
        assert len(fills) == 1
        assert fills[0].quantity == 5
        assert fills[0].price == 10003

    def test_aggressive_order_unchanged(self):
        """Aggressive order uses book-walk branch; queue-awareness does not apply."""
        model = InterceptFill()
        od = _make_depth({9999: 10}, {10016: 12})
        trades = []
        orders = {"OSMIUM": [Order("OSMIUM", 10020, 12)]}  # crosses ask at 10016
        fills, pos = model.on_timestep(
            orders, {"OSMIUM": od}, {"OSMIUM": trades}, {"OSMIUM": 0}, {"OSMIUM": 80},
        )
        assert len(fills) == 1
        assert fills[0].quantity == 12
        assert fills[0].price == 10016  # fills at ask price
        assert pos["OSMIUM"] == 12

    def test_multi_order_same_price_shares_allowance_in_submit_order(self):
        """Two BUY orders at 9999 qty 5 each; queue=2, aggressive sell 8 units.
        Available after queue drain = 8 - 2 = 6. First order takes 5, second takes 1."""
        model = InterceptFill()
        od = _make_depth({9999: 2}, {10017: 10})
        trades = [Trade(symbol="OSMIUM", price=9999, quantity=8, buyer="", seller="BOT1")]
        orders = {"OSMIUM": [Order("OSMIUM", 9999, 5), Order("OSMIUM", 9999, 5)]}
        fills, pos = model.on_timestep(
            orders, {"OSMIUM": od}, {"OSMIUM": trades}, {"OSMIUM": 0}, {"OSMIUM": 80},
        )
        # Expect 2 fills totalling 6
        assert sum(f.quantity for f in fills) == 6
        assert fills[0].quantity == 5
        assert fills[1].quantity == 1
        assert pos["OSMIUM"] == 6

    def test_passive_sell_symmetric_behavior(self):
        """Passive SELL at ask with 8 units resting; 5 units aggressive buy — no fill."""
        model = InterceptFill()
        od = _make_depth({9999: 10}, {10017: 8})
        trades = [Trade(symbol="OSMIUM", price=10017, quantity=5, buyer="BOT1", seller="")]
        orders = {"OSMIUM": [Order("OSMIUM", 10017, -10)]}
        fills, pos = model.on_timestep(
            orders, {"OSMIUM": od}, {"OSMIUM": trades}, {"OSMIUM": 0}, {"OSMIUM": 80},
        )
        assert fills == []
        assert pos["OSMIUM"] == 0

    def test_passive_sell_overflow_to_our_order(self):
        """Ask queue=3, aggressive buy 7 → we intercept 7-3 = 4."""
        model = InterceptFill()
        od = _make_depth({9999: 10}, {10017: 3})
        trades = [Trade(symbol="OSMIUM", price=10017, quantity=7, buyer="BOT1", seller="")]
        orders = {"OSMIUM": [Order("OSMIUM", 10017, -10)]}
        fills, pos = model.on_timestep(
            orders, {"OSMIUM": od}, {"OSMIUM": trades}, {"OSMIUM": 0}, {"OSMIUM": 80},
        )
        assert len(fills) == 1
        assert fills[0].side == "SELL"
        assert fills[0].quantity == 4
        assert fills[0].price == 10017
        assert pos["OSMIUM"] == -4
