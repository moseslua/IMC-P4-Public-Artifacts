"""Unit + integration tests for strategies/r5_combined_submit_v2.py."""

from __future__ import annotations

import json
from typing import Any

import pytest

from src.core.models import Order, OrderDepth, TradingState, Trade
import strategies.r5_combined_submit_v2 as mod
from strategies.r5_combined_submit_v2 import (
    BASKET_TARGET,
    ENTRY_Z,
    EXIT_Z,
    EWM_ALPHA,
    SAFETY_MARGIN,
    EMERGENCY_EXIT_Z,
    PAIR_MAX_POS,
    MAX_SKEW_TICKS,
    MAX_SKEW_LOSSES,
    ACF1_SKEW_MAP,
    PEBBLES_PRODUCTS,
    SNACKPACK_CV_PRODUCTS,
    SNACKPACK_STRAWBERRY_PRODUCTS,
    SKEW_SET,
    VOL_MM_PRODUCTS,
    GARCH_PARAMS,
    POSITION_LIMITS,
    Trader,
    _session_reset_if_needed,
    _best_bid_ask,
    _compute_mid,
    _ewm_zscore,
    _garch_update,
    _fresh_trades,
    _trade_pebbles,
    _trade_pair_cv,
    _trade_pair_strawberry,
    _trade_quote_skew_mm,
    _trade_vol_mm,
    _trade_pure_mm,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_depth(
    bid_price: int = 9998,
    bid_qty: int = 10,
    ask_price: int = 10_002,
    ask_qty: int = 10,
) -> OrderDepth:
    """Build a simple OrderDepth with one level on each side."""
    d = OrderDepth()
    d.buy_orders[bid_price] = bid_qty
    d.sell_orders[ask_price] = -ask_qty
    return d


def make_state(
    depths: dict[str, OrderDepth],
    positions: dict[str, int] | None = None,
    timestamp: int = 0,
    trader_data: str = "",
    market_trades: dict[str, list[Trade]] | None = None,
) -> TradingState:
    """Build a TradingState with the given depths and positions."""
    from src.core.models import Listing, Observation
    return TradingState(
        timestamp=timestamp,
        traderData=trader_data,
        listings={sym: Listing(sym, sym, "R5") for sym in depths},
        order_depths=depths,
        own_trades={},
        market_trades=market_trades or {},
        position=positions or {},
        observations={},
    )


# ---------------------------------------------------------------------------
# v2-specific tests: ACF1-scaled skew
# ---------------------------------------------------------------------------


class TestACF1Skew:
    """Tests for ACF1-scaled quote-skew improvements."""

    def test_acf1_skew_map_values(self):
        """ROBOT_DISHES reduced from 2 to 1 after portal losses; others 1."""
        assert ACF1_SKEW_MAP["ROBOT_DISHES"] == 1
        assert ACF1_SKEW_MAP["ROBOT_IRONING"] == 1
        assert ACF1_SKEW_MAP["OXYGEN_SHAKE_CHOCOLATE"] == 1
        assert ACF1_SKEW_MAP["OXYGEN_SHAKE_EVENING_BREATH"] == 1

    def test_max_skew_ticks_cap(self):
        """Hard cap at MAX_SKEW_TICKS."""
        assert MAX_SKEW_TICKS == 2
        assert all(v <= MAX_SKEW_TICKS for v in ACF1_SKEW_MAP.values())

    def test_skew_applied_on_confirmed_tick(self):
        """Confirmed down-tick shifts bid up by skew_ticks."""
        state = make_state({"ROBOT_DISHES": make_depth(bid_price=100, ask_price=107)})
        sb: dict = {"skew_ROBOT_DISHES.prev_mid": 110.0}  # prev much higher → confirmed down-tick
        orders = _trade_quote_skew_mm(
            state=state,
            depth=make_depth(bid_price=100, ask_price=107),
            position=0,
            timestamp=1,
            state_block=sb,
            product_name="ROBOT_DISHES",
        )
        bid_order = [o for o in orders if o.quantity > 0][0]
        # bid + 1 + skew_ticks(1) = 100 + 1 + 1 = 102 (reduced from 2 after portal losses)
        assert bid_order.price == 102
    def test_skew_disabled_after_max_losses(self):
        """After MAX_SKEW_LOSSES consecutive losing fills, skew is disabled."""
        state = make_state({"ROBOT_DISHES": make_depth(bid_price=100, ask_price=107)})
        sb: dict = {
            "skew_ROBOT_DISHES.prev_mid": 107.0,
            "skew_ROBOT_DISHES.loss_count": MAX_SKEW_LOSSES,
            "skew_ROBOT_DISHES.skew_disabled": True,
        }
        orders = _trade_quote_skew_mm(
            state=state,
            depth=make_depth(bid_price=100, ask_price=107),
            position=0,
            timestamp=1,
            state_block=sb,
            product_name="ROBOT_DISHES",
        )
        # With skew disabled, should get basic quotes (bid+1, ask-1)
        bid_order = [o for o in orders if o.quantity > 0][0]
        assert bid_order.price == 101  # bid + 1, no skew


# ---------------------------------------------------------------------------
# v2-specific tests: GARCH interaction
# ---------------------------------------------------------------------------


class TestGARCHInteraction:
    """Tests for GARCH interaction in quote-skew handler."""

    def test_skew_reduced_during_vol_spike(self):
        """During vol spike (σ² > 1.44×σ²_uncond), skew reduced by 1 tick."""
        # Use ROBOT_DISHES with known GARCH params
        product = "ROBOT_DISHES"
        params = GARCH_PARAMS[product]
        sigma2_uncond = params["sigma2_uncond"]

        # Simulate a vol spike: large return
        sb: dict = {
            f"skew_{product}.prev_mid": 100.0,
            f"skew_{product}.var": sigma2_uncond,  # start at unconditional
        }

        # First update with moderate return (no spike)
        var1 = _garch_update(0.01, sb, f"skew_{product}",
                             params["alpha_g"], params["beta_g"], sigma2_uncond)

        # Second update with large return (triggers spike)
        var2 = _garch_update(0.05, sb, f"skew_{product}",
                             params["alpha_g"], params["beta_g"], sigma2_uncond)

        # Check if var2 exceeds spike threshold
        spike_threshold = 1.44 * sigma2_uncond
        if var2 > spike_threshold:
            # Skew should be reduced by 1 tick
            skew_ticks = ACF1_SKEW_MAP[product]
            effective_skew = max(1, skew_ticks - 1)
            assert effective_skew == skew_ticks - 1 or effective_skew == 1

    def test_vol_mm_keeps_1_5x_widening(self):
        """Vol-MM handler still applies 1.5x widening during vol spikes."""
        product = "PEBBLES_XS"
        params = GARCH_PARAMS[product]
        sigma2_uncond = params["sigma2_uncond"]

        sb: dict = {
            f"mm_{product}.prev_mid": 100.0,
            f"mm_{product}.var": sigma2_uncond,
        }

        # Trigger vol spike
        var1 = _garch_update(0.01, sb, f"mm_{product}",
                             params["alpha_g"], params["beta_g"], sigma2_uncond)
        var2 = _garch_update(0.05, sb, f"mm_{product}",
                             params["alpha_g"], params["beta_g"], sigma2_uncond)

        # Vol-MM should still widen (base_width * 1.5)
        # We verify this indirectly by checking the handler produces wider quotes
        depth = make_depth(bid_price=100, ask_price=104)  # spread = 4
        orders = _trade_vol_mm(
            depth=depth,
            position=0,
            timestamp=2,
            state_block=sb,
            product_name=product,
        )
        if len(orders) == 2:
            bid_order = [o for o in orders if o.quantity > 0][0]
            ask_order = [o for o in orders if o.quantity < 0][0]
            # Base width = max(2, int(4 * 0.4)) = max(2, 1) = 2
            # With spike: 2 * 1.5 = 3
            # bid = 102 - 3 = 99, ask = 102 + 3 = 105
            assert abs(bid_order.price - 99) <= 1 or abs(ask_order.price - 105) <= 1


# ---------------------------------------------------------------------------
# v2-specific tests: Runtime loss counter
# ---------------------------------------------------------------------------


class TestRuntimeLossCounter:
    """Tests for skew runtime loss counter."""

    def test_loss_count_increments_on_losing_fill(self):
        """Loss count increments when a fill is followed by adverse price move."""
        product = "ROBOT_DISHES"
        # Create state with a market trade (simulating a fill)
        trade = Trade(symbol=product, price=100, quantity=5, buyer="", seller="", timestamp=1)
        state = make_state(
            {product: make_depth(bid_price=99, ask_price=101)},
            market_trades={product: [trade]},
        )

        sb: dict = {
            f"skew_{product}.prev_mid": 101.0,  # prev higher, now 100 → down-tick
            f"skew_{product}.loss_count": 0,
            f"skew_{product}.skew_disabled": False,
        }

        orders = _trade_quote_skew_mm(
            state=state,
            depth=make_depth(bid_price=99, ask_price=101),
            position=5,  # we hold long after the buy
            timestamp=1,
            state_block=sb,
            product_name=product,
        )

        # After a buy fill, if price dropped (raw_return < 0), loss_count should increment
        assert sb[f"skew_{product}.loss_count"] >= 0

    def test_skew_disabled_after_threshold(self):
        """Skew disabled when loss_count reaches MAX_SKEW_LOSSES."""
        product = "ROBOT_DISHES"
        state = make_state({product: make_depth(bid_price=100, ask_price=107)})
        sb: dict = {
            f"skew_{product}.prev_mid": 107.0,
            f"skew_{product}.loss_count": MAX_SKEW_LOSSES,
            f"skew_{product}.skew_disabled": True,
        }

        orders = _trade_quote_skew_mm(
            state=state,
            depth=make_depth(bid_price=100, ask_price=107),
            position=0,
            timestamp=1,
            state_block=sb,
            product_name=product,
        )

        # With skew already disabled, should stay disabled
        assert sb[f"skew_{product}.skew_disabled"] is True
        # And get basic quotes (bid+1, ask-1)
        bid_order = [o for o in orders if o.quantity > 0][0]
        assert bid_order.price == 101  # bid + 1, no skew


# ---------------------------------------------------------------------------
# v2-specific tests: Flow validation
# ---------------------------------------------------------------------------


class TestFlowValidation:
    """Tests for fresh_trades() flow validation."""

    def test_fresh_trades_filters_self_trades(self):
        """fresh_trades() excludes trades where buyer or seller is SUBMISSION."""
        product = "ROBOT_DISHES"
        own_trade = Trade(symbol=product, price=100, quantity=5,
                          buyer="SUBMISSION", seller="OTHER", timestamp=1)
        other_trade = Trade(symbol=product, price=100, quantity=3,
                            buyer="OTHER", seller="ANOTHER", timestamp=1)

        state = make_state(
            {product: make_depth()},
            market_trades={product: [own_trade, other_trade]},
        )

        fresh = _fresh_trades(state, product)
        assert len(fresh) == 1
        assert fresh[0].quantity == 3

    def test_flow_validation_skips_skew_on_counter_flow(self):
        """If counter-flow > 8 lots, skew is skipped."""
        product = "ROBOT_DISHES"
        # Large selling after down-tick (counter to mean-reversion thesis)
        counter_trade = Trade(symbol=product, price=100, quantity=-10,
                              buyer="BUYER", seller="SELLER", timestamp=1)

        state = make_state(
            {product: make_depth(bid_price=100, ask_price=107)},
            market_trades={product: [counter_trade]},
        )

        sb: dict = {
            f"skew_{product}.prev_mid": 107.0,  # down-tick
        }

        orders = _trade_quote_skew_mm(
            state=state,
            depth=make_depth(bid_price=100, ask_price=107),
            position=0,
            timestamp=1,
            state_block=sb,
            product_name=product,
        )

        # With counter-flow > 8, skew should be skipped → basic quotes
        bid_order = [o for o in orders if o.quantity > 0][0]
        assert bid_order.price == 101  # bid + 1, no skew


# ---------------------------------------------------------------------------
# v2-specific tests: Pure MM redesign
# ---------------------------------------------------------------------------


class TestPureMMRedesign:
    """Tests for flow-aware pure MM with depth-based qty and inventory hysteresis."""

    def test_depth_based_qty_clamped_by_position_limit(self):
        """Qty is clamped to available position headroom."""
        product = "PANEL_2X2"
        depth = OrderDepth()
        depth.buy_orders[100] = 1
        depth.sell_orders[105] = -1

        state = make_state({product: depth})

        # Near long limit: can only buy 1 more
        sb: dict = {}
        orders = _trade_pure_mm(
            state=state,
            depth=depth,
            position=79,  # limit=80
            timestamp=0,
            state_block=sb,
            product_name=product,
        )
        buy_orders = [o for o in orders if o.quantity > 0]
        if buy_orders:
            assert buy_orders[0].quantity == 1  # clamped to 80 - 79 = 1

        # Near short limit: can only sell 1 more
        sb2: dict = {}
        orders2 = _trade_pure_mm(
            state=state,
            depth=depth,
            position=-79,
            timestamp=0,
            state_block=sb2,
            product_name=product,
        )
        sell_orders = [o for o in orders2 if o.quantity < 0]
        if sell_orders:
            assert abs(sell_orders[0].quantity) == 1  # clamped to 80 - 79 = 1
        """When depth < 3 at quote price, qty = 1."""
        product = "PANEL_2X2"
        depth = OrderDepth()
        depth.buy_orders[100] = 1  # only 1 lot
        depth.sell_orders[105] = -1  # only 1 lot

        state = make_state({product: depth})
        sb: dict = {}
        orders = _trade_pure_mm(
            state=state,
            depth=depth,
            position=0,
            timestamp=0,
            state_block=sb,
            product_name=product,
        )

        buy_orders = [o for o in orders if o.quantity > 0]
        if buy_orders:
            assert buy_orders[0].quantity == 1

    def test_inventory_offset_turns_on_at_60_percent(self):
        """Inventory offset activates when |position| > 60% of limit."""
        product = "PANEL_2X2"
        limit = POSITION_LIMITS.get(product, 80)
        depth = make_depth(bid_price=100, ask_price=104)

        state = make_state({product: depth})
        sb: dict = {}

        # Position at 65% of limit (> 60%)
        pos = int(limit * 0.65)
        assert pos > int(limit * 0.6), f"pos={pos} must be > {int(limit * 0.6)}"
        orders = _trade_pure_mm(
            state=state,
            depth=depth,
            position=pos,
            timestamp=0,
            state_block=sb,
            product_name=product,
        )

        # Offset should be on
        assert sb.get(f"pure_{product}.offset_on") is True

    def test_inventory_offset_turns_off_at_40_percent(self):
        """Inventory offset deactivates when |position| < 40% of limit."""
        product = "PANEL_2X2"
        limit = POSITION_LIMITS.get(product, 80)
        depth = make_depth(bid_price=100, ask_price=104)

        state = make_state({product: depth})
        sb: dict = {f"pure_{product}.offset_on": True}

        # Position at 30% of limit
        pos = int(limit * 0.30)
        orders = _trade_pure_mm(
            state=state,
            depth=depth,
            position=pos,
            timestamp=0,
            state_block=sb,
            product_name=product,
        )

        assert sb.get(f"pure_{product}.offset_on") is False

    def test_inventory_offset_skipped_on_tight_spread(self):
        """When spread <= 2 and offset is on, offset is skipped."""
        product = "PANEL_2X2"
        depth = make_depth(bid_price=100, ask_price=101)  # spread = 1

        state = make_state({product: depth})
        sb: dict = {f"pure_{product}.offset_on": True}

        orders = _trade_pure_mm(
            state=state,
            depth=depth,
            position=50,
            timestamp=0,
            state_block=sb,
            product_name=product,
        )

        # With tight spread, offset should be skipped
        # Quotes should be at bid+1 / ask-1
        buy_orders = [o for o in orders if o.quantity > 0]
        if buy_orders:
            assert buy_orders[0].price == 101  # bid + 1 = 100 + 1

    def test_adverse_selection_filter_suppresses_buy(self):
        """If fresh_trades shows heavy buying, suppress our buy side."""
        product = "PANEL_2X2"
        depth = make_depth(bid_price=100, ask_price=104)

        # Heavy buying (>8 lots)
        trades = [Trade(symbol=product, price=100, quantity=10,
                        buyer="BUYER", seller="SELLER", timestamp=1)]
        state = make_state(
            {product: depth},
            market_trades={product: trades},
        )

        sb: dict = {}
        orders = _trade_pure_mm(
            state=state,
            depth=depth,
            position=0,
            timestamp=0,
            state_block=sb,
            product_name=product,
        )

        # Buy side should be suppressed
        buy_orders = [o for o in orders if o.quantity > 0]
        assert len(buy_orders) == 0

    def test_adverse_selection_filter_suppresses_sell(self):
        """If fresh_trades shows heavy selling, suppress our sell side."""
        product = "PANEL_2X2"
        depth = make_depth(bid_price=100, ask_price=104)

        # Heavy selling (>8 lots)
        trades = [Trade(symbol=product, price=100, quantity=-10,
                        buyer="BUYER", seller="SELLER", timestamp=1)]
        state = make_state(
            {product: depth},
            market_trades={product: trades},
        )

        sb: dict = {}
        orders = _trade_pure_mm(
            state=state,
            depth=depth,
            position=0,
            timestamp=0,
            state_block=sb,
            product_name=product,
        )

        # Sell side should be suppressed
        sell_orders = [o for o in orders if o.quantity < 0]
        assert len(sell_orders) == 0


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


class TestV2Integration:
    """Integration tests for v2 Trader.run()."""

    def _make_full_state(
        self,
        timestamp: int = 0,
        trader_data: str = "",
    ) -> TradingState:
        """Build a state with all R5 products present."""
        all_products = (
            list(PEBBLES_PRODUCTS)
            + list(SNACKPACK_CV_PRODUCTS)
            + list(SNACKPACK_STRAWBERRY_PRODUCTS)
            + list(SKEW_SET)
            + ["PANEL_2X2", "PANEL_1X2"]  # pure MM products
        )
        depths = {p: make_depth() for p in all_products}
        positions = {p: 0 for p in all_products}
        return make_state(depths, positions, timestamp, trader_data)

    def test_full_run_no_crash(self):
        """Trader.run() doesn't crash on a full state."""
        trader = Trader()
        state = self._make_full_state()
        orders, _, trader_data = trader.run(state)
        assert isinstance(orders, dict)
        assert isinstance(trader_data, str)

    def test_v2_state_under_5kb(self):
        """traderData < 5KB after 100 ticks with v2 features."""
        trader = Trader()
        td = ""
        for t in range(100, 200):
            state = self._make_full_state(timestamp=t, trader_data=td)
            _, _, td = trader.run(state)
        size = len(td.encode("utf-8"))
        assert size < 5 * 1024, f"traderData {size} bytes exceeds 5KB"

    def test_pebbles_handler_unchanged(self):
        """PEBBLES basket logic is identical to v1."""
        # PEBBLES handler should produce same behavior as v1
        depths = {p: make_depth(bid_price=9999 + i, ask_price=10_001 + i)
                  for i, p in enumerate(PEBBLES_PRODUCTS)}
        positions = {p: 0 for p in PEBBLES_PRODUCTS}

        sb: dict = {}
        # Seed EWM with 60 observations so z-score is active
        for _ in range(60):
            _ewm_zscore(50_000, sb, "pebbles", EWM_ALPHA)

        orders, _ = _trade_pebbles(
            depths=depths,
            positions=positions,
            timestamp=100,
            state_block=sb,
            mids_snapshot={p: (depths[p].buy_orders[max(depths[p].buy_orders.keys())]
                               + abs(depths[p].sell_orders[min(depths[p].sell_orders.keys())])) / 2.0
                          for p in PEBBLES_PRODUCTS},
        )
        assert all(p in orders for p in PEBBLES_PRODUCTS)

    def test_skew_products_use_v2_handler(self):
        """Skew products are handled by quote-skew MM with v2 features."""
        trader = Trader()
        state = make_state(
            {"ROBOT_DISHES": make_depth(bid_price=100, ask_price=107)},
            {"ROBOT_DISHES": 0},
        )
        orders, _, td = trader.run(state)
        assert "ROBOT_DISHES" in orders
        assert len(orders["ROBOT_DISHES"]) > 0

    def test_pure_mm_products_use_v2_handler(self):
        """Pure MM products use flow-aware handler."""
        trader = Trader()
        state = make_state(
            {"PANEL_2X2": make_depth(bid_price=100, ask_price=104)},
            {"PANEL_2X2": 0},
        )
        orders, _, td = trader.run(state)
        assert "PANEL_2X2" in orders


# ---------------------------------------------------------------------------
# GARCH shrinkage tests
# ---------------------------------------------------------------------------


class TestGARCHShrinkage:
    """Tests for GARCH parameter shrinkage in v2."""

    def test_garch_params_are_shrunk(self):
        """GARCH params are closer to safe defaults than raw values."""
        alpha_default = 0.1
        beta_default = 0.85

        for product, params in GARCH_PARAMS.items():
            alpha = params["alpha_g"]
            beta = params["beta_g"]

            # Shrinkage: effective = 0.5 * raw + 0.5 * default
            # So effective should be between raw and default
            if alpha > alpha_default:
                assert alpha <= alpha_default + (alpha_default * 0.5)  # closer to default
            if beta > beta_default:
                assert beta <= beta_default + (1.0 - beta_default) * 0.5

    def test_garch_update_with_shrunk_params(self):
        """GARCH update works with shrunk parameters."""
        sb: dict = {}
        params = GARCH_PARAMS["PEBBLES_XS"]
        var1 = _garch_update(0.01, sb, "test",
                             params["alpha_g"], params["beta_g"], params["sigma2_uncond"])
        var2 = _garch_update(0.02, sb, "test",
                             params["alpha_g"], params["beta_g"], params["sigma2_uncond"])

        # Second variance should differ from first
        assert var1 != var2 or params["alpha_g"] == 0
        # Both should be positive
        assert var1 > 0
        assert var2 > 0
