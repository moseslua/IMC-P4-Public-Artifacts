"""Unit tests for strategies/round1_osmium_submit.py (Algo A)."""

from __future__ import annotations

import json

import pytest

from src.core.models import Observation, OrderDepth, TradingState
from strategies.round1_osmium_submit import (
    EDGE_MIN_TAKE,
    FORCE_FLATTEN_START,
    FV_ANCHOR,
    MAX_INV,
    ORDER_SIZE,
    POSITION_LIMIT,
    PRODUCT,
    SKEW_INTENSITY,
    THETA_MA1,
    TILT_CAP_TICKS,
    Trader,
    _compute_fv,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_state(
    *,
    bids: dict[int, int] | None = None,
    asks: dict[int, int] | None = None,
    position: int = 0,
    timestamp: int = 0,
    trader_data: str = "",
    include_product: bool = True,
) -> TradingState:
    depth = OrderDepth(buy_orders=dict(bids or {}), sell_orders=dict(asks or {}))
    order_depths = {PRODUCT: depth} if include_product else {}
    return TradingState(
        traderData=trader_data,
        timestamp=timestamp,
        listings={},
        order_depths=order_depths,
        own_trades={},
        market_trades={},
        position={PRODUCT: position},
        observations=Observation(),
    )


def run_one(state: TradingState):
    orders, conversions, td = Trader().run(state)
    return orders.get(PRODUCT, []), conversions, td


# ---------------------------------------------------------------------------
# FV computation
# ---------------------------------------------------------------------------


class TestComputeFV:
    def test_prev_mid_none_returns_anchor(self):
        assert _compute_fv(mid_t=10_005.0, prev_mid=None) == FV_ANCHOR

    def test_tilt_is_theta_times_reverse_delta(self):
        # mid just moved UP by 1 (prev=9999 → mid=10000). Expected tilt: theta*(prev-mid) = -0.49.
        fv = _compute_fv(mid_t=10_000.0, prev_mid=9_999.0)
        assert fv == pytest.approx(FV_ANCHOR - THETA_MA1, abs=1e-6)

    def test_tilt_is_capped(self):
        # Large negative delta — theta*(+3) would overshoot the cap.
        fv = _compute_fv(mid_t=10_000.0, prev_mid=10_003.0)
        # Expected tilt: +THETA_MA1*3 clipped to +TILT_CAP_TICKS=1
        assert fv == pytest.approx(FV_ANCHOR + TILT_CAP_TICKS, abs=1e-9)

    def test_tilt_symmetric(self):
        up = _compute_fv(mid_t=10_000.0, prev_mid=10_001.0)
        down = _compute_fv(mid_t=10_000.0, prev_mid=9_999.0)
        assert up + down == pytest.approx(2 * FV_ANCHOR, abs=1e-9)


# ---------------------------------------------------------------------------
# TAKE phase
# ---------------------------------------------------------------------------


def _td_no_tilt(best_bid: int, best_ask: int) -> str:
    """traderData with prev_mid equal to the current mid → MA(1) tilt is 0."""
    mid = (best_bid + best_ask) / 2.0
    return json.dumps({"prev_mid": mid})


class TestTake:
    # Each test pins prev_mid = current mid so tilt = 0 → FV = FV_ANCHOR,
    # isolating the TAKE-threshold logic.

    def test_take_ask_below_fv_minus_edge(self):
        # With an inner ask at 9997 < best_ask, best_ask becomes 9997.
        bids = {9993: 14}
        asks = {10007: 14, 9997: 5}
        td = _td_no_tilt(best_bid=9993, best_ask=9997)
        state = make_state(bids=bids, asks=asks, trader_data=td)
        orders, _, _ = run_one(state)
        buys = [o for o in orders if o.quantity > 0 and o.price == 9997]
        assert buys, orders
        # FV = 10000 exactly since prev_mid = mid. 9997 ≤ 10000 − 2 = 9998 → TAKE.

    def test_no_take_ask_at_edge_boundary(self):
        # Ask at 9999 → best_ask=9999, best_bid=9993, mid=9996 → prev=9996 → tilt=0.
        # Threshold = FV − EDGE = 9998. 9999 > 9998 → NOT a take.
        bids = {9993: 14}
        asks = {10007: 14, 9999: 5}
        td = _td_no_tilt(best_bid=9993, best_ask=9999)
        state = make_state(bids=bids, asks=asks, trader_data=td)
        orders, _, _ = run_one(state)
        takes = [o for o in orders if o.quantity > 0 and o.price == 9999]
        assert takes == [], orders

    def test_take_bid_above_fv_plus_edge(self):
        bids = {9993: 14, 10003: 7}
        asks = {10007: 14}
        td = _td_no_tilt(best_bid=10003, best_ask=10007)
        state = make_state(bids=bids, asks=asks, trader_data=td)
        orders, _, _ = run_one(state)
        sells = [o for o in orders if o.quantity < 0 and o.price == 10003]
        assert sells, orders

    def test_take_respects_order_size(self):
        bids = {9993: 14}
        asks = {10007: 14, 9997: 20}
        td = _td_no_tilt(best_bid=9993, best_ask=9997)
        state = make_state(bids=bids, asks=asks, trader_data=td)
        orders, _, _ = run_one(state)
        take_buys = [o for o in orders if o.quantity > 0 and o.price == 9997]
        assert take_buys, orders
        assert take_buys[0].quantity == ORDER_SIZE


# ---------------------------------------------------------------------------
# MAKE phase + inventory skew
# ---------------------------------------------------------------------------


class TestMake:
    def test_penny_improve_inside_wall(self):
        # Wall at [9992, 10008], no take edge — just make.
        td = json.dumps({"prev_mid": float(FV_ANCHOR)})
        state = make_state(bids={9992: 14}, asks={10008: 14}, trader_data=td)
        orders, _, _ = run_one(state)
        buys = [o for o in orders if o.quantity > 0]
        sells = [o for o in orders if o.quantity < 0]
        assert any(o.price == 9993 for o in buys), orders
        assert any(o.price == 10007 for o in sells), orders

    def test_skew_suppresses_bid_at_max_long(self):
        # At position = +MAX_INV, reservation = FV − SKEW*1*half_spread.
        # half_spread = 8; reservation = 10000 − 0.5056 × 8 = ~9996.
        # penny-improved bid = 9993 < reservation → still quotes (bid < reservation).
        # We instead test the harder boundary: MAX_INV means bid is suppressed
        # because remaining_buy = 0.
        td = json.dumps({"prev_mid": float(FV_ANCHOR)})
        state = make_state(
            bids={9992: 14}, asks={10008: 14},
            position=MAX_INV, trader_data=td,
        )
        orders, _, _ = run_one(state)
        buys = [o for o in orders if o.quantity > 0]
        # At +MAX_INV, remaining_buy = 0 → no bid (skew not even needed here).
        assert buys == [], orders

    def test_skew_suppresses_ask_at_max_short(self):
        td = json.dumps({"prev_mid": float(FV_ANCHOR)})
        state = make_state(
            bids={9992: 14}, asks={10008: 14},
            position=-MAX_INV, trader_data=td,
        )
        orders, _, _ = run_one(state)
        sells = [o for o in orders if o.quantity < 0]
        assert sells == [], orders

    def test_reservation_blocks_make_when_crossed(self):
        # To force the reservation check to actually bite, we need a tight wall
        # so inside_bid is near FV. Wall [9999, 10001] → inside_bid=10000, half_spread=1.
        # At pos = +MAX_INV: reservation = 10000 − 0.5056 × 1 × 1 = 9999.494.
        # inside_bid=10000 > reservation → bid blocked by reservation check
        # (it would already be blocked by capacity too; this tests the path).
        td = json.dumps({"prev_mid": float(FV_ANCHOR)})
        state = make_state(
            bids={9999: 14}, asks={10001: 14},
            position=MAX_INV - 1,  # capacity = 1 (not zero) — so any emit means reservation let it through
            trader_data=td,
        )
        orders, _, _ = run_one(state)
        buys = [o for o in orders if o.quantity > 0 and o.price == 10000]
        # Verify reservation actually crosses below inside_bid.
        half_spread = 1.0
        expected_res = FV_ANCHOR - SKEW_INTENSITY * ((MAX_INV - 1) / MAX_INV) * half_spread
        inside_bid = 10000
        assert inside_bid > expected_res, (
            f"preconditions wrong: inside_bid={inside_bid} expected_res={expected_res}"
        )
        assert buys == [], (
            f"reservation check failed to block; orders={orders} res={expected_res}"
        )


# ---------------------------------------------------------------------------
# FORCE_FLATTEN
# ---------------------------------------------------------------------------


class TestForceFlatten:
    def test_flatten_positive_position_sells_at_best_bid(self):
        td = json.dumps({"prev_mid": float(FV_ANCHOR)})
        state = make_state(
            bids={10005: 30}, asks={10008: 14},
            position=10, timestamp=FORCE_FLATTEN_START + 100, trader_data=td,
        )
        orders, _, _ = run_one(state)
        sells = [o for o in orders if o.quantity < 0]
        assert sells, orders
        assert sells[0].price == 10005
        assert sells[0].quantity == -10
        # No MAKE quotes allowed in flatten mode.
        assert len(orders) == 1

    def test_flatten_negative_position_buys_at_best_ask(self):
        td = json.dumps({"prev_mid": float(FV_ANCHOR)})
        state = make_state(
            bids={9992: 14}, asks={9995: 30},
            position=-7, timestamp=FORCE_FLATTEN_START + 500, trader_data=td,
        )
        orders, _, _ = run_one(state)
        buys = [o for o in orders if o.quantity > 0]
        assert buys, orders
        assert buys[0].price == 9995
        assert buys[0].quantity == 7
        assert len(orders) == 1

    def test_flatten_zero_position_quiet(self):
        td = json.dumps({"prev_mid": float(FV_ANCHOR)})
        state = make_state(
            bids={9992: 14}, asks={10008: 14},
            position=0, timestamp=FORCE_FLATTEN_START + 500, trader_data=td,
        )
        orders, _, _ = run_one(state)
        assert orders == []


# ---------------------------------------------------------------------------
# Safety (missing product, empty book)
# ---------------------------------------------------------------------------


class TestSafety:
    def test_missing_product_returns_empty(self):
        # Simulates the community 'lucky' KeyError (Round-1 digest 20260414_1815).
        state = make_state(include_product=False)
        orders, conversions, td = Trader().run(state)
        assert orders == {} or orders.get(PRODUCT, []) == []
        assert conversions == 0
        assert isinstance(td, str)

    def test_empty_bid_side(self):
        # Mimics ts=0 on day 0 where bid side is missing entirely.
        state = make_state(bids={}, asks={10013: 30})
        orders, _, _ = run_one(state)
        assert orders == []

    def test_empty_ask_side(self):
        state = make_state(bids={9990: 14}, asks={})
        orders, _, _ = run_one(state)
        assert orders == []

    def test_position_limit_guard_never_crosses(self):
        # If position is already ≥ MAX_INV, no buy orders should fire (take or make).
        td = json.dumps({"prev_mid": float(FV_ANCHOR)})
        state = make_state(
            bids={9992: 14}, asks={9993: 14},  # ask screams TAKE
            position=MAX_INV, trader_data=td,
        )
        orders, _, _ = run_one(state)
        buys = [o for o in orders if o.quantity > 0]
        assert buys == [], orders  # capacity = 0

    def test_max_inv_equals_position_limit(self):
        # Follow-up 2 invariant: MAX_INV is set to POSITION_LIMIT to squeeze the
        # last $144 in the 3-day sweep. This test catches an accidental revert
        # that would reintroduce the 10-unit safety buffer.
        assert MAX_INV == POSITION_LIMIT == 80

    def test_cumulative_buy_respects_capacity_across_phases(self):
        # Partial-fill safety: TAKE + MAKE buy quantities must sum to
        # ≤ MAX_INV − position so an all-filled basket cannot breach the cap.
        # Scenario: very attractive asks (take-worthy) + wide wall (make-worthy)
        # with position already near the cap. Verify the two phases cooperate.
        remaining_capacity = 5
        position = MAX_INV - remaining_capacity  # = 75
        td = _td_no_tilt(best_bid=9993, best_ask=10007)
        state = make_state(
            bids={9993: 14},
            asks={10007: 14, 9997: 30, 9996: 30},  # multiple takeable asks
            position=position, trader_data=td,
        )
        orders, _, _ = run_one(state)
        total_buy_qty = sum(o.quantity for o in orders if o.quantity > 0)
        assert total_buy_qty <= remaining_capacity, (
            f"buy qty {total_buy_qty} exceeds remaining capacity "
            f"{remaining_capacity} (pos={position}, MAX_INV={MAX_INV})"
        )

    def test_cumulative_sell_respects_capacity_across_phases(self):
        # Symmetric version for the short side.
        remaining_capacity = 3
        position = -(MAX_INV - remaining_capacity)  # = -77
        td = _td_no_tilt(best_bid=9993, best_ask=10007)
        state = make_state(
            bids={9993: 14, 10003: 30, 10004: 30},
            asks={10007: 14},
            position=position, trader_data=td,
        )
        orders, _, _ = run_one(state)
        total_sell_qty = sum(-o.quantity for o in orders if o.quantity < 0)
        assert total_sell_qty <= remaining_capacity, (
            f"sell qty {total_sell_qty} exceeds remaining capacity "
            f"{remaining_capacity} (pos={position}, MAX_INV={MAX_INV})"
        )

    def test_full_backtest_never_breaches_position_limit(self):
        # Stronger-than-integration-smoke invariant: across every event in a
        # full 3-day backtest, |position| never touches POSITION_LIMIT+1.
        from src.backtester import BacktestConfig, BacktestEngine

        config = BacktestConfig(fill_model="intercept", data_dir="data/raw/round-1")
        engine = BacktestEngine(config)
        for day in (-2, -1, 0):
            log = engine.run(Trader(), round_num=1, day=day)
            worst = max((abs(ev.position.get(PRODUCT, 0)) for ev in log.events), default=0)
            assert worst <= POSITION_LIMIT, (
                f"day={day} max |pos|={worst} > POSITION_LIMIT={POSITION_LIMIT}"
            )

    def test_trader_data_round_trip(self):
        # Stateful: run twice; check prev_mid persists.
        state1 = make_state(bids={9996: 14}, asks={10004: 14})
        _, _, td1 = run_one(state1)
        parsed = json.loads(td1)
        assert parsed["prev_mid"] == 10_000.0

        state2 = make_state(bids={9998: 14}, asks={10002: 14}, trader_data=td1)
        _, _, td2 = run_one(state2)
        parsed2 = json.loads(td2)
        assert parsed2["prev_mid"] == 10_000.0  # midpoint (9998+10002)/2 = 10000


# ---------------------------------------------------------------------------
# Integration smoke: run against real Round-1 day 0 data.
# ---------------------------------------------------------------------------


class TestIntegration:
    def test_day0_positive_pnl_and_flat(self):
        from src.backtester import BacktestConfig, BacktestEngine

        config = BacktestConfig(fill_model="intercept", data_dir="data/raw/round-1")
        engine = BacktestEngine(config)
        log = engine.run(Trader(), round_num=1, day=0)

        # All events must keep position within working cap.
        for ev in log.events:
            pos = ev.position.get(PRODUCT, 0)
            assert abs(pos) <= MAX_INV, f"t={ev.timestamp} pos={pos} > MAX_INV={MAX_INV}"

        # Terminal position must be 0 (force-flatten ran).
        last = log.events[-1]
        assert last.position.get(PRODUCT, 0) == 0, (
            f"terminal pos={last.position.get(PRODUCT, 0)} not flat"
        )

        # PnL must be positive.
        assert last.pnl.get(PRODUCT, 0.0) > 0.0, (
            f"non-positive terminal PnL: {last.pnl.get(PRODUCT, 0.0)}"
        )

        # Active participation: more than 300 fills.
        # (Threshold was 500 when this test used the archived `legacy` fill model;
        # under the authoritative `intercept` model, queue-awareness makes us
        # slightly less fill-happy — the strategy still participates meaningfully.)
        total_fills = sum(
            1 for ev in log.events for f in ev.fills if f.symbol == PRODUCT
        )
        assert total_fills > 300, f"only {total_fills} fills — too passive"
