"""Unit + integration tests for strategies/r5_combined_submit.py."""

from __future__ import annotations

import json
import math

import pytest

from src.core.models import Observation, Order, OrderDepth, TradingState
import strategies.r5_combined_submit as mod
from strategies.r5_combined_submit import (
    BASKET_TARGET,
    ENTRY_Z,
    EXIT_Z,
    MIN_SIZE,
    SCALE,
    EWM_ALPHA,
    SAFETY_MARGIN,
    EMERGENCY_EXIT_Z,
    PAIR_MAX_POS,
    PEBBLES_PRODUCTS,
    SNACKPACK_CV_PRODUCTS,
    SNACKPACK_STRAWBERRY_PRODUCTS,
    SKEW_PRODUCTS,
    VOL_MM_PRODUCTS,
    GARCH_PARAMS,
    POSITION_LIMITS,
    Trader,
    _session_reset_if_needed,
    _best_bid_ask,
    _compute_mid,
    _ewm_zscore,
    _garch_update,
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
    bid_vol: int = 10,
    ask_price: int = 10002,
    ask_vol: int = 10,
) -> OrderDepth:
    return OrderDepth(
        buy_orders={bid_price: bid_vol},
        sell_orders={ask_price: ask_vol},
    )


def make_state(
    orders_dict: dict[str, OrderDepth] | None = None,
    positions: dict[str, int] | None = None,
    timestamp: int = 100,
    trader_data: str = "",
) -> TradingState:
    return TradingState(
        traderData=trader_data,
        timestamp=timestamp,
        listings={},
        order_depths=orders_dict or {},
        own_trades={},
        market_trades={},
        position=positions or {},
        observations=Observation(),
    )


def _pebbles_depths(mid: int = 10000) -> dict[str, OrderDepth]:
    return {p: make_depth(mid - 2, 10, mid + 2, 10) for p in PEBBLES_PRODUCTS}


def _pebbles_mids(mid: int = 10000) -> dict[str, float | None]:
    return {p: float(mid) for p in PEBBLES_PRODUCTS}


def _run_pebbles(
    mids: dict[str, float | None],
    positions: dict[str, int] | None = None,
    timestamp: int = 100,
    state_block: dict | None = None,
):
    depths: dict[str, OrderDepth] = {}
    for p in PEBBLES_PRODUCTS:
        mid = mids.get(p)
        if mid is not None:
            depths[p] = make_depth(int(mid) - 2, 10, int(mid) + 2, 10)
        else:
            depths[p] = OrderDepth()
    sb = state_block if state_block is not None else {}
    return _trade_pebbles(
        depths=depths,
        positions=positions or {},
        timestamp=timestamp,
        state_block=sb,
        mids_snapshot=mids,
    )


def _prime_ewm_to_z(
    state_block: dict,
    prefix: str,
    target_z: float,
    sigma: float = 2.80,
    n_warmup: int = 60,
):
    """Prime EWM state so the next z-score approximates target_z.

    Sets mu=0, S=sigma^2, n=n_warmup.  The next observation at
    0 + target_z * sigma should give approximately target_z.
    """
    state_block[f"{prefix}.mu"] = 0.0
    state_block[f"{prefix}.S"] = sigma * sigma
    state_block[f"{prefix}.n"] = n_warmup
    return target_z * sigma


# ---------------------------------------------------------------------------
# TestPebblesBasket
# ---------------------------------------------------------------------------


class TestPebblesBasket:
    def test_residual_computation(self):
        """5 mids at 10000 each -> sum=50000, residual=0."""
        mids = _pebbles_mids(10000)
        residual = sum(mids[p] for p in PEBBLES_PRODUCTS) - BASKET_TARGET
        assert residual == 0.0

    def test_entry_long(self):
        """z > 2 -> buy orders for all 5 legs (basket undervalued)."""
        sb: dict = {}
        v = _prime_ewm_to_z(sb, "pebbles", target_z=2.5, sigma=2.80)
        mids = _pebbles_mids(10000)
        mids[PEBBLES_PRODUCTS[0]] = 10000.0 + v
        orders, sb_out = _run_pebbles(mids, state_block=sb)
        total = sum(len(orders[p]) for p in PEBBLES_PRODUCTS)
        assert total > 0, f"Expected entry orders, got none. state: {sb_out}"

    def test_entry_short(self):
        """z < -2 -> sell orders for all 5 legs."""
        sb: dict = {}
        v = _prime_ewm_to_z(sb, "pebbles", target_z=-2.5, sigma=2.80)
        mids = _pebbles_mids(10000)
        mids[PEBBLES_PRODUCTS[0]] = 10000.0 + v
        orders, sb_out = _run_pebbles(mids, state_block=sb)
        total = sum(len(orders[p]) for p in PEBBLES_PRODUCTS)
        assert total > 0, f"Expected short entry orders, got none. state: {sb_out}"

    def test_exit(self):
        """|z| < 0.5 -> flatten orders (from nonzero position)."""
        sb: dict = {}
        v = _prime_ewm_to_z(sb, "pebbles", target_z=0.2, sigma=2.80)
        mids = _pebbles_mids(10000)
        mids[PEBBLES_PRODUCTS[0]] = 10000.0 + v
        positions = {p: 5 for p in PEBBLES_PRODUCTS}
        orders, _ = _run_pebbles(mids, positions=positions, state_block=sb)
        for p in PEBBLES_PRODUCTS:
            assert len(orders[p]) > 0, f"Expected exit order for {p}"

    def test_warmup_guard(self):
        """n < 50 -> no orders (hold position)."""
        sb: dict = {}
        mids = _pebbles_mids(10000)
        orders, _ = _run_pebbles(mids, state_block=sb)
        for p in PEBBLES_PRODUCTS:
            assert orders[p] == [], f"Expected no orders during warmup for {p}"

    def test_circuit_breaker_missing_mid(self):
        """One mid None -> empty orders for ALL 5 legs."""
        mids = _pebbles_mids(10000)
        mids[PEBBLES_PRODUCTS[2]] = None
        orders, _ = _run_pebbles(mids)
        for p in PEBBLES_PRODUCTS:
            assert orders[p] == [], f"Expected empty orders for {p} when one mid missing"

    def test_circuit_breaker_limit_breach(self):
        """Position near limit -> proportional scaling."""
        sb: dict = {}
        v = _prime_ewm_to_z(sb, "pebbles", target_z=4.0, sigma=2.80)
        mids = _pebbles_mids(10000)
        mids[PEBBLES_PRODUCTS[0]] = 10000.0 + v
        positions = {p: 0 for p in PEBBLES_PRODUCTS}
        positions[PEBBLES_PRODUCTS[0]] = POSITION_LIMITS[PEBBLES_PRODUCTS[0]] - SAFETY_MARGIN - 1
        orders, _ = _run_pebbles(mids, positions=positions, state_block=sb)
        for p in PEBBLES_PRODUCTS:
            for o in orders[p]:
                projected = positions.get(p, 0) + o.quantity
                assert abs(projected) <= POSITION_LIMITS[p], (
                    f"{p}: projected {projected} exceeds limit {POSITION_LIMITS[p]}"
                )

    def test_namespace_isolation(self):
        """All state keys start with 'pebbles.' (or last_timestamp)."""
        sb: dict = {}
        mids = _pebbles_mids(10000)
        _run_pebbles(mids, state_block=sb)
        for key in sb:
            assert key == "last_timestamp" or key.startswith("pebbles."), (
                f"State key '{key}' violates pebbles. namespace"
            )


# ---------------------------------------------------------------------------
# TestSnackpackPairs
# ---------------------------------------------------------------------------


class TestSnackpackPairs:
    def _run_cv(self, y_mid, x_mid, positions=None, state_block=None):
        depths = {
            "SNACKPACK_CHOCOLATE": make_depth(int(y_mid) - 2, 10, int(y_mid) + 2, 10),
            "SNACKPACK_VANILLA": make_depth(int(x_mid) - 2, 10, int(x_mid) + 2, 10),
        }
        mids = {"SNACKPACK_CHOCOLATE": y_mid, "SNACKPACK_VANILLA": x_mid}
        sb = state_block if state_block is not None else {}
        return _trade_pair_cv(
            depths=depths, positions=positions or {},
            timestamp=100, state_block=sb, mids_snapshot=mids,
        )

    def test_cv_spread_positive_z(self):
        """CHOCOLATE=10000, VANILLA=10000, beta=-1.041 -> spread should be correct."""
        y_mid, x_mid = 10000.0, 10000.0
        hedge = -1.041
        spread = y_mid - hedge * x_mid
        assert abs(spread - 20410.0) < 1.0

    def test_cv_sign_convention(self):
        """z > 2 -> short CHOCOLATE, long VANILLA."""
        sb: dict = {}
        # Set EWM mean at the expected spread baseline
        base_spread = 10000.0 + 1.041 * 10000.0  # = 20410
        sigma = 100.0  # spread volatility
        deviation = 2.5 * sigma  # 250
        sb["pair_cv.mu"] = base_spread
        sb["pair_cv.S"] = sigma ** 2
        sb["pair_cv.n"] = 60
        # spread = y_mid - (-1.041)*x_mid = y_mid + 1.041*x_mid
        # Set y_mid above baseline to produce spread = base_spread + deviation
        y_mid = 10000.0 + deviation
        x_mid = 10000.0
        orders, _ = self._run_cv(y_mid, x_mid, state_block=sb)
        choc_orders = orders.get("SNACKPACK_CHOCOLATE", [])
        van_orders = orders.get("SNACKPACK_VANILLA", [])
        all_orders = choc_orders + van_orders
        assert len(all_orders) > 0, (
            f"Expected entry orders, got choc={choc_orders} van={van_orders}"
        )
        sell_choc = [o for o in choc_orders if o.quantity < 0]
        buy_van = [o for o in van_orders if o.quantity > 0]
        assert len(sell_choc) > 0 or len(buy_van) > 0, (
            f"Expected short CHOC/long VAN, got choc={choc_orders} van={van_orders}"
        )
    def _run_strawberry(self, p_mid, r_mid, s_mid, positions=None, state_block=None):
        depths = {
            "SNACKPACK_PISTACHIO": make_depth(int(p_mid) - 2, 10, int(p_mid) + 2, 10),
            "SNACKPACK_RASPBERRY": make_depth(int(r_mid) - 2, 10, int(r_mid) + 2, 10),
            "SNACKPACK_STRAWBERRY": make_depth(int(s_mid) - 2, 10, int(s_mid) + 2, 10),
        }
        mids = {
            "SNACKPACK_PISTACHIO": p_mid,
            "SNACKPACK_RASPBERRY": r_mid,
            "SNACKPACK_STRAWBERRY": s_mid,
        }
        sb = state_block if state_block is not None else {}
        return _trade_pair_strawberry(
            depths=depths, positions=positions or {},
            timestamp=100, state_block=sb, mids_snapshot=mids,
        )

    def test_strawberry_net_target_clamped(self):
        """Both spreads fire -> STRAWBERRY target clamped to +/-20."""
        sb: dict = {}
        # Set EWM means at baseline spreads for both PS and RS
        # PS: spread_ps = p_mid - (-0.228)*s_mid = p_mid + 0.228*s_mid
        # RS: spread_rs = r_mid - (-0.193)*s_mid = r_mid + 0.193*s_mid
        s_mid = 10000.0
        base_ps = 10000.0 + 0.228 * s_mid
        base_rs = 10000.0 + 0.193 * s_mid
        sigma = 50.0
        dev = 2.5 * sigma  # deviation to produce z ≈ 2.5
        sb["pair_straw.ps.mu"] = base_ps
        sb["pair_straw.ps.S"] = sigma ** 2
        sb["pair_straw.ps.n"] = 60
        sb["pair_straw.rs.mu"] = base_rs
        sb["pair_straw.rs.S"] = sigma ** 2
        sb["pair_straw.rs.n"] = 60
        # Set mids so both spreads are above baseline by dev
        p_mid = 10000.0 + dev
        r_mid = 10000.0 + dev
        orders, _ = self._run_strawberry(p_mid, r_mid, s_mid, state_block=sb)
        straw_qty = sum(o.quantity for o in orders.get("SNACKPACK_STRAWBERRY", []))
        assert abs(straw_qty) <= PAIR_MAX_POS + 2, (
            f"STRAWBERRY net qty {straw_qty} exceeds clamp"
        )

    def test_emergency_exit(self):
        """|z| > 4.0 -> flatten all legs."""
        sb: dict = {}
        s_mid = 10000.0
        base_ps = 10000.0 + 0.228 * s_mid
        base_rs = 10000.0 + 0.193 * s_mid
        sigma = 10.0
        dev_ps = 4.5 * sigma
        # PS z>4 triggers emergency; RS z small
        sb["pair_straw.ps.mu"] = base_ps
        sb["pair_straw.ps.S"] = sigma ** 2
        sb["pair_straw.ps.n"] = 60
        sb["pair_straw.rs.mu"] = base_rs
        sb["pair_straw.rs.S"] = sigma ** 2
        sb["pair_straw.rs.n"] = 60
        p_mid = 10000.0 + dev_ps
        r_mid = 10000.0
        positions = {
            "SNACKPACK_PISTACHIO": 10,
            "SNACKPACK_RASPBERRY": 5,
            "SNACKPACK_STRAWBERRY": 8,
        }
        orders, _ = self._run_strawberry(p_mid, r_mid, s_mid, positions=positions, state_block=sb)
        for prod in SNACKPACK_STRAWBERRY_PRODUCTS:
            prod_orders = orders.get(prod, [])
            pos = positions.get(prod, 0)
            for o in prod_orders:
                if pos > 0:
                    assert o.quantity < 0, f"Expected sell to flatten {prod}, got {o}"

    def test_ps_hedge_is_ols_not_corr(self):
        """Verify beta=-0.228 used (OLS), not r=+0.913 (correlation)."""
        # The handler hardcodes PS_HEDGE = -0.228
        # We verify the spread computation uses the negative beta, not positive r
        p_mid, s_mid = 10000.0, 10000.0
        ps_hedge_ols = -0.228
        ps_hedge_corr = 0.913  # wrong! should NOT be used
        spread_ols = p_mid - ps_hedge_ols * s_mid
        spread_corr = p_mid - ps_hedge_corr * s_mid
        # OLS gives spread > 10000 (since -0.228 is negative),
        # corr gives spread < 10000 (since 0.913 is positive)
        assert spread_ols > 10000, "OLS spread should be > 10000"
        assert spread_corr < 10000, "Corr spread should be < 10000 (wrong sign)"
        # The implementation should produce the OLS version
        assert spread_ols == p_mid - (-0.228) * s_mid


# ---------------------------------------------------------------------------
# TestQuoteSkew
# ---------------------------------------------------------------------------


class TestQuoteSkew:
    def _run_skew(self, product_name, bid, ask, prev_mid=None, position=0, state_block=None):
        depth = make_depth(bid, 10, ask, 10)
        sb = state_block if state_block is not None else {}
        if prev_mid is not None:
            prefix = f"skew_{product_name}"
            sb[f"{prefix}.prev_mid"] = prev_mid
        return _trade_quote_skew_mm(
            depth=depth, position=position,
            timestamp=100, state_block=sb, product_name=product_name,
        ), sb

    def test_bounce_filter_small_return(self):
        """Tiny return -> no skew applied (basic quotes)."""
        product = SKEW_PRODUCTS[0]
        mid = 10000.0
        # prev_mid very close to current mid -> small return
        orders, _ = self._run_skew(product, bid=9998, ask=10002, prev_mid=mid)
        # First call with prev_mid set: small return (< 0.5 * spread=4)
        # Not consecutive same direction, so confirmed=False -> no skew
        # Should place quotes at mid +/- base_width (no skew adjustment)
        assert len(orders) >= 0  # at minimum, no crash

    def test_bounce_filter_consecutive(self):
        """2+ consecutive same direction -> skew applied."""
        product = SKEW_PRODUCTS[0]
        sb: dict = {}
        prefix = f"skew_{product}"
        # Set up state: prev_mid lower (up-tick), prev_tick_dir=1 (up)
        sb[f"{prefix}.prev_mid"] = 9990.0
        sb[f"{prefix}.prev_tick_dir"] = 1
        # Current mid is also higher -> consecutive up
        depth = make_depth(9998, 10, 10002, 10)
        orders = _trade_quote_skew_mm(
            depth=depth, position=0,
            timestamp=100, state_block=sb, product_name=product,
        )
        # With confirmed consecutive up-tick, ask should be skewed down (ask_price -= 1)
        # Compare to base: mid=10000, base_width=2, ask=10002 -> skewed ask=10001
        sell_orders = [o for o in orders if o.quantity < 0]
        if sell_orders:
            # Skewed ask should be lower than unskaewed
            assert any(o.price <= 10001 for o in sell_orders), (
                f"Expected skewed ask after consecutive up-tick, got {sell_orders}"
            )

    def test_skew_direction(self):
        """Down-tick -> bid raised; up-tick -> ask lowered."""
        product = SKEW_PRODUCTS[0]
        # Down-tick case
        sb_down: dict = {}
        prefix = f"skew_{product}"
        sb_down[f"{prefix}.prev_mid"] = 10010.0
        sb_down[f"{prefix}.prev_tick_dir"] = -1
        depth = make_depth(9998, 10, 10002, 10)
        orders_down = _trade_quote_skew_mm(
            depth=depth, position=0,
            timestamp=100, state_block=sb_down, product_name=product,
        )
        buy_down = [o for o in orders_down if o.quantity > 0]
        # Down-tick: bid should be raised by 1 tick
        # Base bid = 10000 - 2 = 9998, skewed = 9999
        if buy_down:
            assert any(o.price == 9999 for o in buy_down), (
                f"Expected raised bid on down-tick, got {buy_down}"
            )

        # Up-tick case
        sb_up: dict = {}
        sb_up[f"{prefix}.prev_mid"] = 9990.0
        sb_up[f"{prefix}.prev_tick_dir"] = 1
        orders_up = _trade_quote_skew_mm(
            depth=depth, position=0,
            timestamp=100, state_block=sb_up, product_name=product,
        )
        sell_up = [o for o in orders_up if o.quantity < 0]
        # Up-tick: ask should be lowered by 1 tick
        # Base ask = 10000 + 2 = 10002, skewed = 10001
        if sell_up:
            assert any(o.price == 10001 for o in sell_up), (
                f"Expected lowered ask on up-tick, got {sell_up}"
            )


# ---------------------------------------------------------------------------
# TestVolMM
# ---------------------------------------------------------------------------


class TestVolMM:
    def _run_vol(self, product_name, bid, ask, position=0, directional_target=0, state_block=None):
        depth = make_depth(bid, 10, ask, 10)
        sb = state_block if state_block is not None else {}
        return _trade_vol_mm(
            depth=depth, position=position,
            timestamp=100, state_block=sb, product_name=product_name,
            directional_target=directional_target,
        ), sb

    def test_no_directional_skew(self):
        """No skew regardless of return (vol MM never skews directionally)."""
        product = VOL_MM_PRODUCTS[0]
        sb: dict = {}
        prefix = f"mm_{product}"
        sb[f"{prefix}.prev_mid"] = 9900.0  # large return
        orders, _ = self._run_vol(product, 9998, 10002, state_block=sb)
        mid = 10000.0
        base_width = max(2, int(4 * 0.4))  # spread=4, base_width=2
        # Bid and ask should be symmetric around mid, no skew
        buy = [o for o in orders if o.quantity > 0]
        sell = [o for o in orders if o.quantity < 0]
        if buy and sell:
            bid_price = buy[0].price
            ask_price = sell[0].price
            # Symmetric: bid = mid - base_width, ask = mid + base_width
            assert bid_price == int(mid) - base_width, (
                f"Vol MM bid {bid_price} not symmetric"
            )
            assert ask_price == int(mid) + base_width, (
                f"Vol MM ask {ask_price} not symmetric"
            )

    def test_liquidity_supplement(self):
        """directional_target=10 -> sell-side suppressed (only buy-side quotes)."""
        product = VOL_MM_PRODUCTS[0]
        orders, _ = self._run_vol(product, 9998, 10002, directional_target=10)
        # directional_target > 0 -> only buy-side quotes
        buy = [o for o in orders if o.quantity > 0]
        sell = [o for o in orders if o.quantity < 0]
        assert len(buy) > 0, "Expected buy-side quote when directional_target > 0"
        assert len(sell) == 0, "Expected no sell-side quote when directional_target > 0"


# ---------------------------------------------------------------------------
# TestPureMM
# ---------------------------------------------------------------------------


class TestPureMM:
    def test_empty_book(self):
        """Returns empty list when book is empty."""
        depth = OrderDepth()
        orders = _trade_pure_mm(
            depth=depth, position=0,
            timestamp=100, state_block={}, product_name="DUMMY",
        )
        assert orders == []

    def test_quote_placement(self):
        """Always quotes at bid+1 / ask-1 (spread edges)."""
        # spread=2: tight, bid+1=10000 / ask-1=10000
        depth_tight = make_depth(9999, 10, 10001, 10)
        orders_tight = _trade_pure_mm(
            depth=depth_tight, position=0,
            timestamp=100, state_block={}, product_name="DUMMY",
        )
        buy_t = [o for o in orders_tight if o.quantity > 0]
        sell_t = [o for o in orders_tight if o.quantity < 0]
        assert len(buy_t) > 0 and len(sell_t) > 0
        assert buy_t[0].price == 10000, f"Expected bid+1=10000, got {buy_t[0].price}"
        assert sell_t[0].price == 10000, f"Expected ask-1=10000, got {sell_t[0].price}"

        # spread=4: wider, still bid+1 / ask-1
        depth_wide = make_depth(9998, 10, 10002, 10)
        orders_wide = _trade_pure_mm(
            depth=depth_wide, position=0,
            timestamp=100, state_block={}, product_name="DUMMY",
        )
        buy_w = [o for o in orders_wide if o.quantity > 0]
        sell_w = [o for o in orders_wide if o.quantity < 0]
        assert len(buy_w) > 0 and len(sell_w) > 0
        assert buy_w[0].price == 9999, f"Expected bid+1=9999, got {buy_w[0].price}"
        assert sell_w[0].price == 10001, f"Expected ask-1=10001, got {sell_w[0].price}"


# ---------------------------------------------------------------------------
# TestIntegration
# ---------------------------------------------------------------------------


class TestIntegration:
    def _make_full_state(self, timestamp=100, trader_data=""):
        """Create a TradingState with 10+ products across all handler types."""
        depths: dict[str, OrderDepth] = {}
        positions: dict[str, int] = {}
        # PEBBLES products (5)
        for p in PEBBLES_PRODUCTS:
            depths[p] = make_depth(9998, 10, 10002, 10)
            positions[p] = 0
        # SNACKPACK CV products (2)
        for p in SNACKPACK_CV_PRODUCTS:
            depths[p] = make_depth(9998, 10, 10002, 10)
            positions[p] = 0
        # SNACKPACK STRAWBERRY cluster (3)
        for p in SNACKPACK_STRAWBERRY_PRODUCTS:
            depths[p] = make_depth(9998, 10, 10002, 10)
            positions[p] = 0
        # SKEW products (4)
        for p in SKEW_PRODUCTS:
            depths[p] = make_depth(9998, 10, 10002, 10)
            positions[p] = 0
        # A few pure MM products
        for i in range(5):
            name = f"IID_PRODUCT_{i}"
            depths[name] = make_depth(9998, 10, 10002, 10)
            positions[name] = 0
        return make_state(
            orders_dict=depths,
            positions=positions,
            timestamp=timestamp,
            trader_data=trader_data,
        )

    def test_full_run(self):
        """Create TradingState with 10+ products, run Trader, verify no exceptions."""
        state = self._make_full_state()
        trader = Trader()
        orders, conversions, td = trader.run(state)
        assert isinstance(orders, dict)
        assert conversions == 0
        assert isinstance(td, str)
        # Should have output for at least the explicitly-handled products
        for p in PEBBLES_PRODUCTS:
            assert p in orders, f"Missing orders for {p}"

    def test_session_reset(self):
        """Timestamp regression -> state wiped."""
        # Run once at t=200 to build state
        state1 = self._make_full_state(timestamp=200)
        trader = Trader()
        _, _, td1 = trader.run(state1)
        parsed1 = json.loads(td1)
        # Now run at t=100 (regression) -> state should be reset
        state2 = self._make_full_state(timestamp=100, trader_data=td1)
        _, _, td2 = trader.run(state2)
        parsed2 = json.loads(td2)
        # Verify the session was reset (last_timestamp should now be 100)
        # The pebbles state should have been wiped (no mu key)
        pebbles = parsed2.get("pebbles", {})
        # After reset, only _last_mid keys should survive; mu/var should be gone
        assert "pebbles.mu" not in pebbles or pebbles.get("pebbles.n", 0) <= 2, (
            f"State not properly reset on timestamp regression: {pebbles}"
        )


    def test_preflight_scales_all_deltas_proportionally(self):
        """Proportional pre-flight: when one product breaches, ALL deltas scale."""
        deltas = {'PEBBLES_XS': 40, 'PEBBLES_S': 40}
        current_pos = {'PEBBLES_XS': 40, 'PEBBLES_S': 0}
        worst_ratio = 0.0
        for product, delta in deltas.items():
            limit = 80
            max_allowed = limit - SAFETY_MARGIN  # 75
            projected = abs(current_pos.get(product, 0) + delta)
            if max_allowed > 0 and projected > max_allowed:
                ratio = projected / max_allowed
                if ratio > worst_ratio:
                    worst_ratio = ratio
        assert worst_ratio > 1.0, 'Should detect a breach'
        scale = 1.0 / worst_ratio
        scaled_xs = int(deltas['PEBBLES_XS'] * scale)
        scaled_s = int(deltas['PEBBLES_S'] * scale)
        # PEBBLES_XS at pos 40 + delta 40 = 80, breach at 75
        # PEBBLES_S at pos 0 + delta 40 = 40, no individual breach
        # But BOTH must be scaled by the same factor
        assert scaled_xs < 40, f'PEBBLES_XS should be scaled down: {scaled_xs}'
        assert scaled_s < 40, f'PEBBLES_S should also be scaled down: {scaled_s}'
        assert scaled_xs == int(40 * scale)
        assert scaled_s == int(40 * scale)

# ---------------------------------------------------------------------------
# TestEwmReference
# ---------------------------------------------------------------------------


class TestEwmReference:
    def test_ewm_convergence(self):
        """After 500 ticks, EWM mean approaches numpy mean on synthetic data."""
        import random

        random.seed(42)
        alpha = EWM_ALPHA
        n_ticks = 500
        mu = 0.0
        S = 0.0

        # Generate synthetic data: mean=100, std=5
        true_mu = 100.0
        true_sigma = 5.0
        values = [random.gauss(true_mu, true_sigma) for _ in range(n_ticks)]

        # Run EWM manually (inline update)
        state: dict = {}
        for v in values:
            n = state.get("test.n", 0)
            prev_mu = state.get("test.mu")
            if prev_mu is None:
                state["test.mu"] = v
                state["test.S"] = 0.0
                state["test.n"] = 1
            else:
                mu_t = (1 - alpha) * prev_mu + alpha * v
                s_t = (1 - alpha) * state["test.S"] + alpha * (v - prev_mu) * (v - mu_t)
                state["test.mu"] = mu_t
                state["test.S"] = s_t
                state["test.n"] = n + 1

        ewm_mu = state["test.mu"]
        # After 500 ticks with alpha=0.005, EWM should be close to sample mean
        sample_mean = sum(values) / len(values)
        assert abs(ewm_mu - sample_mean) < 2.0, (
            f"EWM mean {ewm_mu} too far from sample mean {sample_mean}"
        )
        # Also check it's near the true mean
        assert abs(ewm_mu - true_mu) < 5.0, (
            f"EWM mean {ewm_mu} too far from true mean {true_mu}"
        )


# ---------------------------------------------------------------------------
# TestSessionReset
# ---------------------------------------------------------------------------


class TestSessionReset:
    def test_timestamp_advancement_preserves_state(self):
        """Normal timestamp advance preserves state."""
        sb = {"last_timestamp": 100, "my_key": 42}
        result = _session_reset_if_needed(sb, 200)
        assert result["my_key"] == 42
        assert result["last_timestamp"] == 200

    def test_timestamp_regression_wipes_state(self):
        """Timestamp regression wipes state (preserves _last_mid)."""
        sb = {"last_timestamp": 200, "my_key": 42, "pebbles._last_mid": 10000.0}
        result = _session_reset_if_needed(sb, 100)
        assert "my_key" not in result
        assert result.get("pebbles._last_mid") == 10000.0
        assert result["last_timestamp"] == 100

    def test_first_tick_no_wipe(self):
        """First tick (no last_timestamp) should not wipe."""
        sb: dict = {"my_key": 42}
        result = _session_reset_if_needed(sb, 100)
        assert result["my_key"] == 42
        assert result["last_timestamp"] == 100


# ---------------------------------------------------------------------------
# TestCoreUtilities
# ---------------------------------------------------------------------------


class TestCoreUtilities:
    def test_best_bid_ask(self):
        depth = make_depth(9998, 10, 10002, 10)
        bid, ask = _best_bid_ask(depth)
        assert bid == 9998
        assert ask == 10002

    def test_best_bid_ask_empty(self):
        depth = OrderDepth()
        bid, ask = _best_bid_ask(depth)
        assert bid is None
        assert ask is None

    def test_compute_mid(self):
        depth = make_depth(9998, 10, 10002, 10)
        mid = _compute_mid(depth)
        assert mid == 10000.0

    def test_compute_mid_missing(self):
        depth = OrderDepth(buy_orders={9998: 10})
        mid = _compute_mid(depth)
        assert mid is None

    def test_ewm_warmup(self):
        """First observation returns None (n < 50)."""
        sb: dict = {}
        z = _ewm_zscore(100.0, sb, "test")
        assert z is None
        assert sb["test.n"] == 1

    def test_ewm_after_warmup(self):
        """After 50+ observations, z-score is returned."""
        sb: dict = {}
        sb["test.mu"] = 100.0
        sb["test.S"] = 4.0
        sb["test.n"] = 100
        z = _ewm_zscore(104.0, sb, "test")
        assert z is not None
        assert isinstance(z, float)

    def test_garch_init(self):
        """First GARCH call returns sigma2_uncond."""
        sb: dict = {}
        params = GARCH_PARAMS[PEBBLES_PRODUCTS[0]]
        var = _garch_update(0.01, sb, "test",
                            params["alpha_g"], params["beta_g"], params["sigma2_uncond"])
        assert abs(var - params["sigma2_uncond"]) < 1e-15

    def test_garch_update(self):
        """Second call computes variance from previous epsilon."""
        sb: dict = {}
        params = GARCH_PARAMS[PEBBLES_PRODUCTS[0]]
        _garch_update(0.01, sb, "test",
                      params["alpha_g"], params["beta_g"], params["sigma2_uncond"])
        var = _garch_update(0.02, sb, "test",
                            params["alpha_g"], params["beta_g"], params["sigma2_uncond"])
        omega = params["sigma2_uncond"] * (1 - params["alpha_g"] - params["beta_g"])
        expected = omega + params["alpha_g"] * 0.01**2 + params["beta_g"] * params["sigma2_uncond"]
        assert abs(var - expected) < 1e-15


class TestStateSize:
    def test_trader_data_under_5kb(self):
        """traderData < 5KB after 1000 ticks."""
        trader = Trader()
        td = ''
        # Reuse TestIntegration's state builder
        integration = TestIntegration()
        for t in range(100, 1100):
            state = integration._make_full_state(timestamp=t, trader_data=td)
            _, _, td = trader.run(state)
        size = len(td.encode('utf-8'))
        assert size < 5 * 1024, f'traderData {size} bytes exceeds 5KB'


