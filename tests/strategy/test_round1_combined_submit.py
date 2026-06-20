"""Unit + integration tests for strategies/round1_combined_submit.py."""

from __future__ import annotations

import importlib
import io
import json
from contextlib import redirect_stdout

import pytest

from src.core.models import Observation, OrderDepth, TradingState
import strategies.round1_combined_submit as combined_mod
from strategies.round1_combined_submit import (
    ASH,
    ASH_FORCE_FLATTEN_START,
    ASH_FV_ANCHOR,
    ASH_MAX_INV,
    ASH_POSITION_LIMIT,
    DAY_LENGTH_TS,
    IPR,
    IPR_MAX_INV,
    IPR_POSITION_LIMIT,
    STATE_SCHEMA_VERSION,
    Trader,
    _pepper_min_inv_t,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_state(
    *,
    ash_bids: dict[int, int] | None = None,
    ash_asks: dict[int, int] | None = None,
    ipr_bids: dict[int, int] | None = None,
    ipr_asks: dict[int, int] | None = None,
    ash_pos: int = 0,
    ipr_pos: int = 0,
    timestamp: int = 0,
    trader_data: str = "",
    include_ash: bool = True,
    include_ipr: bool = True,
) -> TradingState:
    order_depths: dict[str, OrderDepth] = {}
    if include_ash:
        order_depths[ASH] = OrderDepth(
            buy_orders=dict(ash_bids or {}),
            sell_orders=dict(ash_asks or {}),
        )
    if include_ipr:
        order_depths[IPR] = OrderDepth(
            buy_orders=dict(ipr_bids or {}),
            sell_orders=dict(ipr_asks or {}),
        )
    return TradingState(
        traderData=trader_data,
        timestamp=timestamp,
        listings={},
        order_depths=order_depths,
        own_trades={},
        market_trades={},
        position={ASH: ash_pos, IPR: ipr_pos},
        observations=Observation(),
    )


def run_silent(state: TradingState):
    buf = io.StringIO()
    with redirect_stdout(buf):
        orders, conversions, td = Trader().run(state)
    return orders, conversions, td, buf.getvalue()


def osmium_td_no_tilt(best_bid: int, best_ask: int) -> str:
    mid = (best_bid + best_ask) / 2.0
    return json.dumps(
        {"osmium": {"prev_mid": mid}, "pepper": {}, "_v": STATE_SCHEMA_VERSION}
    )


# ---------------------------------------------------------------------------
# State serialization
# ---------------------------------------------------------------------------


class TestStateSerialization:
    def test_empty_traderdata_round_trip(self):
        state = make_state()
        _, _, td, _ = run_silent(state)
        parsed = json.loads(td)
        assert parsed["_v"] == STATE_SCHEMA_VERSION
        assert "osmium" in parsed and isinstance(parsed["osmium"], dict)
        assert "pepper" in parsed and isinstance(parsed["pepper"], dict)

    def test_malformed_traderdata_recovers(self):
        state = make_state(trader_data="{not valid json")
        _, _, td, _ = run_silent(state)
        parsed = json.loads(td)
        assert parsed["_v"] == STATE_SCHEMA_VERSION

    def test_state_persists_across_ticks(self):
        # Tick 1: no prev state. Tick 2: should see osmium.prev_mid etc.
        state1 = make_state(
            ash_bids={9996: 14}, ash_asks={10004: 14},
            ipr_bids={10996: 14}, ipr_asks={11004: 14},
        )
        _, _, td1, _ = run_silent(state1)
        parsed1 = json.loads(td1)
        assert "prev_mid" in parsed1["osmium"]
        assert "day_offset" in parsed1["pepper"]

        state2 = make_state(
            ash_bids={9998: 14}, ash_asks={10002: 14},
            ipr_bids={10998: 14}, ipr_asks={11002: 14},
            trader_data=td1,
        )
        _, _, td2, _ = run_silent(state2)
        parsed2 = json.loads(td2)
        assert parsed2["osmium"]["prev_mid"] == 10_000.0
        # day_offset persisted from tick 1 (inferred from mid 11000)
        assert parsed2["pepper"]["day_offset"] == parsed1["pepper"]["day_offset"]


# ---------------------------------------------------------------------------
# Presence / absence of products
# ---------------------------------------------------------------------------


class TestProductPresence:
    def test_both_products_present(self):
        state = make_state(
            ash_bids={9996: 14}, ash_asks={10004: 14},
            ipr_bids={10996: 14}, ipr_asks={11004: 14},
        )
        orders, _, _, _ = run_silent(state)
        assert ASH in orders
        assert IPR in orders

    def test_only_osmium_present(self):
        state = make_state(
            ash_bids={9996: 14}, ash_asks={10004: 14},
            include_ipr=False,
        )
        orders, _, _, _ = run_silent(state)
        assert ASH in orders
        assert IPR not in orders or orders[IPR] == []

    def test_only_pepper_present(self):
        state = make_state(
            ipr_bids={10996: 14}, ipr_asks={11004: 14},
            include_ash=False,
        )
        orders, _, _, _ = run_silent(state)
        assert IPR in orders
        assert ASH not in orders or orders[ASH] == []

    def test_neither_product_present(self):
        state = make_state(include_ash=False, include_ipr=False)
        orders, conversions, td, _ = run_silent(state)
        assert orders == {} or all(v == [] for v in orders.values())
        assert conversions == 0
        assert isinstance(td, str)


# ---------------------------------------------------------------------------
# Failure isolation
# ---------------------------------------------------------------------------


class TestFailureIsolation:
    def test_osmium_crash_does_not_break_pepper(self, monkeypatch):
        # Force OSMIUM handler to raise.
        def _boom(*args, **kwargs):
            raise ValueError("simulated osmium failure")

        monkeypatch.setattr(combined_mod, "_trade_osmium", _boom)

        state = make_state(
            ash_bids={9996: 14}, ash_asks={10004: 14},
            ipr_bids={10996: 14}, ipr_asks={11004: 14},
        )
        orders, _, _, stdout_capture = run_silent(state)
        # stdout carries the logger.flush JSON which embeds the log pane text.
        assert "[osmium.ERROR]" in stdout_capture
        assert "simulated osmium failure" in stdout_capture
        assert orders.get(ASH) == []
        # PEPPER ran normally.
        assert IPR in orders

    def test_pepper_crash_does_not_break_osmium(self, monkeypatch):
        def _boom(*args, **kwargs):
            raise RuntimeError("simulated pepper failure")

        monkeypatch.setattr(combined_mod, "_trade_pepper", _boom)

        state = make_state(
            ash_bids={9996: 14}, ash_asks={10004: 14},
            ipr_bids={10996: 14}, ipr_asks={11004: 14},
        )
        orders, _, _, stdout_capture = run_silent(state)
        assert "[pepper.ERROR]" in stdout_capture
        assert "simulated pepper failure" in stdout_capture
        assert orders.get(IPR) == []
        assert ASH in orders

    def test_both_handlers_succeed_no_error_log(self):
        state = make_state(
            ash_bids={9996: 14}, ash_asks={10004: 14},
            ipr_bids={10996: 14}, ipr_asks={11004: 14},
        )
        _, _, _, stdout_capture = run_silent(state)
        assert "[osmium.ERROR]" not in stdout_capture
        assert "[pepper.ERROR]" not in stdout_capture


# ---------------------------------------------------------------------------
# L1 asymmetric MAKE
# ---------------------------------------------------------------------------


class TestAsymmetricMake:
    """Each test flips L1_ASYM_MAKE and TILT_SIGN_GATE via monkeypatch."""

    def _run_osmium_only(self, *, prev_mid: float, bids, asks, l1_on: bool, gate: float,
                        monkeypatch):
        monkeypatch.setattr(combined_mod, "L1_ASYM_MAKE", l1_on)
        monkeypatch.setattr(combined_mod, "TILT_SIGN_GATE", gate)
        td = json.dumps(
            {"osmium": {"prev_mid": prev_mid}, "pepper": {}, "_v": STATE_SCHEMA_VERSION}
        )
        state = make_state(
            ash_bids=bids, ash_asks=asks, trader_data=td, include_ipr=False,
        )
        orders, _, _, _ = run_silent(state)
        return orders.get(ASH, [])

    def test_l1_off_is_symmetric(self, monkeypatch):
        # prev_mid much higher than current mid → strong positive tilt.
        # With L1 off, placement must stay symmetric (best_bid+1, best_ask-1).
        out = self._run_osmium_only(
            prev_mid=10_005.0, bids={9992: 14}, asks={10008: 14},
            l1_on=False, gate=0.5, monkeypatch=monkeypatch,
        )
        make_bids = [o for o in out if o.quantity > 0 and o.price not in {9992}]
        make_asks = [o for o in out if o.quantity < 0 and o.price not in {10008}]
        assert any(o.price == 9993 for o in make_bids), out
        assert any(o.price == 10007 for o in make_asks), out

    def test_tilt_below_gate_is_symmetric(self, monkeypatch):
        # prev_mid = mid → tilt = 0 < gate → symmetric regardless of L1.
        out = self._run_osmium_only(
            prev_mid=10_000.0, bids={9992: 14}, asks={10008: 14},
            l1_on=True, gate=0.5, monkeypatch=monkeypatch,
        )
        assert any(o.price == 9993 and o.quantity > 0 for o in out), out
        assert any(o.price == 10007 and o.quantity < 0 for o in out), out

    def test_positive_tilt_above_gate_asym(self, monkeypatch):
        # mid=9996 with prev=10000 → tilt = 0.4944*(10000-9996)=1.98 → capped to 1.
        # |tilt|=1 ≥ gate=0.5 → tight bid, join ask.
        out = self._run_osmium_only(
            prev_mid=10_000.0, bids={9992: 14}, asks={10000: 14},
            l1_on=True, gate=0.5, monkeypatch=monkeypatch,
        )
        make_orders = [
            o for o in out
            if not (o.quantity > 0 and o.price == 9992)
            and not (o.quantity < 0 and o.price == 10000)
        ]
        # Bid should be penny-improved (best_bid+1 = 9993).
        bid_prices = [o.price for o in make_orders if o.quantity > 0]
        ask_prices = [o.price for o in make_orders if o.quantity < 0]
        if bid_prices:
            assert 9993 in bid_prices, make_orders
        # Ask should join BBO (best_ask = 10000), NOT penny-improve to 9999.
        # Note: TAKE may also fire on 10000 if FV+1 is high enough; filter by quantity sign.
        # Accept: the asymmetric path must not emit an ask at 9999 (that's symmetric).
        assert 9999 not in ask_prices, (
            f"asym ask should join BBO, not penny-improve: {make_orders}"
        )

    def test_negative_tilt_above_gate_asym(self, monkeypatch):
        # mid=10004 with prev=10000 → tilt = 0.4944*(10000-10004)=-1.98 → capped to -1.
        # |tilt|=1 ≥ gate=0.5 → join bid, tight ask.
        out = self._run_osmium_only(
            prev_mid=10_000.0, bids={10000: 14}, asks={10008: 14},
            l1_on=True, gate=0.5, monkeypatch=monkeypatch,
        )
        make_orders = [
            o for o in out
            if not (o.quantity > 0 and o.price == 10000)
            and not (o.quantity < 0 and o.price == 10008)
        ]
        bid_prices = [o.price for o in make_orders if o.quantity > 0]
        ask_prices = [o.price for o in make_orders if o.quantity < 0]
        # Bid should join BBO (10000), NOT penny-improve to 10001.
        assert 10001 not in bid_prices, (
            f"asym bid should join BBO, not penny-improve: {make_orders}"
        )
        # Ask should penny-improve (best_ask-1 = 10007).
        if ask_prices:
            assert 10007 in ask_prices, make_orders

    def test_one_tick_wall_falls_back_safely(self, monkeypatch):
        # If best_bid+1 == best_ask (and we'd try to cross), placement must clamp.
        out = self._run_osmium_only(
            prev_mid=10_000.0, bids={9999: 14}, asks={10000: 14},
            l1_on=True, gate=0.0,  # force L1 even at tiny tilt
            monkeypatch=monkeypatch,
        )
        # Invariant: no emitted order pair should have bid ≥ ask.
        for o in out:
            for o2 in out:
                if o is o2:
                    continue
                if o.quantity > 0 and o2.quantity < 0:
                    assert o.price < o2.price, f"crossed: {o} / {o2}"


# ---------------------------------------------------------------------------
# Partial-fill / position-limit safety (ported from OSMIUM suite)
# ---------------------------------------------------------------------------


class TestCapacityGuards:
    def test_cumulative_buy_osmium(self):
        remaining = 5
        position = ASH_MAX_INV - remaining
        td = osmium_td_no_tilt(best_bid=9993, best_ask=10007)
        state = make_state(
            ash_bids={9993: 14},
            ash_asks={10007: 14, 9997: 30, 9996: 30},
            ash_pos=position, trader_data=td,
            include_ipr=False,
        )
        orders, _, _, _ = run_silent(state)
        total_buy_qty = sum(o.quantity for o in orders.get(ASH, []) if o.quantity > 0)
        assert total_buy_qty <= remaining, (
            f"osmium buy qty {total_buy_qty} > cap {remaining}"
        )

    def test_cumulative_sell_osmium(self):
        remaining = 3
        position = -(ASH_MAX_INV - remaining)
        td = osmium_td_no_tilt(best_bid=9993, best_ask=10007)
        state = make_state(
            ash_bids={9993: 14, 10003: 30, 10004: 30},
            ash_asks={10007: 14},
            ash_pos=position, trader_data=td,
            include_ipr=False,
        )
        orders, _, _, _ = run_silent(state)
        total_sell_qty = sum(-o.quantity for o in orders.get(ASH, []) if o.quantity < 0)
        assert total_sell_qty <= remaining

    def test_full_backtest_never_breaches_position_limits(self):
        from src.backtester import BacktestConfig, BacktestEngine

        config = BacktestConfig(fill_model="intercept", data_dir="data/raw/round-1")
        engine = BacktestEngine(config)
        for day in (-2, -1, 0):
            log = engine.run(Trader(), round_num=1, day=day)
            for ev in log.events:
                assert abs(ev.position.get(ASH, 0)) <= ASH_POSITION_LIMIT
                assert abs(ev.position.get(IPR, 0)) <= IPR_POSITION_LIMIT


# ---------------------------------------------------------------------------
# Integration + baseline regression
# ---------------------------------------------------------------------------


class TestIntegration:
    def test_day0_baseline_combined(self):
        from src.backtester import BacktestConfig, BacktestEngine

        config = BacktestConfig(fill_model="intercept", data_dir="data/raw/round-1")
        engine = BacktestEngine(config)
        log = engine.run(Trader(), round_num=1, day=0)
        last = log.events[-1]
        assert last.position.get(ASH, 0) == 0, "OSMIUM should be flat"
        assert abs(last.position.get(IPR, 0)) <= IPR_POSITION_LIMIT
        assert last.pnl.get(ASH, 0.0) > 0, f"OSMIUM PnL not positive: {last.pnl}"
        assert last.pnl.get(IPR, 0.0) > 0, f"PEPPER PnL not positive: {last.pnl}"

    def test_osmium_pnl_matches_shipped_within_tolerance(self):
        from src.backtester import BacktestConfig, BacktestEngine
        from strategies.round1_osmium_submit import Trader as ShippedOsmium

        config = BacktestConfig(fill_model="intercept", data_dir="data/raw/round-1")
        engine = BacktestEngine(config)
        log_combined = engine.run(Trader(), round_num=1, day=0)
        log_shipped = engine.run(ShippedOsmium(), round_num=1, day=0)
        combined_pnl = log_combined.events[-1].pnl.get(ASH, 0.0)
        shipped_pnl = log_shipped.events[-1].pnl.get(ASH, 0.0)
        assert abs(combined_pnl - shipped_pnl) <= 100.0, (
            f"OSMIUM PnL drift: combined={combined_pnl} shipped={shipped_pnl}"
        )

    def test_pepper_pnl_matches_shipped_within_tolerance(self):
        # The shipped pepper submission imports `datamodel`, which is unavailable
        # locally. Instead, run the combined module twice with identical seeds
        # and assert the PEPPER PnL reproduces within tolerance across runs
        # (determinism check — protects the baseline assumption).
        from src.backtester import BacktestConfig, BacktestEngine

        config = BacktestConfig(fill_model="intercept", data_dir="data/raw/round-1")
        engine = BacktestEngine(config)
        log_a = engine.run(Trader(), round_num=1, day=0)
        log_b = engine.run(Trader(), round_num=1, day=0)
        a = log_a.events[-1].pnl.get(IPR, 0.0)
        b = log_b.events[-1].pnl.get(IPR, 0.0)
        assert abs(a - b) <= 100.0, f"PEPPER PnL non-deterministic: {a} vs {b}"
        # Also sanity-check the number is in the expected ballpark.
        # Shipped wider-variant projection: ~$80K for day 0. Allow wide tolerance.
        assert a > 40_000, f"PEPPER day-0 PnL {a} too low"


# ---------------------------------------------------------------------------
# Generated variants
# ---------------------------------------------------------------------------


class TestDynamicMinInv:
    """Tests for _pepper_min_inv_t and its variant knobs."""

    def _patch(self, monkeypatch, K: int, floor: int):
        monkeypatch.setattr(combined_mod, "IPR_DECAY_K", K)
        monkeypatch.setattr(combined_mod, "IPR_MIN_INV_FLOOR", floor)

    def test_flat_mode_all_day(self, monkeypatch):
        self._patch(monkeypatch, K=0, floor=70)
        for t in (0, 1_000, 500_000, 1_000_000, 1_500_000):
            assert _pepper_min_inv_t(t) == 70

    def test_steep_decay_shape(self, monkeypatch):
        self._patch(monkeypatch, K=30, floor=50)
        assert _pepper_min_inv_t(0) == 80
        assert _pepper_min_inv_t(500_000) == 65
        assert _pepper_min_inv_t(1_000_000) == 50

    def test_gentle_and_mid_shapes(self, monkeypatch):
        self._patch(monkeypatch, K=10, floor=50)
        assert _pepper_min_inv_t(0) == 60
        assert _pepper_min_inv_t(1_000_000) == 50
        self._patch(monkeypatch, K=20, floor=50)
        assert _pepper_min_inv_t(0) == 70
        assert _pepper_min_inv_t(500_000) == 60

    def test_peak_headroom_capped(self, monkeypatch):
        # K=50 exceeds MAX_INV-FLOOR=20, should cap.
        self._patch(monkeypatch, K=50, floor=60)
        assert _pepper_min_inv_t(0) == 80  # floor + min(50, 20) = 80
        assert _pepper_min_inv_t(1_000_000) == 60

    def test_post_day_clamps_to_floor(self, monkeypatch):
        self._patch(monkeypatch, K=30, floor=50)
        assert _pepper_min_inv_t(1_500_000) == 50
        assert _pepper_min_inv_t(2_000_000) == 50

    def test_integration_dyn_steep_day0(self, monkeypatch):
        """With dyn_steep applied, PEPPER backtest still terminates flat-ish and
        produces positive PnL. Not comparing to baseline here — variant A/B
        happens on the portal."""
        from src.backtester import BacktestConfig, BacktestEngine

        self._patch(monkeypatch, K=30, floor=50)
        config = BacktestConfig(fill_model="intercept", data_dir="data/raw/round-1")
        engine = BacktestEngine(config)
        log = engine.run(Trader(), round_num=1, day=0)
        last = log.events[-1]
        assert last.pnl.get(IPR, 0.0) > 0, (
            f"dyn_steep PEPPER PnL not positive: {last.pnl.get(IPR, 0.0)}"
        )
        assert abs(last.position.get(IPR, 0)) <= IPR_POSITION_LIMIT

    def test_flat_70_day0_regression(self, monkeypatch):
        """flat_70 variant should recover the historical-portal-peak behavior.
        We don't have a cent-level baseline locally (shipped was flat-65), but
        PEPPER PnL in flat_70 must be within expected range."""
        from src.backtester import BacktestConfig, BacktestEngine

        self._patch(monkeypatch, K=0, floor=70)
        config = BacktestConfig(fill_model="intercept", data_dir="data/raw/round-1")
        engine = BacktestEngine(config)
        log = engine.run(Trader(), round_num=1, day=0)
        last = log.events[-1]
        pepper_pnl = last.pnl.get(IPR, 0.0)
        # Expected PEPPER day-0 PnL (wide variant projection was $80K-ish per doc).
        assert pepper_pnl > 40_000, f"flat_70 PEPPER day-0 PnL {pepper_pnl} too low"


class TestSessionReset:
    """The handler must reset per-day state when timestamp regresses
    (new day with stale traderData)."""

    def test_pepper_day_offset_reinferred_on_new_day(self):
        """Day 1 training: infer offset=2 (mid ~12000). Day 2 live: mid ~13000,
        timestamp restarts from 0. Must re-infer offset=3, not reuse 2."""
        # Tick 1: training day 0 (mid 12000 → offset 2).
        state1 = make_state(
            ipr_bids={11_998: 14}, ipr_asks={12_002: 14},
            include_ash=False, timestamp=5_000,
        )
        _, _, td1, _ = run_silent(state1)
        parsed1 = json.loads(td1)
        assert parsed1["pepper"]["day_offset"] == 2
        assert parsed1["pepper"]["last_timestamp"] == 5_000

        # Tick 2: live day 1 (mid 13000 → offset 3), timestamp restarts.
        state2 = make_state(
            ipr_bids={12_998: 14}, ipr_asks={13_002: 14},
            include_ash=False, timestamp=0, trader_data=td1,
        )
        _, _, td2, _ = run_silent(state2)
        parsed2 = json.loads(td2)
        assert parsed2["pepper"]["day_offset"] == 3, (
            f"stale day_offset NOT cleared: {parsed2}"
        )

    def test_osmium_degraded_mode_clears_on_new_day(self):
        """Stale degraded_mode=True from previous day must not persist."""
        # First tick: inject stale state.
        td = json.dumps({
            "osmium": {
                "last_timestamp": 999_500,
                "degraded_mode": True,
                "degraded_ticks": 800,
                "ewma_mid": 10_008.0,
                "prev_mid": 10_007.0,
                "collapse_ticks": 0,
                "vg_count": 10,
            },
            "pepper": {},
            "_v": STATE_SCHEMA_VERSION,
        })
        # New day starts — timestamp = 0.
        state = make_state(
            ash_bids={9_996: 14}, ash_asks={10_004: 14},
            include_ipr=False, timestamp=0, trader_data=td,
        )
        _, _, td2, _ = run_silent(state)
        parsed = json.loads(td2)
        # degraded_mode should be wiped by session reset.
        assert parsed["osmium"].get("degraded_mode") is not True, (
            f"degraded_mode persisted across day boundary: {parsed['osmium']}"
        )
        # degraded_ticks starts fresh (0 or 1 depending on first-tick behavior).
        assert parsed["osmium"].get("degraded_ticks", 0) < 50

    def test_pepper_breaker_ticks_cleared_on_new_day(self, monkeypatch):
        """Stale breaker_ticks=49 from previous day should not fire the
        breaker on tick 1 of a new day."""
        monkeypatch.setattr(combined_mod, "IPR_CIRCUIT_BREAKER", True)
        monkeypatch.setattr(combined_mod, "IPR_BREAKER_HOLD_TICKS", 50)
        td = json.dumps({
            "osmium": {},
            "pepper": {
                "last_timestamp": 999_800,
                "day_offset": 2,
                "ewma_fv_dev": 50.0,
                "breaker_ticks": 49,
                "breaker_active": False,
            },
            "_v": STATE_SCHEMA_VERSION,
        })
        state = make_state(
            ipr_bids={12_998: 14}, ipr_asks={13_002: 14},
            include_ash=False, timestamp=0, trader_data=td,
        )
        _, _, td2, _ = run_silent(state)
        parsed = json.loads(td2)
        # Session reset must have cleared breaker_ticks.
        assert parsed["pepper"].get("breaker_ticks", 0) == 0
        assert parsed["pepper"].get("breaker_active") is False

    def test_monotone_timestamp_preserves_state(self):
        """Within a single day, state must NOT be reset."""
        # Tick 1
        state1 = make_state(
            ash_bids={9_996: 14}, ash_asks={10_004: 14},
            ipr_bids={11_998: 14}, ipr_asks={12_002: 14},
            timestamp=100,
        )
        _, _, td1, _ = run_silent(state1)
        parsed1 = json.loads(td1)
        prev_mid_1 = parsed1["osmium"]["prev_mid"]
        day_offset_1 = parsed1["pepper"]["day_offset"]

        # Tick 2 — higher timestamp, same session, state should evolve, not reset.
        state2 = make_state(
            ash_bids={9_998: 14}, ash_asks={10_002: 14},
            ipr_bids={11_999: 14}, ipr_asks={12_001: 14},
            timestamp=200, trader_data=td1,
        )
        _, _, td2, _ = run_silent(state2)
        parsed2 = json.loads(td2)
        assert parsed2["pepper"]["day_offset"] == day_offset_1  # preserved
        # prev_mid updated (not reset to None and re-inferred).
        assert parsed2["osmium"]["prev_mid"] == 10_000.0
        # Can't equal prev tick's prev_mid exactly; just verify it exists.
        assert "prev_mid" in parsed2["osmium"]


class TestCircuitBreaker:
    """Tests for the PEPPER circuit breaker (off-by-default safety layer)."""

    def test_breaker_off_no_order_change(self, monkeypatch):
        """When the breaker is disabled, orders must not differ from the
        pre-breaker implementation (telemetry may still run)."""
        monkeypatch.setattr(combined_mod, "IPR_CIRCUIT_BREAKER", False)
        state = make_state(
            ipr_bids={10996: 14}, ipr_asks={11004: 14}, ipr_pos=0,
            include_ash=False,
        )
        orders, _, td, _ = run_silent(state)
        # Penny-improve bid at 10997 should appear.
        ipr_orders = orders.get(IPR, [])
        bids = [o for o in ipr_orders if o.quantity > 0]
        assert any(o.price == 10997 for o in bids), ipr_orders
        # EWMA telemetry populated even when breaker disabled.
        parsed = json.loads(td)
        assert "ewma_fv_dev" in parsed["pepper"]

    def test_breaker_activates_under_sustained_drift(self, monkeypatch):
        """Inject a long observation window well above threshold; breaker
        should activate after HOLD_TICKS steps and suppress TAKE."""
        monkeypatch.setattr(combined_mod, "IPR_CIRCUIT_BREAKER", True)
        monkeypatch.setattr(combined_mod, "IPR_BREAKER_THRESHOLD", 5.0)
        monkeypatch.setattr(combined_mod, "IPR_BREAKER_HOLD_TICKS", 2)
        monkeypatch.setattr(combined_mod, "IPR_BREAKER_EWMA_ALPHA", 0.5)

        # Mid wildly above linear_FV — force sustained high deviation.
        # FV(day=0, ts=0) = 10_000, so mid=10_100 gives dev=100 >> threshold.
        pepper_state = {"day_offset": 0, "ewma_fv_dev": 100.0, "breaker_ticks": 10}
        td = json.dumps(
            {"osmium": {}, "pepper": pepper_state, "_v": STATE_SCHEMA_VERSION}
        )
        state = make_state(
            ipr_bids={10_098: 14}, ipr_asks={10_102: 14},  # mid 10_100, way above FV
            ipr_pos=0, timestamp=1_000, trader_data=td,
            include_ash=False,
        )
        orders, _, td2, stdout = run_silent(state)
        parsed = json.loads(td2)
        assert parsed["pepper"]["breaker_active"] is True
        # TAKE suppressed: no buy order even though asks exist.
        ipr_orders = orders.get(IPR, [])
        # Any emitted order should be a MAKE (penny-improve-joined) not a TAKE.
        # With mid >> FV, TAKE-sell would ordinarily fire on bids ≥ FV. Breaker
        # must suppress all TAKE.
        # Simpler assertion: no trades at the bid/ask (takes), only join/penny.
        take_buy_prices = {10_098, 10_102}  # best_bid and best_ask (unchanged)
        # Under breaker, MAKE joins BBO (no penny-improve): bid at 10_098, ask at 10_102.
        # TAKE-buy would lift ask 10_102 — that's allowed only under non-breaker.
        # So presence of ANY buy order at 10_102 would indicate TAKE fired.
        take_triggered = any(o.price == 10_102 and o.quantity > 0 for o in ipr_orders)
        assert not take_triggered, (
            f"breaker should have suppressed TAKE-buy at 10_102: {ipr_orders}"
        )

    def test_breaker_counter_resets_below_threshold(self, monkeypatch):
        """If EWMA drops below threshold, counter must reset to 0."""
        monkeypatch.setattr(combined_mod, "IPR_CIRCUIT_BREAKER", True)
        monkeypatch.setattr(combined_mod, "IPR_BREAKER_THRESHOLD", 30.0)
        monkeypatch.setattr(combined_mod, "IPR_BREAKER_HOLD_TICKS", 50)
        monkeypatch.setattr(combined_mod, "IPR_BREAKER_EWMA_ALPHA", 1.0)  # immediate

        pepper_state = {"day_offset": 0, "ewma_fv_dev": 50.0, "breaker_ticks": 49}
        td = json.dumps(
            {"osmium": {}, "pepper": pepper_state, "_v": STATE_SCHEMA_VERSION}
        )
        # Normal mid close to FV → abs_dev small → EWMA collapses.
        state = make_state(
            ipr_bids={9_998: 14}, ipr_asks={10_002: 14},  # mid 10_000 = FV at day=0, ts=1000
            ipr_pos=0, timestamp=1_000, trader_data=td,
            include_ash=False,
        )
        _, _, td2, _ = run_silent(state)
        parsed = json.loads(td2)
        assert parsed["pepper"]["breaker_ticks"] == 0
        assert parsed["pepper"]["breaker_active"] is False


class TestGeneratedVariants:
    def test_generated_baseline_runs_against_synthetic_state(self):
        module = importlib.import_module(
            "strategies.generated.combined_baseline"
        )
        trader = module.Trader()
        state = TradingState(
            traderData="",
            timestamp=0,
            listings={},
            order_depths={
                module.ASH: OrderDepth(buy_orders={9993: 14}, sell_orders={10007: 14}),
                module.IPR: OrderDepth(buy_orders={10996: 14}, sell_orders={11004: 14}),
            },
            own_trades={},
            market_trades={},
            position={module.ASH: 0, module.IPR: 0},
            observations=Observation(),
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            orders, conversions, td = trader.run(state)
        assert isinstance(orders, dict)
        assert isinstance(conversions, int)
        assert isinstance(td, str)

    def test_generated_baseline_backtest_matches_template(self):
        from src.backtester import BacktestConfig, BacktestEngine

        module = importlib.import_module(
            "strategies.generated.combined_baseline"
        )
        config = BacktestConfig(fill_model="intercept", data_dir="data/raw/round-1")
        engine = BacktestEngine(config)
        log_generated = engine.run(module.Trader(), round_num=1, day=0)
        log_template = engine.run(Trader(), round_num=1, day=0)
        for sym in (ASH, IPR):
            g = log_generated.events[-1].pnl.get(sym, 0.0)
            t = log_template.events[-1].pnl.get(sym, 0.0)
            assert abs(g - t) <= 0.01, (
                f"{sym}: generated={g} template={t}"
            )


# ---------------------------------------------------------------------------
# R2 lift stack — PEPPER no-unwind (§1.5-1.7)
# ---------------------------------------------------------------------------


class TestPepperNoUnwind:
    """IPR_NO_UNWIND=True should skip the unwind path and keep MM quoting to EOD."""

    def test_unwind_active_by_default_at_980k(self, monkeypatch):
        # Regression: default (IPR_NO_UNWIND=False) still unwinds near EOD.
        monkeypatch.setattr(combined_mod, "IPR_NO_UNWIND", False)
        state = make_state(
            ash_bids={9996: 14}, ash_asks={10004: 14},
            ipr_bids={10996: 14}, ipr_asks={11004: 14},
            ipr_pos=75, timestamp=980_000,
        )
        orders, _, _, _ = run_silent(state)
        ipr_orders = orders.get(IPR, [])
        # Unwind mode sells to flat → expect at least one sell of positive size.
        sells = [o for o in ipr_orders if o.quantity < 0]
        assert sells, "default (IPR_NO_UNWIND=False) should emit unwind sells"

    def test_no_unwind_keeps_making_at_980k(self, monkeypatch):
        # With NO_UNWIND=True, at t=980k and pos=75, we should emit MAKE quotes,
        # NOT IOC flatten. That means bid side may be suppressed (at cap) but
        # sell side should be a small MM quote size, not a full flatten sweep.
        monkeypatch.setattr(combined_mod, "IPR_NO_UNWIND", True)
        state = make_state(
            ash_bids={9996: 14}, ash_asks={10004: 14},
            ipr_bids={10996: 14}, ipr_asks={11004: 14},
            ipr_pos=75, timestamp=980_000,
        )
        orders, _, _, _ = run_silent(state)
        ipr_orders = orders.get(IPR, [])
        # Should still be MM-quoting: sell size should be MM size (not -75).
        for o in ipr_orders:
            assert abs(o.quantity) < 75, (
                f"NO_UNWIND=True should not flatten: got order qty={o.quantity}"
            )

    def test_no_unwind_at_min_inv_no_sell_emitted(self, monkeypatch):
        # With NO_UNWIND=True and position at min_inv cap (no sell capacity),
        # should not emit a sell order.
        monkeypatch.setattr(combined_mod, "IPR_NO_UNWIND", True)
        # At t=0, min_inv_t == IPR_MIN_INV_FLOOR (flat mode). pos at -min_inv means
        # remaining_sell = max(0, pos - min_inv_t) = max(0, -70 - (-70)) = 0.
        state = make_state(
            ipr_bids={10996: 14}, ipr_asks={11004: 14},
            ipr_pos=-70, timestamp=0,
        )
        orders, _, _, _ = run_silent(state)
        # No sell capacity → only buy orders (or nothing) allowed.
        sells = [o for o in orders.get(IPR, []) if o.quantity < 0]
        assert not sells, f"at -min_inv cap with NO_UNWIND should emit no sells: {sells}"


# ---------------------------------------------------------------------------
# R2 lift stack — OSMIUM inventory-conditional EDGE (§2.6-2.9)
# ---------------------------------------------------------------------------


class TestOsmiumEffectiveEdge:
    """`ASH_INVENTORY_EDGE_SCALING` gates TAKE edge as a function of |position|."""

    def test_none_mode_returns_constant_edge(self, monkeypatch):
        monkeypatch.setattr(combined_mod, "ASH_INVENTORY_EDGE_SCALING", "none")
        base = combined_mod.ASH_EDGE_MIN_TAKE
        for pos in [-80, -40, 0, 40, 80]:
            assert combined_mod._osmium_effective_edge(pos) == float(base)

    def test_linear_mode_key_positions(self, monkeypatch):
        monkeypatch.setattr(combined_mod, "ASH_INVENTORY_EDGE_SCALING", "linear")
        base = combined_mod.ASH_EDGE_MIN_TAKE  # 2
        max_inv = combined_mod.ASH_MAX_INV     # 80
        # pos=0 → full edge
        assert combined_mod._osmium_effective_edge(0) == pytest.approx(base)
        # pos=40 → half edge
        assert combined_mod._osmium_effective_edge(40) == pytest.approx(base * 0.5)
        # pos=80 → zero edge
        assert combined_mod._osmium_effective_edge(max_inv) == pytest.approx(0.0)
        # pos=-80 → symmetric, zero edge
        assert combined_mod._osmium_effective_edge(-max_inv) == pytest.approx(0.0)
        # pos=60 → edge=0.5
        assert combined_mod._osmium_effective_edge(60) == pytest.approx(0.5)

    def test_linear_at_cap_enables_take_at_fv(self, monkeypatch):
        """At pos=+MAX_INV, edge=0: should sell even at exactly FV (10_000)."""
        monkeypatch.setattr(combined_mod, "ASH_INVENTORY_EDGE_SCALING", "linear")
        # Book with a bid sitting exactly at FV. Under "none" (edge=2) this bid
        # would NOT be taken (10_000 < FV+2 = 10_002). Under "linear" at cap it
        # SHOULD be taken (10_000 >= FV+0).
        state = make_state(
            ash_bids={10_000: 20, 9996: 14}, ash_asks={10_004: 14},
            ash_pos=80, timestamp=0,
            trader_data=osmium_td_no_tilt(9_998, 10_002),  # prior mid = 10_000
        )
        orders, _, _, _ = run_silent(state)
        ash_orders = orders.get(ASH, [])
        sells_at_fv = [o for o in ash_orders if o.quantity < 0 and o.price == 10_000]
        assert sells_at_fv, (
            f"linear mode at +MAX_INV should sell at FV: got {ash_orders}"
        )

    def test_none_mode_regression_does_not_take_at_fv(self, monkeypatch):
        """Regression: default 'none' mode at cap should NOT sell at FV (needs FV+2)."""
        monkeypatch.setattr(combined_mod, "ASH_INVENTORY_EDGE_SCALING", "none")
        state = make_state(
            ash_bids={10_000: 20, 9996: 14}, ash_asks={10_004: 14},
            ash_pos=80, timestamp=0,
            trader_data=osmium_td_no_tilt(9_998, 10_002),
        )
        orders, _, _, _ = run_silent(state)
        ash_orders = orders.get(ASH, [])
        # Under "none" edge=2, sell_threshold = FV+2 = 10_002; 10_000 is below it.
        sells_at_fv = [o for o in ash_orders if o.quantity < 0 and o.price == 10_000]
        assert not sells_at_fv, (
            f"none mode should NOT sell at FV: got {sells_at_fv}"
        )

    def test_linear_symmetric_negative_position(self, monkeypatch):
        """pos=-60 should give edge=0.5 (symmetric via abs)."""
        monkeypatch.setattr(combined_mod, "ASH_INVENTORY_EDGE_SCALING", "linear")
        assert combined_mod._osmium_effective_edge(-60) == pytest.approx(0.5)
        assert combined_mod._osmium_effective_edge(-72) == pytest.approx(0.2)

    def test_linear_degraded_mode_still_skips_take(self, monkeypatch):
        """Even with edge=0 at cap, anchor_degraded=True should skip TAKE entirely."""
        monkeypatch.setattr(combined_mod, "ASH_INVENTORY_EDGE_SCALING", "linear")
        # Force degraded mode: set ewma far from anchor via traderData.
        bad_td = json.dumps({
            "osmium": {
                "prev_mid": 10_000.0,
                "ewma_mid": 10_050.0,  # way past ANCHOR_DRIFT_MAX
                "degraded_ticks": 100,  # above ASH_DEGRADE_TICKS (50)
            },
            "pepper": {},
            "_v": STATE_SCHEMA_VERSION,
        })
        state = make_state(
            ash_bids={10_000: 20, 9996: 14}, ash_asks={10_004: 14},
            ash_pos=80, timestamp=0,
            trader_data=bad_td,
        )
        orders, _, _, _ = run_silent(state)
        ash_orders = orders.get(ASH, [])
        # In degraded mode, TAKE phase should be skipped - no sell at 10_000
        # even though linear+cap would normally allow FV sells.
        sells_at_fv = [o for o in ash_orders if o.quantity < 0 and o.price == 10_000]
        assert not sells_at_fv, (
            f"degraded mode should skip TAKE regardless of edge scaling: {sells_at_fv}"
        )


# ---------------------------------------------------------------------------
# R2 lift-v2 — OSMIUM tilted analytically-optimal maker
# ---------------------------------------------------------------------------


class TestOsmiumAnchorConstantMaker:
    """`ASH_MAKER_MODE = 'anchor_constant'` replaces penny-improve with Ahuja-style quotes."""

    def test_default_penny_improve_unchanged(self, monkeypatch):
        """Regression: default maker mode produces the same quotes as shipped."""
        # Wide spread book so MAKE is active.
        state = make_state(
            ash_bids={9990: 14}, ash_asks={10010: 14},
            ash_pos=0, timestamp=1000,
            trader_data=osmium_td_no_tilt(9990, 10010),
        )
        orders, _, _, _ = run_silent(state)
        ash_orders = orders.get(ASH, [])
        make_orders = [o for o in ash_orders if 9991 <= o.price <= 10009]
        bids = [o for o in make_orders if o.quantity > 0]
        asks = [o for o in make_orders if o.quantity < 0]
        # Penny-improve: bid = 9991, ask = 10009
        assert any(o.price == 9991 for o in bids), f"expected penny-improve bid: {bids}"
        assert any(o.price == 10009 for o in asks), f"expected penny-improve ask: {asks}"

    def test_anchor_constant_flat_position(self, monkeypatch):
        """pos=0, no tilt, wide market spread → quotes at anchor ± OPTIMAL_HALF_SPREAD."""
        monkeypatch.setattr(combined_mod, "ASH_MAKER_MODE", "anchor_constant")
        # Wide market so anchor quotes sit inside the wall
        state = make_state(
            ash_bids={9990: 14}, ash_asks={10010: 14},
            ash_pos=0, timestamp=1000,
            trader_data=osmium_td_no_tilt(9990, 10010),
        )
        orders, _, _, _ = run_silent(state)
        ash_orders = orders.get(ASH, [])
        make_bids = [o for o in ash_orders if o.quantity > 0 and o.price > 9990]
        make_asks = [o for o in ash_orders if o.quantity < 0 and o.price < 10010]
        # Expected: bid = 9998, ask = 10002 (anchor 10000 ± half-spread 2)
        assert any(o.price == 9998 for o in make_bids), f"bid not at anchor-constant: {make_bids}"
        assert any(o.price == 10002 for o in make_asks), f"ask not at anchor-constant: {make_asks}"

    def test_anchor_constant_inventory_skew(self, monkeypatch):
        """pos=+40 should shift center down by skew*ratio*half_spread ≈ 0.5 tick."""
        monkeypatch.setattr(combined_mod, "ASH_MAKER_MODE", "anchor_constant")
        state = make_state(
            ash_bids={9990: 14}, ash_asks={10010: 14},
            ash_pos=40, timestamp=1000,
            trader_data=osmium_td_no_tilt(9990, 10010),
        )
        orders, _, _, _ = run_silent(state)
        ash_orders = orders.get(ASH, [])
        # center = 10000 − ASH_SKEW_INTENSITY * (40/80) * 2 ≈ 10000 − 0.506
        # round(center - 2) = round(9997.49) = 9997
        # round(center + 2) = round(10001.49) = 10001
        make_bids = [o.price for o in ash_orders if o.quantity > 0 and 9990 < o.price < 10010]
        make_asks = [o.price for o in ash_orders if o.quantity < 0 and 9990 < o.price < 10010]
        # Must NOT be the penny-improve values (9991, 10009)
        assert 9991 not in make_bids, f"anchor_constant should not produce 9991: {make_bids}"
        assert 10009 not in make_asks, f"anchor_constant should not produce 10009: {make_asks}"
        # Should be close to 9997/10001
        assert any(9996 <= p <= 9998 for p in make_bids), f"bid near anchor-skew: {make_bids}"
        assert any(10001 <= p <= 10003 for p in make_asks), f"ask near anchor-skew: {make_asks}"

    def test_anchor_constant_wall_clamp_tight_spread(self, monkeypatch):
        """When market spread < 2*half_spread, optimal quote sits BEHIND the wall.

        The clamp should pull the quote back to `best_ask-1` / `best_bid+1` so
        we still have fillable quotes.
        """
        monkeypatch.setattr(combined_mod, "ASH_MAKER_MODE", "anchor_constant")
        # Tight market: best_bid=9999, best_ask=10001 (spread=2). Anchor-constant
        # would give bid=9998, ask=10002 — both BEHIND the wall. Clamp pulls in.
        state = make_state(
            ash_bids={9999: 14}, ash_asks={10001: 14},
            ash_pos=0, timestamp=1000,
            trader_data=osmium_td_no_tilt(9999, 10001),
        )
        orders, _, _, _ = run_silent(state)
        ash_orders = orders.get(ASH, [])
        # Quotes must not cross the market: bid < 10001, ask > 9999.
        for o in ash_orders:
            if o.quantity > 0:
                assert o.price < 10001, f"buy crossed market: {o}"
            elif o.quantity < 0:
                assert o.price > 9999, f"sell crossed market: {o}"


class TestOsmiumNarrowingDetector:
    """In-handler narrowing detector + decaying tilt state."""

    def test_detector_fires_on_bid_narrowing(self):
        depth = combined_mod.OrderDepth(
            buy_orders={9998: 10, 9995: 20}, sell_orders={10005: 14}
        )
        # prev_best_bid = 9995, now best_bid = 9998 (up 3 ticks > MIN_DELTA=1)
        # prev wall 9995 still in depth.buy_orders → event fires
        fired = combined_mod._osmium_detect_narrowing(
            depth, best_bid=9998, best_ask=10005, prev_best_bid=9995, prev_best_ask=10005
        )
        assert fired, "bid narrowing with wall persisting should fire"

    def test_detector_fires_on_ask_narrowing(self):
        depth = combined_mod.OrderDepth(
            buy_orders={9995: 14}, sell_orders={10002: 10, 10005: 20}
        )
        # prev_best_ask=10005 → curr=10002 (down 3). Prev wall 10005 still present.
        fired = combined_mod._osmium_detect_narrowing(
            depth, best_bid=9995, best_ask=10002, prev_best_bid=9995, prev_best_ask=10005
        )
        assert fired, "ask narrowing with wall persisting should fire"

    def test_detector_skips_when_wall_vanishes(self):
        depth = combined_mod.OrderDepth(
            buy_orders={9998: 10}, sell_orders={10005: 14}  # 9995 NOT present
        )
        fired = combined_mod._osmium_detect_narrowing(
            depth, best_bid=9998, best_ask=10005, prev_best_bid=9995, prev_best_ask=10005
        )
        assert not fired, "wall-shift (not narrowing) should not fire"

    def test_detector_skips_on_one_tick_move(self):
        depth = combined_mod.OrderDepth(
            buy_orders={9996: 10, 9995: 20}, sell_orders={10005: 14}
        )
        # Move of only 1 tick — below MIN_DELTA=1 threshold (strict >)
        fired = combined_mod._osmium_detect_narrowing(
            depth, best_bid=9996, best_ask=10005, prev_best_bid=9995, prev_best_ask=10005
        )
        assert not fired, "1-tick move should not fire (threshold is strict >)"

    def test_detector_skips_when_prev_unknown(self):
        depth = combined_mod.OrderDepth(
            buy_orders={9998: 10}, sell_orders={10005: 14}
        )
        fired = combined_mod._osmium_detect_narrowing(
            depth, best_bid=9998, best_ask=10005, prev_best_bid=None, prev_best_ask=None
        )
        assert not fired, "first tick (no prev state) should not fire"


class TestOsmiumNarrowingTilt:
    """Tilt decay, magnitude cap, composition with both maker modes."""

    def test_tilt_zero_when_disabled(self, monkeypatch):
        monkeypatch.setattr(combined_mod, "ASH_NARROWING_TILT_ENABLED", False)
        state = {"tilt_ticks_remaining": 5}  # active state
        # Even with active state, disabled flag zeroes it out.
        assert combined_mod._osmium_compute_narrowing_tilt(state) == 0.0

    def test_tilt_full_magnitude_on_event(self, monkeypatch):
        monkeypatch.setattr(combined_mod, "ASH_NARROWING_TILT_ENABLED", True)
        monkeypatch.setattr(combined_mod, "ASH_NARROWING_TILT_MAGNITUDE", 1.0)
        monkeypatch.setattr(combined_mod, "ASH_NARROWING_TILT_DECAY_TICKS", 5)
        monkeypatch.setattr(combined_mod, "ASH_OPTIMAL_HALF_SPREAD", 2)
        state = {"tilt_ticks_remaining": 5}
        assert combined_mod._osmium_compute_narrowing_tilt(state) == pytest.approx(-1.0)

    def test_tilt_linear_decay(self, monkeypatch):
        monkeypatch.setattr(combined_mod, "ASH_NARROWING_TILT_ENABLED", True)
        monkeypatch.setattr(combined_mod, "ASH_NARROWING_TILT_MAGNITUDE", 1.0)
        monkeypatch.setattr(combined_mod, "ASH_NARROWING_TILT_DECAY_TICKS", 5)
        monkeypatch.setattr(combined_mod, "ASH_OPTIMAL_HALF_SPREAD", 2)
        # After 3 ticks elapsed → remaining=2 → tilt = -1.0 * 2/5 = -0.4
        state = {"tilt_ticks_remaining": 2}
        assert combined_mod._osmium_compute_narrowing_tilt(state) == pytest.approx(-0.4)

    def test_tilt_zero_after_decay(self, monkeypatch):
        monkeypatch.setattr(combined_mod, "ASH_NARROWING_TILT_ENABLED", True)
        state = {"tilt_ticks_remaining": 0}
        assert combined_mod._osmium_compute_narrowing_tilt(state) == 0.0

    def test_tilt_magnitude_capped_by_half_spread(self, monkeypatch):
        """Magnitude is capped at OPTIMAL_HALF_SPREAD-1 to prevent crossing."""
        monkeypatch.setattr(combined_mod, "ASH_NARROWING_TILT_ENABLED", True)
        monkeypatch.setattr(combined_mod, "ASH_NARROWING_TILT_MAGNITUDE", 100.0)  # absurd
        monkeypatch.setattr(combined_mod, "ASH_NARROWING_TILT_DECAY_TICKS", 5)
        monkeypatch.setattr(combined_mod, "ASH_OPTIMAL_HALF_SPREAD", 2)
        state = {"tilt_ticks_remaining": 5}
        # Cap is 2-1=1
        assert combined_mod._osmium_compute_narrowing_tilt(state) == pytest.approx(-1.0)

    def test_handler_persists_prev_best(self):
        """After any tick, prev_best_bid/ask must be in the osmium state block."""
        state = make_state(
            ash_bids={9995: 14}, ash_asks={10005: 14},
            ash_pos=0, timestamp=0,
        )
        _, _, td, _ = run_silent(state)
        parsed = json.loads(td)
        assert parsed["osmium"]["prev_best_bid"] == 9995
        assert parsed["osmium"]["prev_best_ask"] == 10005

    def test_tilt_re_trigger_resets_remaining(self, monkeypatch):
        """A new narrowing event mid-decay should reset remaining to full."""
        monkeypatch.setattr(combined_mod, "ASH_NARROWING_TILT_ENABLED", True)
        monkeypatch.setattr(combined_mod, "ASH_NARROWING_TILT_DECAY_TICKS", 5)
        # Tick 1: establish prev state
        state1 = make_state(
            ash_bids={9995: 14, 9992: 20}, ash_asks={10005: 14},
            timestamp=0,
        )
        _, _, td1, _ = run_silent(state1)
        # Tick 2: bid narrows 9995 → 9998, wall 9995 still there → event fires
        state2 = make_state(
            ash_bids={9998: 10, 9995: 20}, ash_asks={10005: 14},
            timestamp=100,
            trader_data=td1,
        )
        _, _, td2, _ = run_silent(state2)
        remaining2 = json.loads(td2)["osmium"].get("tilt_ticks_remaining", 0)
        assert remaining2 == 5, f"event should reset remaining to 5, got {remaining2}"
        # Tick 3: no event, remaining should decay to 4
        state3 = make_state(
            ash_bids={9998: 10, 9995: 20}, ash_asks={10005: 14},
            timestamp=200,
            trader_data=td2,
        )
        _, _, td3, _ = run_silent(state3)
        remaining3 = json.loads(td3)["osmium"].get("tilt_ticks_remaining", 0)
        assert remaining3 == 4, f"no event should decay to 4, got {remaining3}"
        # Tick 4: another narrowing → reset
        state4 = make_state(
            ash_bids={10001: 5, 9998: 10, 9995: 20}, ash_asks={10005: 14},
            timestamp=300,
            trader_data=td3,
        )
        _, _, td4, _ = run_silent(state4)
        remaining4 = json.loads(td4)["osmium"].get("tilt_ticks_remaining", 0)
        assert remaining4 == 5, f"second event should reset to 5, got {remaining4}"


# ---------------------------------------------------------------------------
# R2 v3 — OBI tilt + hybrid anchor + side-specific narrowing
# ---------------------------------------------------------------------------


class TestWeightedOBI:
    def test_balanced_book_zero_obi(self):
        from src.core.models import OrderDepth as OD
        depth = OD(buy_orders={9995: 10, 9993: 20}, sell_orders={10005: -10, 10007: -20})
        obi = combined_mod._compute_weighted_obi(depth, 1.0, 0.5, 0.25)
        assert abs(obi) < 1e-9, f"balanced book should give obi=0, got {obi}"

    def test_bid_heavy_positive(self):
        from src.core.models import OrderDepth as OD
        depth = OD(buy_orders={9995: 30, 9993: 40}, sell_orders={10005: -5, 10007: -10})
        obi = combined_mod._compute_weighted_obi(depth, 1.0, 0.5, 0.25)
        assert obi > 0, f"bid-heavy should give obi>0, got {obi}"

    def test_ask_heavy_negative(self):
        from src.core.models import OrderDepth as OD
        depth = OD(buy_orders={9995: 5}, sell_orders={10005: -30, 10007: -40})
        obi = combined_mod._compute_weighted_obi(depth, 1.0, 0.5, 0.25)
        assert obi < 0, f"ask-heavy should give obi<0, got {obi}"

    def test_empty_book_zero(self):
        from src.core.models import OrderDepth as OD
        depth = OD(buy_orders={}, sell_orders={})
        obi = combined_mod._compute_weighted_obi(depth, 1.0, 0.5, 0.25)
        assert obi == 0.0


class TestOsmiumOBITilt:
    def test_disabled_returns_zero(self, monkeypatch):
        from src.core.models import OrderDepth as OD
        monkeypatch.setattr(combined_mod, "ASH_OBI_TILT_ENABLED", False)
        depth = OD(buy_orders={9995: 100}, sell_orders={10005: -1})
        assert combined_mod._osmium_compute_obi_tilt(depth) == 0.0

    def test_enabled_bid_heavy_positive_tilt(self, monkeypatch):
        from src.core.models import OrderDepth as OD
        monkeypatch.setattr(combined_mod, "ASH_OBI_TILT_ENABLED", True)
        monkeypatch.setattr(combined_mod, "ASH_OBI_TILT_SCALE", 3.0)
        monkeypatch.setattr(combined_mod, "ASH_OBI_TILT_CAP_TICKS", 2)
        depth = OD(buy_orders={9995: 30, 9993: 40}, sell_orders={10005: -5})
        tilt = combined_mod._osmium_compute_obi_tilt(depth)
        assert tilt > 0
        assert tilt <= 2.0, f"should cap at 2, got {tilt}"

    def test_cap_active(self, monkeypatch):
        from src.core.models import OrderDepth as OD
        monkeypatch.setattr(combined_mod, "ASH_OBI_TILT_ENABLED", True)
        monkeypatch.setattr(combined_mod, "ASH_OBI_TILT_SCALE", 10.0)
        monkeypatch.setattr(combined_mod, "ASH_OBI_TILT_CAP_TICKS", 2)
        depth = OD(buy_orders={9995: 1000}, sell_orders={10005: -1})
        tilt = combined_mod._osmium_compute_obi_tilt(depth)
        assert abs(tilt) == pytest.approx(2.0, rel=1e-6)


class TestHybridAnchor:
    def test_static_mode_returns_anchor(self, monkeypatch):
        monkeypatch.setattr(combined_mod, "ASH_ANCHOR_MODE", "static")
        assert combined_mod._osmium_effective_anchor(10005.0) == float(combined_mod.ASH_FV_ANCHOR)

    def test_hybrid_mode_drifts_within_clamp(self, monkeypatch):
        monkeypatch.setattr(combined_mod, "ASH_ANCHOR_MODE", "hybrid")
        monkeypatch.setattr(combined_mod, "ASH_ANCHOR_CLAMP_TICKS", 3)
        # Within clamp
        assert combined_mod._osmium_effective_anchor(10002.0) == pytest.approx(10002.0)
        # At clamp edge
        assert combined_mod._osmium_effective_anchor(10003.0) == pytest.approx(10003.0)

    def test_hybrid_mode_clamp_saturates(self, monkeypatch):
        monkeypatch.setattr(combined_mod, "ASH_ANCHOR_MODE", "hybrid")
        monkeypatch.setattr(combined_mod, "ASH_ANCHOR_CLAMP_TICKS", 3)
        # Drift beyond clamp — should saturate
        assert combined_mod._osmium_effective_anchor(10010.0) == pytest.approx(10003.0)
        assert combined_mod._osmium_effective_anchor(9990.0) == pytest.approx(9997.0)

    def test_hybrid_mode_none_ewma_falls_back(self, monkeypatch):
        monkeypatch.setattr(combined_mod, "ASH_ANCHOR_MODE", "hybrid")
        # No ewma yet → still static anchor
        assert combined_mod._osmium_effective_anchor(None) == float(combined_mod.ASH_FV_ANCHOR)


class TestSideSpecificNarrowingTilt:
    def test_legacy_symmetric_mode(self, monkeypatch):
        monkeypatch.setattr(combined_mod, "ASH_NARROWING_TILT_ENABLED", True)
        monkeypatch.setattr(combined_mod, "ASH_NARROWING_SIDE_SPECIFIC", False)
        monkeypatch.setattr(combined_mod, "ASH_NARROWING_TILT_MAGNITUDE", 1.0)
        monkeypatch.setattr(combined_mod, "ASH_NARROWING_TILT_DECAY_TICKS", 5)
        monkeypatch.setattr(combined_mod, "ASH_OPTIMAL_HALF_SPREAD", 2)
        # Both sides produce NEGATIVE tilt (shipped behaviour)
        state = {"tilt_ticks_remaining": 5, "tilt_side": "bid"}
        assert combined_mod._osmium_compute_narrowing_tilt(state) == pytest.approx(-1.0)
        state = {"tilt_ticks_remaining": 5, "tilt_side": "ask"}
        assert combined_mod._osmium_compute_narrowing_tilt(state) == pytest.approx(-1.0)

    def test_side_specific_mode(self, monkeypatch):
        monkeypatch.setattr(combined_mod, "ASH_NARROWING_TILT_ENABLED", True)
        monkeypatch.setattr(combined_mod, "ASH_NARROWING_SIDE_SPECIFIC", True)
        monkeypatch.setattr(combined_mod, "ASH_NARROWING_TILT_MAGNITUDE", 1.0)
        monkeypatch.setattr(combined_mod, "ASH_NARROWING_TILT_DECAY_TICKS", 5)
        monkeypatch.setattr(combined_mod, "ASH_OPTIMAL_HALF_SPREAD", 2)
        # bid-narrow → NEGATIVE tilt (expect mid DOWN)
        state = {"tilt_ticks_remaining": 5, "tilt_side": "bid"}
        assert combined_mod._osmium_compute_narrowing_tilt(state) == pytest.approx(-1.0)
        # ask-narrow → POSITIVE tilt (expect mid UP)
        state = {"tilt_ticks_remaining": 5, "tilt_side": "ask"}
        assert combined_mod._osmium_compute_narrowing_tilt(state) == pytest.approx(+1.0)

    def test_detector_returns_side_and_magnitude(self):
        from src.core.models import OrderDepth as OD
        # bid 9995 → 9998, wall 9995 still present
        depth = OD(buy_orders={9998: 10, 9995: 20}, sell_orders={10005: -14})
        ev = combined_mod._osmium_detect_narrowing_event(
            depth, best_bid=9998, best_ask=10005,
            prev_best_bid=9995, prev_best_ask=10005,
        )
        assert ev == {"side": "bid", "magnitude": 3}

    def test_detector_mag_threshold_implicit(self):
        """Detector itself returns the event; threshold gating happens in _trade_osmium."""
        from src.core.models import OrderDepth as OD
        depth = OD(buy_orders={9996: 10, 9995: 20}, sell_orders={10005: -14})
        # mag=1 > MIN_DELTA=1 is FALSE (strict >). So no event.
        ev = combined_mod._osmium_detect_narrowing_event(
            depth, 9996, 10005, 9995, 10005,
        )
        assert ev is None


class TestPepperOBITilt:
    def test_disabled_default(self):
        # Shipped default has IPR_OBI_TILT_ENABLED=False; baseline behaviour preserved.
        assert not combined_mod.IPR_OBI_TILT_ENABLED

    def test_enabled_changes_make_threshold(self, monkeypatch):
        # Direct unit test of the helper, not the full handler — the code path
        # is exercised in integration tests via variant r2_v3_H.
        monkeypatch.setattr(combined_mod, "IPR_OBI_TILT_ENABLED", True)
        monkeypatch.setattr(combined_mod, "IPR_OBI_TILT_SCALE", 3.0)
        monkeypatch.setattr(combined_mod, "IPR_OBI_TILT_CAP_TICKS", 2)
        from src.core.models import OrderDepth as OD
        # Bid-heavy book
        depth = OD(buy_orders={10500: 30, 10498: 40}, sell_orders={10510: -5})
        obi = combined_mod._compute_weighted_obi(
            depth,
            combined_mod.IPR_OBI_WEIGHT_L1,
            combined_mod.IPR_OBI_WEIGHT_L2,
            combined_mod.IPR_OBI_WEIGHT_L3,
        )
        tilt = combined_mod._clip(3.0 * obi, -2.0, 2.0)
        assert tilt > 0


# ---------------------------------------------------------------------------
# Options handler (R3 IV-scalping scaffold)
# ---------------------------------------------------------------------------


class TestOptionsHandler:
    """Exercises `_trade_options`. The handler is inert by default
    (`OPTION_SYMBOLS=()`); tests monkeypatch module-level sentinels to
    enable it, matching the variant generator's substitution approach."""

    UNDER = "VRK"
    OPTS = ("VRK_9900", "VRK_10000", "VRK_10100", "VRK_10200")

    def _enabled_state(
        self,
        *,
        option_mids: dict[str, tuple[int, int]] | None = None,
        opt_positions: dict[str, int] | None = None,
        underlying_present: bool = True,
        timestamp: int = 0,
    ):
        """Return a TradingState with OSMIUM+PEPPER books and a configurable
        underlying + options book layered on top."""
        from src.core.models import OrderDepth
        state = make_state(
            ash_bids={9998: 5}, ash_asks={10002: -5},
            ipr_bids={10498: 10}, ipr_asks={10502: -10},
            timestamp=timestamp,
        )
        if underlying_present:
            state.order_depths[self.UNDER] = OrderDepth(
                buy_orders={10000: 50}, sell_orders={10001: -50},
            )
        option_mids = option_mids or {
            "VRK_9900":  (195, 205),
            "VRK_10000": (95, 105),
            "VRK_10100": (45, 55),
            "VRK_10200": (15, 25),
        }
        for sym, (bid, ask) in option_mids.items():
            state.order_depths[sym] = OrderDepth(
                buy_orders={bid: 20}, sell_orders={ask: -20},
            )
        if opt_positions:
            state.position.update(opt_positions)
        return state

    def test_empty_symbols_returns_noop(self):
        """Default module state: `_trade_options` is a no-op."""
        state = make_state(ash_bids={9998: 5}, ash_asks={10002: -5})
        orders, new_state = combined_mod._trade_options(
            state=state, timestamp=0, options_state={"anything": 1},
        )
        assert orders == {}
        assert new_state == {"anything": 1}

    def test_missing_underlying_depth_returns_noop(self, monkeypatch):
        """When OPTION_SYMBOLS is set but the underlying has no book,
        handler exits cleanly without crashing."""
        monkeypatch.setattr(combined_mod, "OPTION_SYMBOLS", self.OPTS)
        monkeypatch.setattr(combined_mod, "OPTION_UNDERLYING", self.UNDER)
        state = self._enabled_state(underlying_present=False)
        orders, new_state = combined_mod._trade_options(
            state=state, timestamp=0, options_state={},
        )
        assert orders == {}
        assert new_state == {}

    def test_warmup_blocks_trades(self, monkeypatch):
        """Before DEV_WARMUP_TICKS, no orders emitted even with extreme z."""
        monkeypatch.setattr(combined_mod, "OPTION_SYMBOLS", self.OPTS)
        monkeypatch.setattr(combined_mod, "OPTION_UNDERLYING", self.UNDER)
        target = "VRK_10000"
        state = self._enabled_state()
        opt_state = {
            "tick_count": 10,  # well below DEV_WARMUP_TICKS=500
            "ema_dev": {target: -1000.0},     # absurdly stale → huge residual next tick
            "ema_abs_dev": {target: 1.0},
        }
        orders, _new = combined_mod._trade_options(
            state=state, timestamp=0, options_state=opt_state,
        )
        assert orders == {}

    def test_threshold_cross_emits_order(self, monkeypatch):
        """Past warmup, seeded stale EMA produces |z| ≥ THR_OPEN → IOC order."""
        monkeypatch.setattr(combined_mod, "OPTION_SYMBOLS", self.OPTS)
        monkeypatch.setattr(combined_mod, "OPTION_UNDERLYING", self.UNDER)
        target = "VRK_10000"
        state = self._enabled_state()
        # Seed ema_dev far below any plausible current dev → positive z → sell at bid.
        opt_state = {
            "tick_count": combined_mod.DEV_WARMUP_TICKS + 1,
            "ema_dev": {target: -1000.0},
            "ema_abs_dev": {target: 1.0},
        }
        orders, _new = combined_mod._trade_options(
            state=state, timestamp=0, options_state=opt_state,
        )
        assert target in orders
        target_orders = orders[target]
        assert len(target_orders) >= 1
        # Overpriced branch: sells at best bid with negative qty.
        assert target_orders[0].price == 95
        assert target_orders[0].quantity < 0

    def test_close_when_signal_reverts(self, monkeypatch):
        """Position held and |z| < THR_CLOSE → closing order at opposite side."""
        monkeypatch.setattr(combined_mod, "OPTION_SYMBOLS", self.OPTS)
        monkeypatch.setattr(combined_mod, "OPTION_UNDERLYING", self.UNDER)
        target = "VRK_10000"
        state = self._enabled_state(opt_positions={target: 7})
        # With 4 points fit quadratically, dev is tiny; seed ema to current dev
        # so z≈0 and triggers the |z| < THR_CLOSE branch for a held long.
        opt_state = {
            "tick_count": combined_mod.DEV_WARMUP_TICKS + 1,
            "ema_dev": {target: 0.0},
            "ema_abs_dev": {target: 10.0},  # large floor → tiny z
        }
        orders, _new = combined_mod._trade_options(
            state=state, timestamp=0, options_state=opt_state,
        )
        assert target in orders
        close_order = orders[target][0]
        # Long position → close by selling at bid.
        assert close_order.quantity == -7
        assert close_order.price == 95

    def test_failure_isolated_in_trader_run(self, monkeypatch):
        """If `_trade_options` raises, Trader.run logs [options.ERROR] and
        still emits OSMIUM + PEPPER orders from their handlers."""
        monkeypatch.setattr(combined_mod, "OPTION_SYMBOLS", self.OPTS)
        monkeypatch.setattr(combined_mod, "OPTION_UNDERLYING", self.UNDER)
        def _boom(**_kwargs):
            raise RuntimeError("injected failure")
        monkeypatch.setattr(combined_mod, "_trade_options", _boom)
        state = self._enabled_state()
        orders, _conv, _td, stdout = run_silent(state)
        assert "[options.ERROR]" in stdout
        assert "injected failure" in stdout
        # Core product handlers still run despite the options pre-pass failure.
        assert ASH in orders
        assert IPR in orders
