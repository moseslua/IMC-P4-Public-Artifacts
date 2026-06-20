"""Unit tests for fair value estimation methods."""

import pytest

from src.core.models import OrderDepth, TradingState
from src.core.models_ext import FVMethod
from src.core.fair_value import (
    advanced_depth,
    compute_fair_values,
    estimate_fair_value,
    max_volume_wall,
    simple_mid,
    true_price_estimate,
    volume_spike,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def standard_od():
    """Standard 2-level orderbook (EMERALDS-like)."""
    return OrderDepth(
        buy_orders={9992: 11, 9990: 25},
        sell_orders={10008: -11, 10010: -25},
    )


@pytest.fixture
def single_level_od():
    return OrderDepth(buy_orders={9992: 11}, sell_orders={10008: -11})


@pytest.fixture
def empty_od():
    return OrderDepth()


# AD algo test orderbooks (prices in cents to match misc-advanced-depth-algo.md scaled by 100)
@pytest.fixture
def ad_state1():
    """State 1 — Normal Book."""
    return OrderDepth(
        buy_orders={1010: 100, 1008: 100, 1007: 100, 1006: 200, 900: 5000},
        sell_orders={1020: -200, 1021: -100, 1022: -200, 1028: -500, 1100: -5000},
    )


@pytest.fixture
def ad_state2():
    """State 2 — Liquidity Asymmetry."""
    return OrderDepth(
        buy_orders={1019: 50, 1018: 50, 1010: 500, 1008: 200, 1007: 100},
        sell_orders={1020: -200, 1021: -100, 1022: -200, 1028: -500, 1100: -5000},
    )


@pytest.fixture
def ad_state3():
    """State 3 — Stub Quote Contamination."""
    return OrderDepth(
        buy_orders={1019: 50, 1018: 50, 900: 5000, 200: 5000, 100: 5000},
        sell_orders={1021: -100, 1100: -5000, 1700: -5000, 1800: -5000, 1900: -5000},
    )


AD_PARAMS = dict(
    num_levels=4,
    slide_levels=1,
    depth_volume=300,
    price_improvement=6,  # 0.06 * 100
    gap_threshold=0.01,
    min_level_volume=75,
)


# ---------------------------------------------------------------------------
# simple_mid tests
# ---------------------------------------------------------------------------

class TestSimpleMid:
    def test_standard(self, standard_od):
        fv = simple_mid(standard_od)
        assert fv.bid == 9992.0
        assert fv.ask == 10008.0
        assert fv.mid == 10000.0
        assert fv.confidence == 1.0
        assert fv.method == FVMethod.SIMPLE_MID

    def test_single_level(self, single_level_od):
        fv = simple_mid(single_level_od)
        assert fv.mid == 10000.0

    def test_empty(self, empty_od):
        fv = simple_mid(empty_od)
        assert fv.bid is None
        assert fv.ask is None
        assert fv.mid is None
        assert fv.confidence == 0.0


# ---------------------------------------------------------------------------
# max_volume_wall tests
# ---------------------------------------------------------------------------

class TestMaxVolumeWall:
    def test_standard(self, standard_od):
        fv = max_volume_wall(standard_od)
        # Wall = max volume: bid 9990 (vol 25), ask 10010 (vol 25)
        assert fv.bid == 9990.0
        assert fv.ask == 10010.0
        assert fv.mid == 10000.0
        assert fv.confidence == 1.0
        assert fv.method == FVMethod.MAX_VOLUME_WALL

    def test_single_level(self, single_level_od):
        fv = max_volume_wall(single_level_od)
        assert fv.bid == 9992.0
        assert fv.ask == 10008.0
        assert fv.mid == 10000.0

    def test_empty(self, empty_od):
        fv = max_volume_wall(empty_od)
        assert fv.bid is None
        assert fv.confidence == 0.0


# ---------------------------------------------------------------------------
# advanced_depth tests — 3 worked examples from misc-advanced-depth-algo.md
# ---------------------------------------------------------------------------

class TestAdvancedDepth:
    def test_state1_normal(self, ad_state1):
        """State 1: no improvements activated, clean VWAP."""
        fv = advanced_depth(ad_state1, **AD_PARAMS)
        assert fv.bid == pytest.approx(1013.0, abs=0.01)
        assert fv.ask == pytest.approx(1015.67, abs=0.01)
        assert fv.confidence == 1.0
        assert fv.method == FVMethod.ADVANCED_DEPTH

    def test_state2_asymmetry_crossed(self, ad_state2):
        """State 2: adaptive slide + crossed guard fallback."""
        fv = advanced_depth(ad_state2, **AD_PARAMS)
        assert fv.bid == pytest.approx(1009.83, abs=0.01)
        assert fv.ask == pytest.approx(1021.83, abs=0.01)
        assert fv.confidence == 1.0

    def test_state3_stubs(self, ad_state3):
        """State 3: adaptive slide + gap filter excludes stubs."""
        fv = advanced_depth(ad_state3, **AD_PARAMS)
        assert fv.bid == pytest.approx(906.0, abs=0.01)
        assert fv.ask == pytest.approx(1094.0, abs=0.01)
        spread = fv.ask - fv.bid
        assert spread == pytest.approx(188.0, abs=0.01)

    def test_empty(self, empty_od):
        fv = advanced_depth(empty_od, **AD_PARAMS)
        assert fv.bid is None
        assert fv.confidence == 0.0


class TestAdvancedDepthPartialFill:
    def test_partial_fill_scaling(self):
        """When depth_volume exceeds available liquidity, f < 1 scales improvement."""
        # Only 150 units on ask side after slide
        od = OrderDepth(
            buy_orders={1010: 100, 1008: 100, 1007: 100, 1006: 200},
            sell_orders={1020: -50, 1021: -50, 1022: -50},
        )
        params = dict(
            num_levels=4,
            slide_levels=0,  # no slide to keep it simple
            depth_volume=300,
            price_improvement=6,
            gap_threshold=0.01,
            min_level_volume=0,  # disable adaptive slide
        )
        fv = advanced_depth(od, **params)
        # Ask side: 50+50+50 = 150 units, f_ask = 150/300 = 0.5
        # Ask improvement should be 6 * 0.5 = 3
        # Bid side: 100+100+100+200 = 500 > 300, f_bid = 1.0
        assert fv.confidence == 0.5  # min(f_bid, f_ask)
        # Ask VWAP = (50*1020 + 50*1021 + 50*1022) / 150 = 1021.0
        # Ask AD = 1021.0 - 6*0.5 = 1018.0
        assert fv.ask == pytest.approx(1018.0, abs=0.01)


# ---------------------------------------------------------------------------
# volume_spike tests
# ---------------------------------------------------------------------------

class TestVolumeSpike:
    def test_clear_spike(self):
        od = OrderDepth(
            buy_orders={100: 10, 99: 12, 98: 200, 97: 8},
            sell_orders={110: -10, 111: -12, 112: -200, 113: -8},
        )
        fv = volume_spike(od)
        assert fv.bid == 98.0
        assert fv.ask == 112.0
        assert fv.confidence > 0.0
        assert fv.method == FVMethod.VOLUME_SPIKE

    def test_uniform_no_spike(self):
        od = OrderDepth(
            buy_orders={100: 50, 99: 52, 98: 48, 97: 51},
            sell_orders={110: -50, 111: -52, 112: -48, 113: -51},
        )
        fv = volume_spike(od)
        # No spike detected, falls back to best bid/ask
        assert fv.bid == 100.0
        assert fv.ask == 110.0
        assert fv.confidence == 0.0

    def test_too_few_levels(self):
        od = OrderDepth(buy_orders={100: 10, 99: 200}, sell_orders={110: -10, 111: -200})
        fv = volume_spike(od)
        assert fv.bid == 100.0  # fallback to best bid
        assert fv.ask == 110.0  # fallback to best ask
        assert fv.confidence == 0.0

    def test_empty(self, empty_od):
        fv = volume_spike(empty_od)
        assert fv.bid is None
        assert fv.confidence == 0.0


# ---------------------------------------------------------------------------
# Dispatcher & utilities
# ---------------------------------------------------------------------------

class TestEstimateFairValue:
    def test_dispatch_simple_mid(self, standard_od):
        fv = estimate_fair_value(standard_od, FVMethod.SIMPLE_MID)
        assert fv.method == FVMethod.SIMPLE_MID
        assert fv.mid == 10000.0

    def test_dispatch_ad_with_params(self, ad_state1):
        fv = estimate_fair_value(ad_state1, FVMethod.ADVANCED_DEPTH, **AD_PARAMS)
        assert fv.method == FVMethod.ADVANCED_DEPTH
        assert fv.bid == pytest.approx(1013.0, abs=0.01)


class TestTruePriceEstimate:
    def test_from_fair_value(self):
        fv = FVMethod.SIMPLE_MID
        fv_obj = simple_mid(OrderDepth(buy_orders={100: 10}, sell_orders={110: -10}))
        assert true_price_estimate(fv_obj) == 105.0

    def test_none_when_unavailable(self):
        fv_obj = simple_mid(OrderDepth())
        assert true_price_estimate(fv_obj) is None


class TestComputeFairValues:
    def test_batch(self, standard_od):
        state = TradingState(
            order_depths={"EMERALDS": standard_od, "TOMATOES": standard_od}
        )
        fvs = compute_fair_values(state)
        assert "EMERALDS" in fvs
        assert "TOMATOES" in fvs
        assert fvs["EMERALDS"].mid == 10000.0
