"""Unit tests for IMC-compatible dataclasses and extended types."""

from src.core.models import (
    ConversionObservation,
    Listing,
    Observation,
    Order,
    OrderDepth,
    Trade,
    TradingState,
)
from src.core.models_ext import FairValue, FVMethod, TimestepData


class TestOrder:
    def test_construction(self):
        o = Order("EMERALDS", 9995, 10)
        assert o.symbol == "EMERALDS"
        assert o.price == 9995
        assert o.quantity == 10


class TestOrderDepth:
    def test_default_empty(self):
        od = OrderDepth()
        assert od.buy_orders == {}
        assert od.sell_orders == {}

    def test_with_levels(self):
        od = OrderDepth(
            buy_orders={9992: 11, 9990: 25},
            sell_orders={10008: -11, 10010: -25},
        )
        assert od.buy_orders[9992] == 11
        assert od.sell_orders[10008] == -11


class TestTrade:
    def test_with_participants(self):
        t = Trade(symbol="EMERALDS", price=10008, quantity=7, buyer="", seller="")
        assert t.symbol == "EMERALDS"
        assert t.buyer == ""
        assert t.seller == ""

    def test_default_buyer_seller(self):
        t = Trade(symbol="TOMATOES", price=5000, quantity=3)
        assert t.buyer == ""
        assert t.seller == ""


class TestListing:
    def test_construction(self):
        lst = Listing(symbol="EMERALDS", product="EMERALDS", denomination="SEASHELLS")
        assert lst.symbol == "EMERALDS"
        assert lst.denomination == "SEASHELLS"


class TestObservation:
    def test_empty_default(self):
        obs = Observation()
        assert obs.plainValueObservations == {}
        assert obs.conversionObservations == {}


class TestConversionObservation:
    def test_construction(self):
        co = ConversionObservation(
            bidPrice=100.0, askPrice=102.0, transportFees=1.0,
            exportTariff=0.5, importTariff=0.5, sugarPrice=50.0, sunlightIndex=2000.0,
        )
        assert co.bidPrice == 100.0
        assert co.transportFees == 1.0


class TestTradingState:
    def test_default_construction(self):
        state = TradingState()
        assert state.traderData == ""
        assert state.timestamp == 0
        assert state.position == {}

    def test_with_products(self):
        od = OrderDepth(buy_orders={9992: 11}, sell_orders={10008: -11})
        state = TradingState(
            timestamp=0,
            order_depths={"EMERALDS": od, "TOMATOES": OrderDepth()},
            position={"EMERALDS": 0, "TOMATOES": 0},
        )
        assert "EMERALDS" in state.order_depths
        assert "TOMATOES" in state.order_depths
        assert state.position["EMERALDS"] == 0


class TestTimestepData:
    def test_wraps_state(self):
        state = TradingState(timestamp=100)
        fv = FairValue(bid=9990.0, ask=10010.0, mid=10000.0, confidence=1.0, method=FVMethod.MAX_VOLUME_WALL)
        td = TimestepData(
            state=state,
            fair_values={"EMERALDS": fv},
            true_prices={"EMERALDS": 10000.0},
        )
        assert td.state.timestamp == 100
        assert td.fair_values["EMERALDS"].bid == 9990.0
        assert td.fair_values["EMERALDS"].method == FVMethod.MAX_VOLUME_WALL
        assert td.true_prices["EMERALDS"] == 10000.0

    def test_state_has_no_extended_attrs(self):
        state = TradingState()
        assert not hasattr(state, "fair_values")
        assert not hasattr(state, "true_prices")


class TestFairValue:
    def test_construction(self):
        fv = FairValue(bid=100.0, ask=110.0, mid=105.0, confidence=0.8, method=FVMethod.SIMPLE_MID)
        assert fv.bid == 100.0
        assert fv.ask == 110.0
        assert fv.mid == 105.0
        assert fv.confidence == 0.8


class TestFVMethod:
    def test_all_values(self):
        assert FVMethod.MAX_VOLUME_WALL.value == "max_volume_wall"
        assert FVMethod.ADVANCED_DEPTH.value == "advanced_depth"
        assert FVMethod.VOLUME_SPIKE.value == "volume_spike"
        assert FVMethod.SIMPLE_MID.value == "simple_mid"
