"""Integration tests for the BacktestEngine."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.models import (
    ConversionObservation,
    Listing,
    Observation,
    Order,
    OrderDepth,
    Trade,
    TradingState,
    )
from src.core.models_ext import TimestepData
from src.backtester import BacktestEngine, BacktestConfig


TUTORIAL_DIR = "tutorial-data"
HAS_TUTORIAL_DATA = Path(TUTORIAL_DIR).is_dir()

class MarketMaker:
    """Simple market maker: buy at best bid, sell at best ask."""
    def run(self, state: TradingState):
        orders = {}
        for product, od in state.order_depths.items():
            buys = sorted(od.buy_orders.keys(), reverse=True)
            sells = sorted(od.sell_orders.keys())
            product_orders = []
            if buys and sells:
                product_orders.append(Order(product, buys[0], 1))
                product_orders.append(Order(product, sells[0], -1))
            orders[product] = product_orders
        return orders, 0, ""


class AggressiveTrader:
    """Crosses the spread: buys at best ask, sells at best bid."""
    def run(self, state: TradingState):
        orders = {}
        for product, od in state.order_depths.items():
            buys = sorted(od.buy_orders.keys(), reverse=True)
            sells = sorted(od.sell_orders.keys())
            product_orders = []
            if buys and sells:
                product_orders.append(Order(product, sells[0], 1))   # buy at ask
                product_orders.append(Order(product, buys[0], -1))   # sell at bid
            orders[product] = product_orders
        return orders, 0, ""


class CrashingTrader:
    """Crashes at a specific timestamp."""
    def __init__(self, crash_at: int):
        self.crash_at = crash_at

    def run(self, state: TradingState):
        if state.timestamp == self.crash_at:
            raise ValueError(f"Intentional crash at {state.timestamp}")
        return {}, 0, ""


class StatefulTrader:
    """Persists traderData across timesteps."""
    def run(self, state: TradingState):
        count = int(state.traderData) + 1 if state.traderData else 1
        return {}, 0, str(count)


class StateMutatingTrader:
    """Persists traderData by mutating the TradingState object."""
    def run(self, state: TradingState):
        count = int(state.traderData) + 1 if state.traderData else 1
        state.traderData = str(count)
        return {}


class MarketTradeTamperingTrader:
    """Attempts to fabricate passive fills by mutating market_trades."""
    def run(self, state: TradingState):
        state.market_trades["EMERALDS"].append(
            Trade(
                symbol="EMERALDS",
                price=99,
                quantity=1,
                buyer="",
                seller="BOT_AGGRESSOR",
                timestamp=state.timestamp,
            )
        )
        return {"EMERALDS": [Order("EMERALDS", 100, 1)]}


@pytest.mark.skipif(not HAS_TUTORIAL_DATA, reason="tutorial-data/ absent in this checkout")

class TestCashPnL:
    """Tests for the cash-based PnL model."""

    def test_pnl_is_cash_plus_position_times_mid(self):
        """PnL = cash + position * mid_price at every timestep."""
        config = BacktestConfig(fill_model="intercept", data_dir=TUTORIAL_DIR)
        engine = BacktestEngine(config)
        log = engine.run(MarketMaker(), 0, -2)
        for ev in log.events:
            for product in ev.position:
                expected_pnl = (
                    ev.cash.get(product, 0.0)
                    + ev.position.get(product, 0) * ev.mid_prices.get(product, 0.0)
                )
                assert abs(ev.pnl[product] - expected_pnl) < 0.01, (
                    f"t={ev.timestamp} {product}: pnl={ev.pnl[product]} != "
                    f"cash={ev.cash.get(product, 0)} + pos={ev.position.get(product, 0)} * mid={ev.mid_prices.get(product, 0)}"
                )

    def test_cash_decreases_on_buy(self):
        """Cash should decrease when buying."""
        config = BacktestConfig(fill_model="intercept", data_dir=TUTORIAL_DIR)
        engine = BacktestEngine(config)
        log = engine.run(AggressiveTrader(), 0, -2)
        # Find first fill event
        for ev in log.events:
            buy_fills = [f for f in ev.fills if f.side == "BUY"]
            if buy_fills:
                # Cash for the filled product should be negative
                for f in buy_fills:
                    assert ev.cash[f.symbol] < 0 or ev.position[f.symbol] < 0
                break

    def test_zero_fills_zero_pnl(self):
        """No fills should mean PnL stays at 0."""
        config = BacktestConfig(fill_model="accelerated", data_dir=TUTORIAL_DIR)
        engine = BacktestEngine(config)
        # Use a passive strategy that won't cross
        log = engine.run(MarketMaker(), 0, -2)
        # With accelerated, MarketMaker at best bid/ask won't get passive fills
        # but WILL get aggressive fills since it buys at bid and sells at ask
        # Actually — buy at best bid = passive, sell at best ask = passive
        # Neither crosses the spread, so 0 fills expected
        last = log.events[-1]
        for p in last.pnl:
            assert last.pnl[p] == 0.0


@pytest.mark.skipif(not HAS_TUTORIAL_DATA, reason="tutorial-data/ absent in this checkout")

class TestAcceleratedFill:
    """Tests for the accelerated (no-queue) fill model."""

    def test_aggressive_fills(self):
        """Orders crossing the spread should fill."""
        config = BacktestConfig(fill_model="accelerated", data_dir=TUTORIAL_DIR)
        engine = BacktestEngine(config)
        log = engine.run(AggressiveTrader(), 0, -2)
        total_fills = sum(len(e.fills) for e in log.events)
        assert total_fills > 0

    def test_passive_no_fills_at_touch(self):
        """Passive orders at best bid/ask should NOT fill (equality doesn't count)."""
        config = BacktestConfig(fill_model="accelerated", data_dir=TUTORIAL_DIR)
        engine = BacktestEngine(config)
        log = engine.run(MarketMaker(), 0, -2)
        total_fills = sum(len(e.fills) for e in log.events)
        # MarketMaker places at best bid/ask — shouldn't cross
        assert total_fills == 0

    def test_fewer_fills_than_intercept(self):
        """Accelerated (strict crossing only) should produce ≤ fills than intercept
        (which additionally captures bot-aggressive flow at our passive prices)."""
        accel_config = BacktestConfig(fill_model="accelerated", data_dir=TUTORIAL_DIR)
        intercept_config = BacktestConfig(fill_model="intercept", data_dir=TUTORIAL_DIR)

        accel_log = BacktestEngine(accel_config).run(AggressiveTrader(), 0, -2)
        intercept_log = BacktestEngine(intercept_config).run(AggressiveTrader(), 0, -2)

        accel_fills = sum(len(e.fills) for e in accel_log.events)
        intercept_fills = sum(len(e.fills) for e in intercept_log.events)
        assert accel_fills <= intercept_fills


class TestArchivedModelsRejected:
    """Archived fill-model names must be rejected by the factory."""

    def test_prob_queue_raises(self, tmp_path):
        _write_minimal_prices(tmp_path)
        config = BacktestConfig(fill_model="prob_queue", data_dir=tmp_path)
        with pytest.raises(ValueError, match="archived"):
            BacktestEngine(config)

    def test_legacy_raises(self, tmp_path):
        _write_minimal_prices(tmp_path)
        config = BacktestConfig(fill_model="legacy", data_dir=tmp_path)
        with pytest.raises(ValueError, match="archived"):
            BacktestEngine(config)


@pytest.mark.skipif(not HAS_TUTORIAL_DATA, reason="tutorial-data/ absent in this checkout")

class TestCrashIsolation:
    def test_crash_mid_run(self):
        config = BacktestConfig(fill_model="accelerated", data_dir=TUTORIAL_DIR)
        engine = BacktestEngine(config)
        trader = CrashingTrader(crash_at=500000)
        log = engine.run(trader, 0, -2)
        assert len(log.events) == 10000
        crashed = [e for e in log.events if len(e.errors) > 0]
        assert len(crashed) == 1
        assert "Intentional crash" in crashed[0].errors[0]
        assert len(crashed[0].fills) == 0


@pytest.mark.skipif(not HAS_TUTORIAL_DATA, reason="tutorial-data/ absent in this checkout")

class TestTraderDataPersistence:
    def test_trader_data_carries_forward(self):
        config = BacktestConfig(data_dir=TUTORIAL_DIR)
        engine = BacktestEngine(config)
        log = engine.run(StatefulTrader(), 0, -2)
        assert len(log.events) == 10000
        assert all(len(e.errors) == 0 for e in log.events)


@pytest.mark.skipif(not HAS_TUTORIAL_DATA, reason="tutorial-data/ absent in this checkout")

class TestMultiDay:
    def test_position_carries_across_days(self):
        config = BacktestConfig(fill_model="intercept", data_dir=TUTORIAL_DIR)
        engine = BacktestEngine(config)
        log = engine.run_multi(MarketMaker(), 0, [-2, -1])
        assert len(log.events) == 20000


@pytest.mark.skipif(not HAS_TUTORIAL_DATA, reason="tutorial-data/ absent in this checkout")

class TestEventLog:
    def test_to_dataframe(self):
        config = BacktestConfig(data_dir=TUTORIAL_DIR)
        engine = BacktestEngine(config)
        log = engine.run(MarketMaker(), 0, -2)
        df = log.to_dataframe()
        assert len(df) > 0
        assert "timestamp" in df.columns
        assert "product" in df.columns
        assert "pnl" in df.columns
        assert "cash" in df.columns
        assert "mid_price" in df.columns

def _write_minimal_prices(tmp_path, day: int = -2) -> None:
    pd.DataFrame([
        {
            "day": 0,
            "timestamp": 0,
            "product": "EMERALDS",
            "bid_price_1": 100,
            "bid_volume_1": 10,
            "ask_price_1": 101,
            "ask_volume_1": 10,
            "mid_price": 100.5,
            "profit_and_loss": 0.0,
        }
    ]).to_csv(tmp_path / f"prices_round_0_day_{day}.csv", sep=";", index=False)


class StaticLoader:
    def __init__(self, timesteps: list[TimestepData]):
        self._timesteps = timesteps

    def load(self, round_num: int, day: int):
        return self._timesteps


def _one_tick_with_conversion_observation() -> TimestepData:
    state = TradingState(
        traderData="",
        timestamp=0,
        listings={"X": Listing(symbol="X", product="X", denomination="SEASHELLS")},
        order_depths={"X": OrderDepth(buy_orders={99: 10}, sell_orders={101: -10})},
        own_trades={"X": []},
        market_trades={"X": []},
        position={"X": 0},
        observations=Observation(
            conversionObservations={
                "X": ConversionObservation(
                    bidPrice=10.0,
                    askPrice=11.0,
                    transportFees=0.0,
                    exportTariff=0.0,
                    importTariff=0.0,
                    sugarPrice=0.0,
                    sunlightIndex=0.0,
                )
            }
        ),
    )
    return TimestepData(state=state)


class InputMutatingTrader:
    def run(self, state: TradingState):
        state.listings["X"].product = "HACKED"
        state.observations.conversionObservations["X"].bidPrice = 1000.0
        return {}, 1, ""


class InvalidReturnTrader:
    def __init__(self, result):
        self.result = result

    def run(self, state: TradingState):
        return self.result


class TestTraderResultValidation:
    @pytest.mark.parametrize(
        ("result", "message"),
        [
            ([], "must return orders dict"),
            (({}, "1"), "conversions must be int"),
            (({}, np.int64(1), ""), None),
            (({"EMERALDS": [object()]}, 0, ""), "must be Order"),
            (({"EMERALDS": [Order("EMERALDS", "101", 1)]}, 0, ""), ".price must be int"),
            (({"EMERALDS": [Order("TOMATOES", 100, 1)]}, 0, ""), "expected 'EMERALDS'"),
            (({"UNKNOWN": [Order("UNKNOWN", 100, 1)]}, 0, ""), "unknown product"),
            (({}, 0, None), "traderData must be str"),
        ],
    )
    def test_invalid_trader_result_is_recorded_as_error(self, tmp_path, result, message):
        _write_minimal_prices(tmp_path)
        config = BacktestConfig(data_dir=tmp_path)
        engine = BacktestEngine(config)

        log = engine.run(InvalidReturnTrader(result), 0, -2)

        if message is None:
            assert log.events[0].errors == []
        else:
            assert log.events[0].errors
            assert message in log.events[0].errors[0]
            assert log.events[0].fills == []


    def test_numpy_integral_order_fields_are_normalized_to_builtin_int(self, tmp_path):
        _write_minimal_prices(tmp_path)
        config = BacktestConfig(data_dir=tmp_path)
        engine = BacktestEngine(config)

        result = ({"EMERALDS": [Order("EMERALDS", np.int64(101), np.int64(1))]}, 0, "")
        log = engine.run(InvalidReturnTrader(result), 0, -2)

        order = log.events[0].submitted_orders["EMERALDS"][0]
        assert log.events[0].errors == []
        assert isinstance(order.price, int)
        assert isinstance(order.quantity, int)


class TestRunMultiTraderDataCarry:
    def test_run_multi_carries_trader_data_between_days(self, tmp_path):
        _write_minimal_prices(tmp_path, -2)
        _write_minimal_prices(tmp_path, -1)

        engine = BacktestEngine(BacktestConfig(data_dir=tmp_path))
        log = engine.run_multi(StatefulTrader(), 0, [-2, -1])

        assert [event.trader_data for event in log.events] == ["1", "2"]

    def test_run_multi_carries_mutated_state_trader_data_between_days(self, tmp_path):
        _write_minimal_prices(tmp_path, -2)
        _write_minimal_prices(tmp_path, -1)

        engine = BacktestEngine(BacktestConfig(data_dir=tmp_path))
        log = engine.run_multi(StateMutatingTrader(), 0, [-2, -1])

        assert [event.trader_data for event in log.events] == ["1", "2"]


class TestMarketTradeIsolation:
    def test_strategy_cannot_tamper_market_trades_to_manufacture_fill(self, tmp_path):
        _write_minimal_prices(tmp_path)

        engine = BacktestEngine(BacktestConfig(fill_model="accelerated", data_dir=tmp_path))
        log = engine.run(MarketTradeTamperingTrader(), 0, -2)

        assert log.events[0].errors == []
        assert log.events[0].fills == []


class TestInputIsolation:
    def test_strategy_cannot_mutate_listings_or_observations(self, tmp_path):
        _write_minimal_prices(tmp_path)

        engine = BacktestEngine(
            BacktestConfig(data_dir=tmp_path, position_limits={"X": 10})
        )
        engine.loader = StaticLoader([_one_tick_with_conversion_observation()])

        log = engine.run(InputMutatingTrader(), 0, -2, initial_position={"X": 1})

        event = log.events[0]
        assert event.errors == []
        assert event.listings["X"].product == "X"
        assert event.observations.conversionObservations["X"].bidPrice == 10.0
        assert event.cash["X"] == pytest.approx(10.0)
        assert event.position["X"] == 0


class TestSubmittedOrderSnapshots:
    def test_event_log_snapshots_mutated_order_objects(self, tmp_path):
        class ReusedOrderTrader:
            def __init__(self):
                self.order = Order("EMERALDS", 100, 1)

            def run(self, state: TradingState):
                self.order.price += 1
                return {"EMERALDS": [self.order]}

        def _simple_timestep(timestamp: int) -> TimestepData:
            state = TradingState(
                traderData="",
                timestamp=timestamp,
                listings={"EMERALDS": Listing(symbol="EMERALDS", product="EMERALDS", denomination="SEASHELLS")},
                order_depths={"EMERALDS": OrderDepth(buy_orders={99: 10}, sell_orders={101: -10})},
                own_trades={"EMERALDS": []},
                market_trades={"EMERALDS": []},
                position={"EMERALDS": 0},
                observations=Observation(),
            )
            return TimestepData(state=state)

        _write_minimal_prices(tmp_path)
        engine = BacktestEngine(BacktestConfig(data_dir=tmp_path))
        engine.loader = StaticLoader([_simple_timestep(0), _simple_timestep(100)])

        log = engine.run(ReusedOrderTrader(), 0, -2)

        assert [event.submitted_orders["EMERALDS"][0].price for event in log.events] == [101, 102]


class TestPositionLimitRequirements:
    def test_unknown_product_requires_explicit_limit(self, tmp_path):
        pd.DataFrame([
            {
                "day": 0,
                "timestamp": 0,
                "product": "DRAGON",
                "bid_price_1": 100,
                "bid_volume_1": 10,
                "ask_price_1": 101,
                "ask_volume_1": 10,
                "mid_price": 100.5,
                "profit_and_loss": 0.0,
            }
        ]).to_csv(tmp_path / "prices_round_2_day_0.csv", sep=";", index=False)

        class DragonTrader:
            def run(self, state: TradingState):
                return {"DRAGON": [Order("DRAGON", 101, 500)]}

        engine = BacktestEngine(BacktestConfig(fill_model="accelerated", data_dir=tmp_path))
        with pytest.raises(ValueError, match="No position limits configured"):
            engine.run(DragonTrader(), 2, 0)