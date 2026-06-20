from __future__ import annotations

import json

from src.core.models import Order, OrderDepth, Trade, TradingState
from strategies.r4_final_counterparty_hybrid_upload import Trader

VELVET = "VELVETFRUIT_EXTRACT"


def _depth(bid: int, ask: int, bid_volume: int = 50, ask_volume: int = 50) -> OrderDepth:
    return OrderDepth(
        buy_orders={bid: bid_volume},
        sell_orders={ask: -ask_volume},
    )


def _cp_state(trader_data: str) -> dict[str, object]:
    return json.loads(json.loads(trader_data)["counterparty"])


class SilentSleeve:
    def run(self, state: TradingState) -> tuple[dict[str, list[Order]], int, str]:
        return {}, 0, ""


def _overlay_only_trader() -> Trader:
    trader = Trader()
    trader._hybrid = SilentSleeve()
    trader._hydrogel = SilentSleeve()
    trader._deep_itm = SilentSleeve()
    return trader


def test_mark67_aggressive_velvet_buy_adds_capped_follow_order() -> None:
    state = TradingState(
        timestamp=100,
        order_depths={VELVET: _depth(5298, 5302)},
        market_trades={
            VELVET: [
                Trade(
                    VELVET,
                    5302,
                    5,
                    buyer="Mark 67",
                    seller="Mark 14",
                    timestamp=100,
                )
            ]
        },
        position={},
    )

    orders, conversions, trader_data = _overlay_only_trader().run(state)

    assert conversions == 0
    assert orders == {VELVET: [Order(VELVET, 5302, 5)]}
    assert _cp_state(trader_data)["velvet_bull_qty"] == 5


def test_mark49_passive_velvet_sell_adds_capped_follow_order() -> None:
    state = TradingState(
        timestamp=100,
        order_depths={VELVET: _depth(5298, 5302)},
        market_trades={
            VELVET: [
                Trade(
                    VELVET,
                    5302,
                    6,
                    buyer="Mark 12",
                    seller="Mark 49",
                    timestamp=100,
                )
            ]
        },
        position={},
    )

    orders, _, trader_data = _overlay_only_trader().run(state)

    assert orders == {VELVET: [Order(VELVET, 5302, 6)]}
    assert _cp_state(trader_data)["velvet_bull_qty"] == 6


def test_mark22_aggressive_otm_vev_sell_is_tracked_without_standalone_short() -> None:
    product = "VEV_5400"
    state = TradingState(
        timestamp=100,
        order_depths={product: _depth(20, 22)},
        market_trades={
            product: [
                Trade(
                    product,
                    20,
                    5,
                    buyer="Mark 12",
                    seller="Mark 22",
                    timestamp=100,
                )
            ]
        },
        position={},
    )

    orders, _, trader_data = _overlay_only_trader().run(state)

    assert orders == {}
    assert _cp_state(trader_data)["otm_sell_qty"] == {product: 5}


def test_bullish_counterparty_velvet_flow_vetoes_hybrid_short_and_follows() -> None:
    class ShortVelvetSleeve:
        def run(self, state: TradingState) -> tuple[dict[str, list[Order]], int, str]:
            return {VELVET: [Order(VELVET, 5298, -10)]}, 0, ""

    trader = Trader()
    trader._hybrid = ShortVelvetSleeve()
    trader._hydrogel = SilentSleeve()
    trader._deep_itm = SilentSleeve()
    state = TradingState(
        timestamp=100,
        order_depths={VELVET: _depth(5298, 5302)},
        market_trades={
            VELVET: [
                Trade(
                    VELVET,
                    5302,
                    5,
                    buyer="Mark 67",
                    seller="Mark 14",
                    timestamp=100,
                )
            ]
        },
        position={},
    )

    orders, _, trader_data = trader.run(state)

    assert orders == {VELVET: [Order(VELVET, 5302, 5)]}
    assert _cp_state(trader_data)["velvet_bull_qty"] == 5


def test_mark67_follow_respects_overlay_position_cap() -> None:
    state = TradingState(
        timestamp=100,
        order_depths={VELVET: _depth(5298, 5302)},
        market_trades={
            VELVET: [
                Trade(
                    VELVET,
                    5302,
                    8,
                    buyer="Mark 67",
                    seller="Mark 14",
                    timestamp=100,
                )
            ]
        },
        position={VELVET: 80},
    )

    orders, _, trader_data = _overlay_only_trader().run(state)

    assert orders == {}
    assert _cp_state(trader_data)["velvet_bull_qty"] == 8


def test_mark67_follow_does_not_repeat_on_sticky_market_trade() -> None:
    trader = _overlay_only_trader()
    trade = Trade(
        VELVET,
        5302,
        5,
        buyer="Mark 67",
        seller="Mark 14",
        timestamp=100,
    )
    first_state = TradingState(
        timestamp=100,
        order_depths={VELVET: _depth(5298, 5302)},
        market_trades={VELVET: [trade]},
        position={},
    )

    first_orders, _, trader_data = trader.run(first_state)

    second_state = TradingState(
        traderData=trader_data,
        timestamp=200,
        order_depths={VELVET: _depth(5298, 5302)},
        market_trades={VELVET: [trade]},
        position={},
    )
    second_orders, _, second_trader_data = trader.run(second_state)

    assert first_orders == {VELVET: [Order(VELVET, 5302, 5)]}
    assert second_orders == {}
    assert _cp_state(second_trader_data)["velvet_bull_qty"] == 5
    assert _cp_state(second_trader_data)["velvet_bull_age"] == 1
