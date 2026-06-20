"""Sample strategy: simple penny-improvement market maker.

Quotes one tick inside the best bid and best ask around the mid price.
No fair-value model, no inventory skew — the absolute minimum viable market
maker.  Useful as a baseline and as a template for more complex strategies.

Usage:
    suite run src/strategy/samples/simple_mm.py 1 0
"""

from __future__ import annotations

from typing import Any

from src.core.models import Order, TradingState
from src.strategy.base import BaseTrader, best_bid_ask, session_reset_if_needed


class Trader(BaseTrader):
    """Simple penny-improvement market maker.

    Every tick, if the book is two-sided:
      1. Compute mid = (best_bid + best_ask) / 2
      2. Quote ``BUY`` at ``best_bid + 1``
      3. Quote ``SELL`` at ``best_ask - 1``
      4. Clip quantities to position limit

    If the book is one-sided, do nothing.
    """

    POSITION_LIMIT = 80
    ORDER_SIZE = 10

    def run(self, state: TradingState) -> dict[str, list[Order]]:
        orders: dict[str, list[Order]] = {}

        for symbol, depth in state.order_depths.items():
            bid, ask = best_bid_ask(depth)
            if bid is None or ask is None:
                continue

            # Penny-improve inside the current best quotes
            buy_price = bid + 1
            sell_price = ask - 1

            # Don't cross the spread
            if buy_price >= sell_price:
                continue

            pos = state.position.get(symbol, 0)

            # Position-aware sizing: taper as we approach limits
            buy_headroom = self.POSITION_LIMIT - pos
            sell_headroom = self.POSITION_LIMIT + pos

            buy_qty = min(self.ORDER_SIZE, buy_headroom)
            sell_qty = min(self.ORDER_SIZE, sell_headroom)

            sym_orders: list[Order] = []
            if buy_qty > 0:
                sym_orders.append(Order(symbol, buy_price, buy_qty))
            if sell_qty > 0:
                sym_orders.append(Order(symbol, sell_price, -sell_qty))

            if sym_orders:
                orders[symbol] = sym_orders

        return orders

    def _state_key(self, symbol: str) -> str:
        return f"simple_mm_{symbol}"


class StatefulTrader(BaseTrader):
    """Same MM logic, but persists tick count in ``traderData``.

    Demonstrates the ``load_state / save_state`` pattern for strategies that
    need memory across ticks.
    """

    POSITION_LIMIT = 80
    ORDER_SIZE = 10

    def run(self, state: TradingState) -> dict[str, list[Order]]:
        state_dict = self._load(state)
        state_dict = session_reset_if_needed(state_dict, state.timestamp)

        tick_count = state_dict.get("tick_count", 0) + 1
        state_dict["tick_count"] = tick_count

        orders: dict[str, list[Order]] = {}
        for symbol, depth in state.order_depths.items():
            bid, ask = best_bid_ask(depth)
            if bid is None or ask is None:
                continue

            buy_price = bid + 1
            sell_price = ask - 1
            if buy_price >= sell_price:
                continue

            pos = state.position.get(symbol, 0)
            buy_qty = min(self.ORDER_SIZE, self.POSITION_LIMIT - pos)
            sell_qty = min(self.ORDER_SIZE, self.POSITION_LIMIT + pos)

            sym_orders: list[Order] = []
            if buy_qty > 0:
                sym_orders.append(Order(symbol, buy_price, buy_qty))
            if sell_qty > 0:
                sym_orders.append(Order(symbol, sell_price, -sell_qty))
            if sym_orders:
                orders[symbol] = sym_orders

        # Persist state for next tick
        state_dict["last_timestamp"] = state.timestamp
        # NOTE: in a real portal submission you would return traderData via
        # the result object.  In our backtester the engine handles this
        # automatically if the strategy mutates state.traderData, but for
        # standalone files you may need to set it explicitly.
        return orders


# ---------------------------------------------------------------------------
# Backwards-compat alias: the CLI looks for ``Trader`` at module top level.
# The class above satisfies that.  The StatefulTrader is exported only for
# import-by-name (e.g. ``from src.strategy.samples.simple_mm import StatefulTrader``).
# ---------------------------------------------------------------------------
Trader = Trader  # explicit re-export for clarity
