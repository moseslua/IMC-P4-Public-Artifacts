"""Sample strategy: fair-value taker.

Compares mid price to a static fair-value anchor.  Takes the ask when
mid < FV - threshold (underpriced) and hits the bid when mid > FV + threshold
(overpriced).  No making — purely aggressive.

This is the simplest possible signal-driven strategy and serves as the
foundation for more sophisticated fair-value models (rolling mid, OLS drift,
etc.).

Usage:
    suite run src/strategy/samples/fv_taker.py 1 0
"""

from __future__ import annotations

from src.core.models import Order, TradingState
from src.strategy.base import BaseTrader, best_bid_ask, mid_price


class Trader(BaseTrader):
    """Fair-value taker with static anchor.

    Configuration (class attributes):
        FV_ANCHOR   — static fair value in price ticks
        EDGE_OPEN   — minimum |mid - FV| to open a position
        EDGE_CLOSE  — |mid - FV| below which we flatten
        ORDER_SIZE  — aggressive quantity per side
    """

    POSITION_LIMIT = 80
    ORDER_SIZE = 10

    FV_ANCHOR = 10_000
    EDGE_OPEN = 5
    EDGE_CLOSE = 1

    def run(self, state: TradingState) -> dict[str, list[Order]]:
        orders: dict[str, list[Order]] = {}

        for symbol, depth in state.order_depths.items():
            bid, ask = best_bid_ask(depth)
            if bid is None or ask is None:
                continue

            mid = mid_price(depth)
            if mid is None:
                continue

            pos = state.position.get(symbol, 0)
            gap = mid - self.FV_ANCHOR

            sym_orders: list[Order] = []

            # Take logic: buy when underpriced, sell when overpriced
            if gap < -self.EDGE_OPEN:
                # Market is cheap vs FV → BUY at ask
                qty = min(self.ORDER_SIZE, self.POSITION_LIMIT - pos)
                if qty > 0:
                    sym_orders.append(Order(symbol, ask, qty))

            elif gap > self.EDGE_OPEN:
                # Market is rich vs FV → SELL at bid
                qty = min(self.ORDER_SIZE, self.POSITION_LIMIT + pos)
                if qty > 0:
                    sym_orders.append(Order(symbol, bid, -qty))

            # Flatten logic: close when price reverts near FV
            if pos > 0 and gap > -self.EDGE_CLOSE:
                qty = min(pos, self.ORDER_SIZE)
                if qty > 0:
                    sym_orders.append(Order(symbol, bid, -qty))
            elif pos < 0 and gap < self.EDGE_CLOSE:
                qty = min(-pos, self.ORDER_SIZE)
                if qty > 0:
                    sym_orders.append(Order(symbol, ask, qty))

            if sym_orders:
                orders[symbol] = sym_orders

        return orders
