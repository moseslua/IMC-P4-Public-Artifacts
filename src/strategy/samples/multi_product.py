"""Sample strategy: multi-product dispatcher with per-product handlers.

Demonstrates the pattern used in ``strategies/r3_combined_submit.py``:
- Each product gets its own handler function
- Handlers are isolated by try/except so a crash in one product cannot
  starve the others of orders
- State is partitioned per product inside ``traderData``

This is the canonical architecture for trading multiple products in a
single ``Trader`` class.

Usage:
    suite run src/strategy/samples/multi_product.py 1 0
"""

from __future__ import annotations

from typing import Any

from src.core.models import Order, OrderDepth, TradingState
from src.strategy.base import (
    BaseTrader,
    best_bid_ask,
    guard_position_limit,
    load_state,
    save_state,
    session_reset_if_needed,
    wall_mid,
)


# ---------------------------------------------------------------------------
# Product handlers
# ---------------------------------------------------------------------------

def _trade_osmium(
    *,
    depth: OrderDepth,
    position: int,
    timestamp: int,
    state_block: dict[str, Any],
) -> tuple[list[Order], dict[str, Any]]:
    """OSMIUM handler: wall-mid market maker with inventory skew.

    Fair value = wall_mid (spike-filtered midpoint).
    Skew = reservation price shifted by inventory fraction.
    """
    state_block = session_reset_if_needed(state_block, timestamp)

    bid, ask = best_bid_ask(depth)
    if bid is None or ask is None:
        state_block["last_timestamp"] = timestamp
        return [], state_block

    fv = wall_mid(depth, min_qty=10)
    if fv is None:
        fv = (bid + ask) / 2.0

    POSITION_LIMIT = 80
    ORDER_SIZE = 10
    SKEW_INTENSITY = 0.3

    # Inventory skew: shift reservation price away from accumulating side
    skew = SKEW_INTENSITY * (position / POSITION_LIMIT) * (ask - bid)
    res_price = fv + skew

    buy_price = int(min(bid + 1, res_price - 1))
    sell_price = int(max(ask - 1, res_price + 1))

    # Ensure we don't cross
    if buy_price >= sell_price:
        state_block["last_timestamp"] = timestamp
        return [], state_block

    buy_qty = min(ORDER_SIZE, POSITION_LIMIT - position)
    sell_qty = min(ORDER_SIZE, POSITION_LIMIT + position)

    orders: list[Order] = []
    if buy_qty > 0:
        orders.append(Order("ASH_COATED_OSMIUM", buy_price, buy_qty))
    if sell_qty > 0:
        orders.append(Order("ASH_COATED_OSMIUM", sell_price, -sell_qty))

    state_block["last_timestamp"] = timestamp
    return orders, state_block


def _trade_pepper(
    *,
    depth: OrderDepth,
    position: int,
    timestamp: int,
    state_block: dict[str, Any],
) -> tuple[list[Order], dict[str, Any]]:
    """PEPPER handler: linear-ramp fair value with penny-improve make.

    FV = 10_000 + 1000 * (day_fraction) where day_fraction = timestamp / 1_000_000.
    """
    state_block = session_reset_if_needed(state_block, timestamp)

    bid, ask = best_bid_ask(depth)
    if bid is None or ask is None:
        state_block["last_timestamp"] = timestamp
        return [], state_block

    DAY_LENGTH = 1_000_000
    FV = 10_000 + 1000 * (timestamp / DAY_LENGTH)

    POSITION_LIMIT = 80
    ORDER_SIZE = 10
    MIN_EDGE = 1

    buy_price = bid + 1
    sell_price = ask - 1

    # Only quote when we have edge vs FV
    if buy_price > FV - MIN_EDGE and sell_price < FV + MIN_EDGE:
        state_block["last_timestamp"] = timestamp
        return [], state_block

    pos = position
    buy_qty = min(ORDER_SIZE, POSITION_LIMIT - pos)
    sell_qty = min(ORDER_SIZE, POSITION_LIMIT + pos)

    orders: list[Order] = []
    if buy_price <= FV - MIN_EDGE and buy_qty > 0:
        orders.append(Order("INTARIAN_PEPPER_ROOT", buy_price, buy_qty))
    if sell_price >= FV + MIN_EDGE and sell_qty > 0:
        orders.append(Order("INTARIAN_PEPPER_ROOT", sell_price, -sell_qty))

    state_block["last_timestamp"] = timestamp
    return orders, state_block


# ---------------------------------------------------------------------------
# Dispatch table
# ---------------------------------------------------------------------------

PRODUCT_HANDLERS = {
    "ASH_COATED_OSMIUM": _trade_osmium,
    "INTARIAN_PEPPER_ROOT": _trade_pepper,
}


class Trader(BaseTrader):
    """Multi-product dispatcher with failure isolation.

    Iterates over every product in ``state.order_depths``, looks up its
    handler in ``PRODUCT_HANDLERS``, and runs it inside a try/except.
    A crash in OSMIUM cannot prevent PEPPER from trading on the same tick.
    """

    def run(self, state: TradingState) -> dict[str, list[Order]]:
        state_dict = load_state(state.traderData)
        state_dict = session_reset_if_needed(state_dict, state.timestamp)

        all_orders: dict[str, list[Order]] = {}

        for symbol, depth in state.order_depths.items():
            handler = PRODUCT_HANDLERS.get(symbol)
            if handler is None:
                continue

            # Per-product state block
            key = f"__{symbol}"
            block = state_dict.get(key, {})
            position = state.position.get(symbol, 0)

            try:
                orders, new_block = handler(
                    depth=depth,
                    position=position,
                    timestamp=state.timestamp,
                    state_block=block,
                )
            except Exception as exc:
                # Log and swallow — other products must still trade
                print(f"[{symbol}.ERROR] {exc}")
                continue

            if orders:
                all_orders[symbol] = guard_position_limit(
                    orders, position, limit=80,
                )
            state_dict[key] = new_block

        # Persist aggregate state
        state_dict["last_timestamp"] = state.timestamp
        # Backtester does not automatically persist traderData for us,
        # so we stash it on the TradingState object for the engine to pick up.
        state.traderData = save_state(state_dict)
        return all_orders
