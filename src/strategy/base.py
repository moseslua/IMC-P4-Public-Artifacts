"""Base trader abstractions and shared helpers for IMC Prosperity 4 strategies.

All strategies in this module are designed for the local backtester.
They import from ``src.core.models`` rather than the portal ``datamodel``.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

Symbol = str  # type alias used throughout the codebase

from src.core.models import Order, OrderDepth, TradingState


# ---------------------------------------------------------------------------
# Position-limit constants (override per-product in subclasses)
# ---------------------------------------------------------------------------

DEFAULT_POSITION_LIMIT = 80


# ---------------------------------------------------------------------------
# Shared helpers — book microstructure
# ---------------------------------------------------------------------------

def best_bid_ask(depth: OrderDepth) -> tuple[int | None, int | None]:
    """Return (best_bid, best_ask) or (None, None) for empty sides."""
    bid = max(depth.buy_orders) if depth.buy_orders else None
    ask = min(depth.sell_orders) if depth.sell_orders else None
    return bid, ask


def mid_price(depth: OrderDepth) -> float | None:
    """Arithmetic mid, or None if either side is empty."""
    bid, ask = best_bid_ask(depth)
    if bid is None or ask is None:
        return None
    return (bid + ask) / 2.0


def spread(depth: OrderDepth) -> int | None:
    """Bid-ask spread in ticks, or None if either side is empty."""
    bid, ask = best_bid_ask(depth)
    if bid is None or ask is None:
        return None
    return ask - bid


def wall_mid(depth: OrderDepth, min_qty: int = 10) -> float | None:
    """Spike-filtered midpoint using first-level-per-side with qty >= min_qty.

    Falls back to ordinary mid if no level meets the qty threshold.
    """
    if not depth.buy_orders or not depth.sell_orders:
        return None

    bids = sorted(depth.buy_orders.items(), key=lambda x: -x[0])
    asks = sorted(depth.sell_orders.items(), key=lambda x: x[0])

    for price, qty in bids:
        if qty >= min_qty:
            best_bid = price
            break
    else:
        best_bid = bids[0][0]

    for price, qty in asks:
        if qty >= min_qty:
            best_ask = price
            break
    else:
        best_ask = asks[0][0]

    return (best_bid + best_ask) / 2.0


def total_depth(depth: OrderDepth) -> tuple[int, int]:
    """Return (total_bid_qty, total_ask_qty)."""
    bid_qty = sum(depth.buy_orders.values())
    ask_qty = sum(depth.sell_orders.values())
    return bid_qty, ask_qty


def order_imbalance(depth: OrderDepth) -> float:
    """Signed order-book imbalance in [-1, 1].

    +1 = all volume on bid side, -1 = all volume on ask side.
    """
    bid_qty, ask_qty = total_depth(depth)
    total = bid_qty + ask_qty
    if total == 0:
        return 0.0
    return (bid_qty - ask_qty) / total


# ---------------------------------------------------------------------------
# Shared helpers — order building
# ---------------------------------------------------------------------------

def make_buy_order(symbol: Symbol, price: int, quantity: int) -> Order:
    """Build a BUY order (positive quantity)."""
    return Order(symbol, price, quantity)


def make_sell_order(symbol: Symbol, price: int, quantity: int) -> Order:
    """Build a SELL order (negative quantity)."""
    return Order(symbol, price, -quantity)


def guard_position_limit(
    orders: list[Order],
    current_position: int,
    limit: int,
) -> list[Order]:
    """Clamp order quantities so ``position + net_qty`` stays inside ``[-limit, +limit]``.

    Applies buys first (they consume the positive headroom), then sells.
    This is a conservative post-filter — call it just before returning from ``run()``.
    """
    allowed_buy = limit - current_position
    allowed_sell = limit + current_position

    out: list[Order] = []
    for o in orders:
        if o.quantity > 0:
            qty = min(o.quantity, allowed_buy)
            if qty > 0:
                out.append(Order(o.symbol, o.price, qty))
                allowed_buy -= qty
        elif o.quantity < 0:
            qty = min(-o.quantity, allowed_sell)
            if qty > 0:
                out.append(Order(o.symbol, o.price, -qty))
                allowed_sell -= qty
    return out


# ---------------------------------------------------------------------------
# Shared helpers — state persistence (traderData)
# ---------------------------------------------------------------------------

def load_state(trader_data: str) -> dict[str, Any]:
    """Decode ``traderData`` JSON into a mutable dict."""
    if not trader_data:
        return {}
    try:
        return json.loads(trader_data)
    except json.JSONDecodeError:
        return {}


def save_state(state_dict: dict[str, Any]) -> str:
    """Encode a state dict into ``traderData`` JSON."""
    return json.dumps(state_dict, separators=(",", ":"))


def session_reset_if_needed(
    state_dict: dict[str, Any],
    current_timestamp: int,
) -> dict[str, Any]:
    """Wipe state when timestamp regresses (new-day start with stale traderData).

    Returns a fresh dict if a reset occurred, otherwise the same dict.
    """
    last_ts = state_dict.get("last_timestamp")
    if last_ts is not None and current_timestamp < last_ts:
        return {"last_timestamp": current_timestamp}
    return state_dict


# ---------------------------------------------------------------------------
# Shared helpers — math
# ---------------------------------------------------------------------------

def clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def ewma_update(prev: float, new: float, alpha: float) -> float:
    """One-step EWMA: ``alpha * new + (1 - alpha) * prev``."""
    return alpha * new + (1.0 - alpha) * prev


# ---------------------------------------------------------------------------
# BaseTrader — abstract strategy contract
# ---------------------------------------------------------------------------

class BaseTrader(ABC):
    """Abstract base for all IMC Prosperity 4 strategies.

    Subclasses must implement ``run(self, state: TradingState)`` and return
    ``dict[Symbol, list[Order]]``.

    The backtester (``src.cli._import_trader``) can load subclasses either:

    - From ``src.strategy.samples`` as regular Python imports, or
    - From standalone ``strategies/*.py`` files that define a top-level ``Trader`` class.

    For the latter, define::

        class Trader(BaseTrader):
            def run(self, state):
                ...
    """

    # Override per subclass / per product
    POSITION_LIMIT: int = DEFAULT_POSITION_LIMIT
    ORDER_SIZE: int = 10

    def __init__(self) -> None:
        self._tick_count = 0

    # -- public API --------------------------------------------------------

    @abstractmethod
    def run(self, state: TradingState) -> dict[Symbol, list[Order]]:
        """Produce orders for the current tick.

        Args:
            state: The full trading state from the exchange.

        Returns:
            Mapping from product symbol to list of orders for that symbol.
        """
        ...

    # -- convenience helpers for subclasses --------------------------------

    def _load(self, state: TradingState) -> dict[str, Any]:
        """Shortcut: decode ``state.traderData`` into a mutable dict."""
        return load_state(state.traderData)

    def _save(self, state_dict: dict[str, Any]) -> str:
        """Shortcut: encode a state dict for ``result.traderData``."""
        return save_state(state_dict)

    def _reset_if_needed(
        self, state_dict: dict[str, Any], timestamp: int
    ) -> dict[str, Any]:
        """Shortcut: ``session_reset_if_needed``."""
        return session_reset_if_needed(state_dict, timestamp)

    def _guard(
        self,
        orders: list[Order],
        current_position: int,
        limit: int | None = None,
    ) -> list[Order]:
        """Shortcut: ``guard_position_limit``."""
        return guard_position_limit(orders, current_position, limit or self.POSITION_LIMIT)

    def _mid(self, depth: OrderDepth) -> float | None:
        """Shortcut: ``mid_price``."""
        return mid_price(depth)

    def _wall_mid(self, depth: OrderDepth, min_qty: int = 10) -> float | None:
        """Shortcut: ``wall_mid``."""
        return wall_mid(depth, min_qty)

    def _bbo(self, depth: OrderDepth) -> tuple[int | None, int | None]:
        """Shortcut: ``best_bid_ask``."""
        return best_bid_ask(depth)
