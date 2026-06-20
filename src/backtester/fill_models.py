"""Pluggable fill models for the backtester.

Active models:
    InterceptFill    — matches Prosperity simulator; Tier-1 100% post-queue-fix
    AcceleratedFill  — no queue, strict crossing only (pessimistic floor)

Archived models live in `src/backtester/archive/` — see that README for why.
"""

from __future__ import annotations

from typing import Protocol

from src.core.models import Order, OrderDepth, Trade
from src.backtester.event_log import BacktestConfig, Fill


class FillModel(Protocol):
    """Protocol for all fill model implementations."""

    def on_timestep(
        self,
        orders: dict[str, list[Order]],
        order_depths: dict[str, OrderDepth],
        market_trades: dict[str, list[Trade]],
        position: dict[str, int],
        limits: dict[str, int],
    ) -> tuple[list[Fill], dict[str, int]]:
        """Process orders and return (fills, new_position)."""
        ...


# ---------------------------------------------------------------------------
# Shared: position limit checking
# ---------------------------------------------------------------------------

def _check_limits(
    orders: dict[str, list[Order]],
    position: dict[str, int],
    limits: dict[str, int],
) -> dict[str, list[Order]]:
    """Filter orders per-side if worst-case fill breaches limit.

    Matches platform behavior (confirmed by Tomas + jmerle's backtester):
    buys and sells are checked independently. If buys breach, only buys
    are removed. Sells are kept (and vice versa).
    """
    valid: dict[str, list[Order]] = {}
    for symbol, order_list in orders.items():
        if not order_list:
            continue
        limit = limits.get(symbol)
        if limit is None:
            valid[symbol] = order_list
            continue
        cur = position.get(symbol, 0)
        total_buy = sum(o.quantity for o in order_list if o.quantity > 0)
        total_sell = sum(abs(o.quantity) for o in order_list if o.quantity < 0)

        buys_ok = cur + total_buy <= limit
        sells_ok = cur - total_sell >= -limit

        if buys_ok and sells_ok:
            valid[symbol] = order_list
        elif buys_ok:
            # Only sells breach — keep buys
            kept = [o for o in order_list if o.quantity > 0]
            if kept:
                valid[symbol] = kept
        elif sells_ok:
            # Only buys breach — keep sells
            kept = [o for o in order_list if o.quantity < 0]
            if kept:
                valid[symbol] = kept
        # else: both breach — remove all
    return valid


# ---------------------------------------------------------------------------
# Accelerated Fill Model
# ---------------------------------------------------------------------------

class AcceleratedFill:
    """No-queue fill model. Orders fill only on strict price crossing.

    Aggressive orders (crossing the spread at submission) fill immediately
    at the resting book price. Passive orders fill only when the market
    strictly crosses through their price level.
    """

    def on_timestep(
        self,
        orders: dict[str, list[Order]],
        order_depths: dict[str, OrderDepth],
        market_trades: dict[str, list[Trade]],
        position: dict[str, int],
        limits: dict[str, int],
    ) -> tuple[list[Fill], dict[str, int]]:
        valid_orders = _check_limits(orders, position, limits)
        all_fills: list[Fill] = []
        new_position = dict(position)

        for symbol, order_list in valid_orders.items():
            od = order_depths.get(symbol, OrderDepth())
            trades = market_trades.get(symbol, [])

            best_bid = max(od.buy_orders.keys()) if od.buy_orders else None
            best_ask = min(od.sell_orders.keys()) if od.sell_orders else None

            # Lowest sell trade price, highest buy trade price
            # When buyer/seller is known, use it directly.
            # When unknown (empty), infer side from price vs mid:
            #   trade at price <= mid → likely aggressive sell (hitting bid)
            #   trade at price > mid → likely aggressive buy (hitting ask)
            mid_for_infer = ((best_bid + best_ask) / 2.0) if (best_bid is not None and best_ask is not None) else None
            sell_trade_prices: list[int] = []
            buy_trade_prices: list[int] = []
            for t in trades:
                has_seller = bool(t.seller) and t.seller != "SUBMISSION"
                has_buyer = bool(t.buyer) and t.buyer != "SUBMISSION"
                if has_seller:
                    sell_trade_prices.append(t.price)
                elif has_buyer:
                    buy_trade_prices.append(t.price)
                elif mid_for_infer is not None:
                    # Infer side from price vs mid
                    if t.price <= mid_for_infer:
                        sell_trade_prices.append(t.price)
                    else:
                        buy_trade_prices.append(t.price)
            min_sell_trade = min(sell_trade_prices) if sell_trade_prices else None
            max_buy_trade = max(buy_trade_prices) if buy_trade_prices else None

            for order in order_list:
                is_buy = order.quantity > 0
                qty = abs(order.quantity)

                if is_buy:
                    # Aggressive: our buy price >= best ask → fill at ask price
                    if best_ask is not None and order.price >= best_ask:
                        fill_price = best_ask
                        # Consume available depth at ask
                        available = abs(od.sell_orders.get(best_ask, 0))
                        fill_qty = min(qty, available) if available > 0 else qty
                        all_fills.append(Fill(
                            symbol=symbol,
                            price=fill_price,
                            quantity=fill_qty,
                            side="BUY",
                            fill_source="depth",
                        ))
                        continue

                    # Passive: strict crossing only
                    crossed = False
                    if best_ask is not None and best_ask < order.price:
                        crossed = True
                    if min_sell_trade is not None and min_sell_trade < order.price:
                        crossed = True

                    if crossed:
                        all_fills.append(Fill(
                            symbol=symbol,
                            price=order.price,
                            quantity=qty,
                            side="BUY",
                            fill_source="depth",
                        ))
                else:
                    sell_price = abs(order.price) if order.price < 0 else order.price

                    # Aggressive: our sell price <= best bid → fill at bid price
                    if best_bid is not None and sell_price <= best_bid:
                        fill_price = best_bid
                        available = od.buy_orders.get(best_bid, 0)
                        fill_qty = min(qty, available) if available > 0 else qty
                        all_fills.append(Fill(
                            symbol=symbol,
                            price=fill_price,
                            quantity=fill_qty,
                            side="SELL",
                            fill_source="depth",
                        ))
                        continue

                    # Passive: strict crossing only
                    crossed = False
                    if best_bid is not None and best_bid > sell_price:
                        crossed = True
                    if max_buy_trade is not None and max_buy_trade > sell_price:
                        crossed = True

                    if crossed:
                        all_fills.append(Fill(
                            symbol=symbol,
                            price=sell_price,
                            quantity=qty,
                            side="SELL",
                            fill_source="depth",
                        ))

        # Update positions
        for fill in all_fills:
            if fill.side == "BUY":
                new_position[fill.symbol] = new_position.get(fill.symbol, 0) + fill.quantity
            else:
                new_position[fill.symbol] = new_position.get(fill.symbol, 0) - fill.quantity

        return all_fills, new_position


# ---------------------------------------------------------------------------
# Intercept Fill Model (matches Prosperity simulator mechanics)
# ---------------------------------------------------------------------------

class InterceptFill:
    """Fill model matching the Prosperity simulator's matching engine.

    Based on probe analysis (submissions 7914, 7950, 7960) and verified by
    portal-replay reconciliation (reports/verification/backtest-engine-report.md):

    - Orders are IOC: no state persists across ticks.
    - Aggressive fills: order crosses spread → fill from resting depth.
    - Passive fills: order sits at or inside bot spread → intercepts bot
      aggressive flow from market_trades.
    - **Queue awareness (queue-aware-intercept-fill)**: when our passive order
      sits AT a price where bot depth already rests, the existing depth
      consumes aggressive flow first (FIFO); only the excess is available for
      our interception. At prices strictly inside the spread there is no
      existing queue, and the subtraction is a no-op. Multiple of our own
      orders at the same price share the remaining allowance in submit order.
    """

    def on_timestep(
        self,
        orders: dict[str, list[Order]],
        order_depths: dict[str, OrderDepth],
        market_trades: dict[str, list[Trade]],
        position: dict[str, int],
        limits: dict[str, int],
    ) -> tuple[list[Fill], dict[str, int]]:
        valid_orders = _check_limits(orders, position, limits)
        all_fills: list[Fill] = []
        new_position = dict(position)

        for symbol, order_list in valid_orders.items():
            od = order_depths.get(symbol, OrderDepth())
            trades = market_trades.get(symbol, [])

            best_bid = max(od.buy_orders.keys()) if od.buy_orders else None
            best_ask = min(od.sell_orders.keys()) if od.sell_orders else None
            mid = ((best_bid + best_ask) / 2.0) if (best_bid is not None and best_ask is not None) else None

            # Track consumed depth within this timestep (multiple orders share book)
            consumed_ask: dict[int, int] = {}  # price → consumed qty
            consumed_bid: dict[int, int] = {}

            # Queue awareness: existing depth at each price is "ahead of us".
            # We treat this as a budget aggressive flow must drain before
            # reaching our passive orders. Budget is shared across our own
            # same-price orders within the tick (see `_queue_budget_for` below).
            # buy_queue: depth on the bid side indexed by bid price (for our BUY passives)
            # sell_queue: depth on the ask side indexed by ask price (for our SELL passives)
            buy_queue: dict[int, int] = {p: v for p, v in od.buy_orders.items() if v > 0}
            sell_queue: dict[int, int] = {p: abs(v) for p, v in od.sell_orders.items() if v != 0}

            # Classify market trades by aggressor side, with consumable quantities.
            # Filter non-interceptable flow: a bot-bot trade whose price is
            # strictly better than the snapshot's best bid/ask (e.g. a sell
            # at price < best_bid, or a buy at price > best_ask) represents
            # a step-3 match under a different book state, not step-5 flow a
            # passive order could have intercepted. Skip those.
            sell_flow: list[list] = []  # [[price, remaining_qty], ...] — aggressive sells
            buy_flow: list[list] = []   # [[price, remaining_qty], ...] — aggressive buys
            for t in trades:
                if t.buyer == "SUBMISSION" or t.seller == "SUBMISSION":
                    continue
                has_seller = bool(t.seller)
                has_buyer = bool(t.buyer)
                if has_seller and not has_buyer:
                    if best_bid is not None and t.price < best_bid:
                        continue  # non-interceptable: better than book bid
                    sell_flow.append([t.price, t.quantity])
                elif has_buyer and not has_seller:
                    if best_ask is not None and t.price > best_ask:
                        continue  # non-interceptable: better than book ask
                    buy_flow.append([t.price, t.quantity])
                elif mid is not None:
                    if t.price <= mid:
                        if best_bid is not None and t.price < best_bid:
                            continue
                        sell_flow.append([t.price, t.quantity])
                    else:
                        if best_ask is not None and t.price > best_ask:
                            continue
                        buy_flow.append([t.price, t.quantity])

            for order in order_list:
                is_buy = order.quantity > 0
                qty = abs(order.quantity)
                price = abs(order.price) if order.price < 0 else order.price

                if is_buy:
                    # Aggressive: walk ask levels ascending where level <= order price
                    if best_ask is not None and price >= best_ask:
                        remaining = qty
                        for ask_px in sorted(p for p in od.sell_orders if p <= price):
                            if remaining <= 0:
                                break
                            available = abs(od.sell_orders[ask_px]) - consumed_ask.get(ask_px, 0)
                            if available <= 0:
                                continue
                            fill_qty = min(remaining, available)
                            all_fills.append(Fill(
                                symbol=symbol, price=ask_px,
                                quantity=fill_qty, side="BUY", fill_source="depth",
                            ))
                            consumed_ask[ask_px] = consumed_ask.get(ask_px, 0) + fill_qty
                            remaining -= fill_qty
                        continue

                    # Passive: intercept bot aggressive sells at price <= our bid,
                    # but only AFTER any existing bid-side queue at OUR price is drained.
                    remaining = qty
                    for flow_entry in sell_flow:
                        if remaining <= 0:
                            break
                        if flow_entry[0] <= price and flow_entry[1] > 0:
                            # Drain existing queue at our price first
                            queue_ahead = buy_queue.get(price, 0)
                            if queue_ahead > 0:
                                consumed = min(queue_ahead, flow_entry[1])
                                buy_queue[price] = queue_ahead - consumed
                                flow_entry[1] -= consumed
                                if flow_entry[1] <= 0:
                                    continue
                            fill_qty = min(remaining, flow_entry[1])
                            all_fills.append(Fill(
                                symbol=symbol, price=price,
                                quantity=fill_qty, side="BUY", fill_source="market_trade",
                            ))
                            flow_entry[1] -= fill_qty
                            remaining -= fill_qty
                else:
                    # Aggressive: walk bid levels descending where level >= order price
                    if best_bid is not None and price <= best_bid:
                        remaining = qty
                        for bid_px in sorted((p for p in od.buy_orders if p >= price), reverse=True):
                            if remaining <= 0:
                                break
                            available = od.buy_orders[bid_px] - consumed_bid.get(bid_px, 0)
                            if available <= 0:
                                continue
                            fill_qty = min(remaining, available)
                            all_fills.append(Fill(
                                symbol=symbol, price=bid_px,
                                quantity=fill_qty, side="SELL", fill_source="depth",
                            ))
                            consumed_bid[bid_px] = consumed_bid.get(bid_px, 0) + fill_qty
                            remaining -= fill_qty
                        continue

                    # Passive: intercept bot aggressive buys at price >= our ask,
                    # but only AFTER any existing ask-side queue at OUR price is drained.
                    remaining = qty
                    for flow_entry in buy_flow:
                        if remaining <= 0:
                            break
                        if flow_entry[0] >= price and flow_entry[1] > 0:
                            queue_ahead = sell_queue.get(price, 0)
                            if queue_ahead > 0:
                                consumed = min(queue_ahead, flow_entry[1])
                                sell_queue[price] = queue_ahead - consumed
                                flow_entry[1] -= consumed
                                if flow_entry[1] <= 0:
                                    continue
                            fill_qty = min(remaining, flow_entry[1])
                            all_fills.append(Fill(
                                symbol=symbol, price=price,
                                quantity=fill_qty, side="SELL", fill_source="market_trade",
                            ))
                            flow_entry[1] -= fill_qty
                            remaining -= fill_qty

        # Update positions
        for fill in all_fills:
            if fill.side == "BUY":
                new_position[fill.symbol] = new_position.get(fill.symbol, 0) + fill.quantity
            else:
                new_position[fill.symbol] = new_position.get(fill.symbol, 0) - fill.quantity

        return all_fills, new_position


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_ARCHIVED_MODELS = {"prob_queue", "legacy"}


def create_fill_model(config: BacktestConfig) -> FillModel:
    """Create the appropriate fill model from config."""
    if config.fill_model == "intercept":
        return InterceptFill()
    if config.fill_model == "accelerated":
        return AcceleratedFill()
    if config.fill_model in _ARCHIVED_MODELS:
        raise ValueError(
            f"model {config.fill_model!r} archived — see src/backtester/archive/README.md; "
            f"use 'intercept' (authoritative) or 'accelerated' (pessimistic floor)"
        )
    raise ValueError(f"Unknown fill model: {config.fill_model!r}")
