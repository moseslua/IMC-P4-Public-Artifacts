"""Order matching engine for the backtester."""

from __future__ import annotations

from src.core.models import Order, OrderDepth, Trade
from src.backtester.event_log import Fill


def check_position_limits(
    orders: dict[str, list[Order]],
    position: dict[str, int],
    limits: dict[str, int],
) -> dict[str, list[Order]]:
    """Check position limits and cancel all orders for products that would breach.

    IMC cancels ALL orders for a product if worst-case fill exceeds the limit.
    Returns the filtered orders dict (products that breach are removed entirely).
    """
    valid_orders: dict[str, list[Order]] = {}
    for symbol, order_list in orders.items():
        if not order_list:
            continue
        limit = limits.get(symbol)
        if limit is None:
            valid_orders[symbol] = order_list
            continue

        cur_pos = position.get(symbol, 0)
        total_buy = sum(o.quantity for o in order_list if o.quantity > 0)
        total_sell = sum(abs(o.quantity) for o in order_list if o.quantity < 0)

        max_long = cur_pos + total_buy
        max_short = cur_pos - total_sell

        if max_long > limit or max_short < -limit:
            # Breach: cancel ALL orders for this product
            continue

        valid_orders[symbol] = order_list

    return valid_orders


def match_depth_orders(
    orders: list[Order],
    order_depth: OrderDepth,
    symbol: str,
) -> tuple[list[Fill], dict[int, int], dict[int, int]]:
    """Match orders against resting orderbook depth.

    Returns (fills, remaining_buy_orders_depth, remaining_sell_orders_depth).
    The remaining depths are the orderbook after consumption.
    """
    fills: list[Fill] = []

    # Copy depths so we can consume
    asks = dict(order_depth.sell_orders)  # price -> negative vol
    bids = dict(order_depth.buy_orders)   # price -> positive vol

    # Track remaining unfilled quantity per order
    order_remaining: dict[int, int] = {}  # index -> remaining qty
    for i, o in enumerate(orders):
        order_remaining[i] = abs(o.quantity)

    # Process buy orders against asks (cheapest ask first)
    buy_orders = [(i, o) for i, o in enumerate(orders) if o.quantity > 0]
    for i, order in buy_orders:
        remaining = order_remaining[i]
        if remaining <= 0:
            continue

        # Sort asks ascending by price
        sorted_asks = sorted(
            ((p, abs(v)) for p, v in asks.items() if v != 0),
            key=lambda x: x[0],
        )
        for ask_price, ask_vol in sorted_asks:
            if ask_price > order.price:
                break  # Can't cross at this price
            if remaining <= 0:
                break

            fill_qty = min(remaining, ask_vol)
            fills.append(Fill(
                symbol=symbol,
                price=ask_price,
                quantity=fill_qty,
                side="BUY",
                fill_source="depth",
            ))
            remaining -= fill_qty

            # Update ask depth
            current = abs(asks.get(ask_price, 0))
            new_vol = current - fill_qty
            if new_vol <= 0:
                asks.pop(ask_price, None)
            else:
                asks[ask_price] = -new_vol

        order_remaining[i] = remaining

    # Process sell orders against bids (highest bid first)
    sell_orders = [(i, o) for i, o in enumerate(orders) if o.quantity < 0]
    for i, order in sell_orders:
        remaining = order_remaining[i]
        if remaining <= 0:
            continue

        sorted_bids = sorted(
            ((p, v) for p, v in bids.items() if v != 0),
            key=lambda x: -x[0],
        )
        for bid_price, bid_vol in sorted_bids:
            if bid_price < order.price:
                break
            if remaining <= 0:
                break

            fill_qty = min(remaining, bid_vol)
            fills.append(Fill(
                symbol=symbol,
                price=bid_price,
                quantity=fill_qty,
                side="SELL",
                fill_source="depth",
            ))
            remaining -= fill_qty

            current = bids.get(bid_price, 0)
            new_vol = current - fill_qty
            if new_vol <= 0:
                bids.pop(bid_price, None)
            else:
                bids[bid_price] = new_vol

        order_remaining[i] = remaining

    return fills, order_remaining


def match_market_trades(
    orders: list[Order],
    order_remaining: dict[int, int],
    market_trades: list[Trade],
    match_mode: str,
    fill_mode: str,
    symbol: str,
) -> list[Fill]:
    """Match remaining unfilled order quantity against market trades.

    Args:
        orders: Original order list.
        order_remaining: {order_index: remaining_qty} from depth matching.
        market_trades: Trades that occurred at this timestep.
        match_mode: "all", "worse", or "none".
        fill_mode: "yours" or "realistic".
        symbol: Product symbol.
    """
    if match_mode == "none":
        return []

    fills: list[Fill] = []

    # Track consumed market trade volume
    trade_remaining: dict[int, int] = {
        i: t.quantity for i, t in enumerate(market_trades)
    }

    for order_idx, order in enumerate(orders):
        remaining = order_remaining.get(order_idx, 0)
        if remaining <= 0:
            continue

        is_buy = order.quantity > 0

        for trade_idx, trade in enumerate(market_trades):
            t_remaining = trade_remaining.get(trade_idx, 0)
            if t_remaining <= 0:
                continue
            if remaining <= 0:
                break

            # Check if this trade is compatible
            if is_buy:
                if match_mode == "worse":
                    # Trade price must be >= order price (worse for seller = better for us)
                    if trade.price < order.price:
                        continue
                elif match_mode == "all":
                    pass  # any trade is fine
            else:
                if match_mode == "worse":
                    # Trade price must be <= order price (worse for buyer)
                    if trade.price > order.price:
                        continue
                elif match_mode == "all":
                    pass

            fill_qty = min(remaining, t_remaining)

            if fill_mode == "realistic":
                if is_buy:
                    fill_price = min(order.price, trade.price)
                else:
                    fill_price = max(order.price, trade.price)
            else:
                fill_price = order.price

            fills.append(Fill(
                symbol=symbol,
                price=fill_price,
                quantity=fill_qty,
                side="BUY" if is_buy else "SELL",
                fill_source="market_trade",
            ))
            remaining -= fill_qty
            trade_remaining[trade_idx] = t_remaining - fill_qty

        order_remaining[order_idx] = remaining

    return fills


def process_orders(
    orders: dict[str, list[Order]],
    order_depths: dict[str, OrderDepth],
    market_trades: dict[str, list[Trade]],
    position: dict[str, int],
    limits: dict[str, int],
    match_trades: str = "all",
    fill_mode: str = "yours",
) -> tuple[list[Fill], dict[str, int]]:
    """Top-level order processing: position check → depth match → market trade match.

    Returns (all_fills, updated_position).
    """
    # Step 1: Position limit check
    valid_orders = check_position_limits(orders, position, limits)

    all_fills: list[Fill] = []
    new_position = dict(position)

    for symbol, order_list in valid_orders.items():
        if not order_list:
            continue

        od = order_depths.get(symbol, OrderDepth())
        trades = market_trades.get(symbol, [])

        # Step 2: Depth matching
        depth_fills, order_remaining = match_depth_orders(order_list, od, symbol)
        all_fills.extend(depth_fills)

        # Step 3: Market trade matching
        if match_trades != "none":
            mt_fills = match_market_trades(
                order_list, order_remaining, trades,
                match_trades, fill_mode, symbol,
            )
            all_fills.extend(mt_fills)

    # Update positions from fills
    for fill in all_fills:
        if fill.side == "BUY":
            new_position[fill.symbol] = new_position.get(fill.symbol, 0) + fill.quantity
        else:
            new_position[fill.symbol] = new_position.get(fill.symbol, 0) - fill.quantity

    return all_fills, new_position
