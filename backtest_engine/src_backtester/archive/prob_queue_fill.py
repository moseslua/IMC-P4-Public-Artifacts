"""ARCHIVED — ProbQueueFill and its helpers.

ARCHIVED 2026-04-21 as part of `backtester-refresh` change §A.

Why archived:
    The engine places fresh orders each timestep and queue state is reset per
    tick inside `ProbQueueFill.on_timestep` (see the "Reset queues for this
    symbol — we place fresh orders each timestep" comment below). The
    multi-tick queue tracking machinery (`PowerProbFunc`, `QueuePosition`,
    `self._prev_depths`) therefore never actually tracks across ticks and the
    model collapses to noisy single-tick estimates. Tier-1 reconciliation
    against portal runs picked `InterceptFill` (100% post-queue-fix) over this
    model definitively.

    Preserved for reference in case a future engine variant persists queue
    state across ticks and needs this machinery.

Production fill-model selection:
    - InterceptFill   (authoritative; Tier-1 100%)
    - AcceleratedFill (pessimistic floor for ship-gate stress tests)
"""

from __future__ import annotations

from src.core.models import Order, OrderDepth, Trade
from src.backtester.event_log import Fill
from src.backtester.fill_models import _check_limits


class PowerProbFunc:
    """Probability function: prob = back^n / (back^n + front^n).

    Returns the probability that a cancellation was BEHIND us in the queue.
    High prob (back >> front) → cancels are behind → we DON'T advance.
    Low prob (front >> back) → cancels are ahead → we DO advance.
    """

    def __init__(self, n: float = 3.0) -> None:
        self.n = n

    def prob(self, front: float, back: float) -> float:
        """Probability that a cancellation was behind us (not advancing)."""
        if front <= 0:
            return 1.0
        if back <= 0:
            return 0.0
        fn = front ** self.n
        bn = back ** self.n
        return bn / (bn + fn)


class QueuePosition:
    """Tracks estimated queue position for a single resting order.

    prob(front, back) = back^n / (back^n + front^n):
      - front >> back → prob ≈ 0 → cancels are mostly ahead → we advance
      - back >> front → prob ≈ 1 → cancels are mostly behind → we don't advance
    """

    def __init__(self, front_q_qty: float) -> None:
        self.front_q_qty = front_q_qty
        self.cum_trade_qty = 0.0  # accumulated trade volume (for depth dedup)

    def advance(self, depth_decrease: float, prob: float) -> None:
        """Advance queue position when depth decreases due to cancellations.

        The depth_decrease should already have trade volume subtracted
        (via cum_trade_qty) so it only reflects cancellations.
        """
        if depth_decrease <= 0:
            return
        self.front_q_qty -= (1.0 - prob) * depth_decrease
        if self.front_q_qty < 0:
            self.front_q_qty = 0.0

    def consume(self, trade_qty: float) -> None:
        """Trades at this level consume from the front of the queue."""
        self.front_q_qty -= trade_qty
        self.cum_trade_qty += trade_qty

    @property
    def is_filled(self) -> bool:
        return self.front_q_qty < 0

    @property
    def fill_qty(self) -> float:
        """How many units past the front we've gone (overshoot)."""
        return -self.front_q_qty if self.front_q_qty < 0 else 0.0


class ProbQueueFill:
    """Probabilistic queue position fill model. ARCHIVED — see module docstring."""

    def __init__(self, power: float = 3.0) -> None:
        self.prob_func = PowerProbFunc(power)
        self._queues: dict[str, dict[int, QueuePosition]] = {}
        self._prev_depths: dict[str, dict[int, int]] = {}

    def _get_depth_snapshot(self, od: OrderDepth) -> dict[int, int]:
        snap: dict[int, int] = {}
        for price, vol in od.buy_orders.items():
            snap[price] = abs(vol)
        for price, vol in od.sell_orders.items():
            snap[price] = abs(vol)
        return snap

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
            curr_depth = self._get_depth_snapshot(od)
            prev_depth = self._prev_depths.get(symbol, {})

            best_bid = max(od.buy_orders.keys()) if od.buy_orders else None
            best_ask = min(od.sell_orders.keys()) if od.sell_orders else None

            trade_vol_at: dict[int, int] = {}
            for t in trades:
                trade_vol_at[t.price] = trade_vol_at.get(t.price, 0) + t.quantity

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
                    if t.price <= mid_for_infer:
                        sell_trade_prices.append(t.price)
                    else:
                        buy_trade_prices.append(t.price)
            min_sell_trade = min(sell_trade_prices) if sell_trade_prices else None
            max_buy_trade = max(buy_trade_prices) if buy_trade_prices else None

            # Reset queues for this symbol — we place fresh orders each timestep
            symbol_queues: dict[int, QueuePosition] = {}

            for order in order_list:
                is_buy = order.quantity > 0
                qty = abs(order.quantity)
                price = abs(order.price) if order.price < 0 else order.price

                if is_buy and best_ask is not None and price >= best_ask:
                    available = abs(od.sell_orders.get(best_ask, 0))
                    fill_qty = min(qty, available) if available > 0 else qty
                    all_fills.append(Fill(
                        symbol=symbol, price=best_ask,
                        quantity=fill_qty, side="BUY", fill_source="depth",
                    ))
                    continue

                if not is_buy and best_bid is not None and price <= best_bid:
                    available = od.buy_orders.get(best_bid, 0)
                    fill_qty = min(qty, available) if available > 0 else qty
                    all_fills.append(Fill(
                        symbol=symbol, price=best_bid,
                        quantity=fill_qty, side="SELL", fill_source="depth",
                    ))
                    continue

                if is_buy:
                    crossed = False
                    if best_ask is not None and best_ask < price:
                        crossed = True
                    if min_sell_trade is not None and min_sell_trade < price:
                        crossed = True
                    if crossed:
                        all_fills.append(Fill(
                            symbol=symbol, price=price,
                            quantity=qty, side="BUY", fill_source="depth",
                        ))
                        continue
                else:
                    crossed = False
                    if best_bid is not None and best_bid > price:
                        crossed = True
                    if max_buy_trade is not None and max_buy_trade > price:
                        crossed = True
                    if crossed:
                        all_fills.append(Fill(
                            symbol=symbol, price=price,
                            quantity=qty, side="SELL", fill_source="depth",
                        ))
                        continue

                total_at_price = curr_depth.get(price, 0)
                if total_at_price == 0:
                    continue

                qp = QueuePosition(float(total_at_price))

                tv = trade_vol_at.get(price, 0)
                if tv > 0:
                    qp.consume(float(tv))

                prev_qty = prev_depth.get(price, total_at_price)
                depth_change = prev_qty - total_at_price
                cancel_change = depth_change - qp.cum_trade_qty
                qp.cum_trade_qty = 0.0

                if cancel_change > 0:
                    front = qp.front_q_qty
                    back = max(0.0, prev_qty - front)
                    prob = self.prob_func.prob(front, back)
                    qp.advance(cancel_change, prob)
                elif cancel_change < 0:
                    qp.front_q_qty = min(qp.front_q_qty, float(total_at_price))

                if qp.is_filled:
                    fill_qty = min(qty, max(1, int(qp.fill_qty)))
                    side = "BUY" if is_buy else "SELL"
                    all_fills.append(Fill(
                        symbol=symbol, price=price,
                        quantity=fill_qty, side=side, fill_source="depth",
                    ))

            self._prev_depths[symbol] = curr_depth

        for fill in all_fills:
            if fill.side == "BUY":
                new_position[fill.symbol] = new_position.get(fill.symbol, 0) + fill.quantity
            else:
                new_position[fill.symbol] = new_position.get(fill.symbol, 0) - fill.quantity

        return all_fills, new_position
