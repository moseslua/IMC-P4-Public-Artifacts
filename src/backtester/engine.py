"""Backtest execution engine."""

from __future__ import annotations

import copy
import numbers
import traceback
from typing import Any, Protocol

from src.backtester.conversions import process_conversion
from src.backtester.event_log import BacktestConfig, EventLog, Fill, TimestepEvent
from src.backtester.fill_models import create_fill_model
from src.backtester.reconcile.mid_rules import portal_mid
from src.core.loader import DataLoader
from src.core.models import Order, Trade, TradingState
from src.options.r3 import R3_POSITION_LIMITS
from src.options.r4 import R4_POSITION_LIMITS


class TraderProtocol(Protocol):
    """Protocol matching IMC's Trader contract."""
    def run(self, state: TradingState) -> tuple[dict[str, list[Order]], int, str]: ...


# Default position limits per product.
# Tutorial (Round 0) and P3 carry-overs: 50 per-side.
# Round 1 P4: ±80 confirmed for both products via portal probe run 126955.
DEFAULT_LIMITS: dict[str, int] = {
    "EMERALDS": 50,
    "TOMATOES": 50,
    "RAINFOREST_RESIN": 50,
    "KELP": 50,
    "SQUID_INK": 50,
    "ASH_COATED_OSMIUM": 80,
    "INTARIAN_PEPPER_ROOT": 80,
    **R3_POSITION_LIMITS,
    **R4_POSITION_LIMITS,
}

def _validate_submitted_orders(
    orders: object,
    known_products: set[str] | None = None,
 ) -> dict[str, list[Order]]:
    if not isinstance(orders, dict):
        raise TypeError(
            "Trader.run() orders must be a dict[str, list[Order]] or a supported tuple shape"
        )
    validated: dict[str, list[Order]] = {}
    for symbol, order_list in orders.items():
        if not isinstance(symbol, str):
            raise TypeError("Trader.run() order keys must be product symbols (str)")
        if known_products is not None and symbol not in known_products:
            raise TypeError(
                "Trader.run() orders contain unknown product "
                f"{symbol!r}; expected one of {sorted(known_products)}"
            )
        if not isinstance(order_list, list):
            raise TypeError(
                f"Trader.run() orders[{symbol!r}] must be a list[Order], "
                f"got {type(order_list).__name__}"
            )
        normalized_orders: list[Order] = []
        for idx, order in enumerate(order_list):
            if not isinstance(order, Order):
                raise TypeError(
                    f"Trader.run() orders[{symbol!r}][{idx}] must be Order, "
                    f"got {type(order).__name__}"
                )
            if not isinstance(order.price, numbers.Integral) or isinstance(order.price, bool):
                raise TypeError(
                    f"Trader.run() orders[{symbol!r}][{idx}].price must be int, "
                    f"got {type(order.price).__name__}"
                )
            if not isinstance(order.quantity, numbers.Integral) or isinstance(order.quantity, bool):
                raise TypeError(
                    f"Trader.run() orders[{symbol!r}][{idx}].quantity must be int, "
                    f"got {type(order.quantity).__name__}"
                )
            if order.symbol != symbol:
                raise TypeError(
                    f"Trader.run() orders[{symbol!r}][{idx}] has symbol "
                    f"{order.symbol!r}; expected {symbol!r}"
                )
            normalized_orders.append(Order(symbol, int(order.price), int(order.quantity)))
        validated[symbol] = normalized_orders
    return validated


def _parse_trader_result(
    result: object,
    known_products: set[str],
) -> tuple[dict[str, list[Order]], int, str | None]:
    """Normalize supported IMC trader return shapes.

    Supported forms are:
    - `dict[str, list[Order]]`
    - `(orders, conversions)`
    - `(orders, conversions, traderData)`
    """
    if isinstance(result, dict):
        return _validate_submitted_orders(result, known_products), 0, None

    if not isinstance(result, tuple):
        raise TypeError(
            "Trader.run() must return orders dict, (orders, conversions), "
            "or (orders, conversions, traderData)"
        )
    if len(result) == 2:
        orders, conversions = result
        trader_data: object = None
        trader_data_provided = False
    elif len(result) == 3:
        orders, conversions, trader_data = result
        trader_data_provided = True
    else:
        raise TypeError(
            f"Trader.run() returned tuple length {len(result)}; expected 2 or 3"
        )

    validated_orders = _validate_submitted_orders(orders, known_products)
    if not isinstance(conversions, numbers.Integral) or isinstance(conversions, bool):
        raise TypeError(
            f"Trader.run() conversions must be int, got {type(conversions).__name__}"
        )
    if trader_data_provided and not isinstance(trader_data, str):
        raise TypeError(
            f"Trader.run() traderData must be str when provided, got {type(trader_data).__name__}"
        )
    return validated_orders, int(conversions), trader_data if trader_data_provided else None


class BacktestEngine:
    """Replays historical data against a strategy, producing an EventLog."""

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()
        self.loader = DataLoader(self.config.data_dir)
        self.fill_model = create_fill_model(self.config)

    def run(
        self,
        trader: Any,
        round_num: int,
        day: int,
        *,
        initial_position: dict[str, int] | None = None,
        initial_trader_data: str = "",
    ) -> EventLog:
        """Run a backtest for a single day.

        Args:
            trader: Object with a `run(state) -> (orders, conversions, traderData)` method.
            round_num: Round number.
            day: Day number.
            initial_position: Starting position (default all zeros).
            initial_trader_data: Initial traderData string.

        Returns:
            EventLog with full timestep-by-timestep results.
        """
        timesteps = self.loader.load(round_num, day)
        if not timesteps:
            return EventLog()

        # Determine products and limits
        products = set(timesteps[0].state.order_depths.keys())
        limits = dict(DEFAULT_LIMITS)
        limits.update(self.config.position_limits)
        missing_limits = sorted(p for p in products if p not in limits)
        if missing_limits:
            raise ValueError(
                "No position limits configured for products "
                f"{missing_limits}. Set BacktestConfig.position_limits or update DEFAULT_LIMITS."
            )
        # Initialize state
        position = dict(initial_position or {p: 0 for p in products})
        trader_data = initial_trader_data
        prev_fills: list[Fill] = []
        cash: dict[str, float] = {p: 0.0 for p in products}
        last_mid: dict[str, float] = {}  # fallback mid prices

        event_log = EventLog()

        for td in timesteps:
            ts = td.state.timestamp
            errors: list[str] = []

            # Build own_trades from previous timestep's fills
            own_trades: dict[str, list[Trade]] = {p: [] for p in products}
            for fill in prev_fills:
                own_trades.setdefault(fill.symbol, []).append(Trade(
                    symbol=fill.symbol,
                    price=fill.price,
                    quantity=fill.quantity,
                    buyer="SUBMISSION" if fill.side == "BUY" else "",
                    seller="SUBMISSION" if fill.side == "SELL" else "",
                    timestamp=ts,
                ))

            # Construct TradingState
            state = TradingState(
                traderData=trader_data,
                timestamp=ts,
                listings=copy.deepcopy(td.state.listings),
                order_depths=copy.deepcopy(td.state.order_depths),
                own_trades=own_trades,
                market_trades=copy.deepcopy(td.state.market_trades),
                position=dict(position),
                observations=copy.deepcopy(td.state.observations),
            )

            # Snapshot pre-order book for event log
            pre_depths = copy.deepcopy(td.state.order_depths)

            # Call strategy with crash isolation
            submitted_orders: dict[str, list[Order]] = {}
            conversions_req = 0
            new_trader_data = trader_data

            try:
                result = trader.run(state)
                submitted_orders, conversions_req, parsed_trader_data = (
                    _parse_trader_result(result, products)
                )
                if parsed_trader_data is not None:
                    new_trader_data = parsed_trader_data
                elif state.traderData != trader_data:
                    if not isinstance(state.traderData, str):
                        raise TypeError(
                            "Trader.run() mutated state.traderData to non-str "
                            f"{type(state.traderData).__name__}"
                        )
                    new_trader_data = state.traderData
            except Exception as e:
                errors.append(f"{type(e).__name__}: {e}\n{traceback.format_exc()}")

            # Process orders via fill model (only if no crash)
            fills: list[Fill] = []
            new_position = dict(position)

            if not errors and submitted_orders:
                fills, new_position = self.fill_model.on_timestep(
                    submitted_orders,
                    td.state.order_depths,
                    td.state.market_trades,
                    position,
                    limits,
                )

            # Process conversions
            actual_conversions = 0
            if not errors and conversions_req != 0:
                for symbol in products:
                    conv, conv_pnl = process_conversion(
                        conversions_req,
                        symbol,
                        new_position.get(symbol, 0),
                        td.state.observations,
                        self.config.conversion_limit,
                    )
                    if conv != 0:
                        new_position[symbol] = new_position.get(symbol, 0) - conv
                        cash[symbol] = cash.get(symbol, 0.0) + conv_pnl
                        actual_conversions += conv

            # Cash-based PnL: cash from fills + position × mid_price
            mid_prices: dict[str, float] = {}
            pnl: dict[str, float] = {}

            for p in products:
                # Update cash from fills
                for fill in fills:
                    if fill.symbol != p:
                        continue
                    if fill.side == "BUY":
                        cash[p] -= fill.price * fill.quantity
                    else:
                        cash[p] += fill.price * fill.quantity

                # Compute mid price with fallback
                mid = portal_mid(td.state.order_depths.get(p))
                if mid is not None:
                    last_mid[p] = mid
                    mid_prices[p] = mid
                elif p in last_mid:
                    mid_prices[p] = last_mid[p]
                else:
                    mid_prices[p] = 0.0

                # PnL = cash + position × mid
                pnl[p] = cash.get(p, 0.0) + new_position.get(p, 0) * mid_prices[p]

            # Record event
            event = TimestepEvent(
                timestamp=ts,
                order_depths=pre_depths,
                submitted_orders=copy.deepcopy(submitted_orders),
                fills=fills,
                position=dict(new_position),
                pnl=pnl,
                cash=dict(cash),
                mid_prices=mid_prices,
                conversions=actual_conversions,
                errors=errors,
                # IMC-visualizer fields: captured straight from the sources
                # above. The trader sees deep-copied state inputs, while the
                # event log preserves the original market snapshot for replay.
                market_trades=td.state.market_trades,
                observations=td.state.observations,
                listings=td.state.listings,
                trader_data=new_trader_data if not errors else trader_data,
            )
            event_log.add_event(event)

            # Update state for next timestep
            position = new_position
            trader_data = new_trader_data if not errors else trader_data
            prev_fills = fills

        return event_log

    def run_multi(
        self,
        trader: Any,
        round_num: int,
        days: list[int],
    ) -> EventLog:
        """Run a backtest across multiple days with position carry-forward.

        Args:
            trader: Strategy instance.
            round_num: Round number.
            days: List of day numbers to run in order.

        Returns:
            Combined EventLog from all days.
        """
        combined_log = EventLog()
        position: dict[str, int] | None = None
        trader_data = ""

        for day in days:
            day_log = self.run(
                trader,
                round_num,
                day,
                initial_position=position,
                initial_trader_data=trader_data,
            )

            for event in day_log.events:
                combined_log.add_event(event)

            # Carry forward from last event
            if day_log.events:
                last = day_log.events[-1]
                position = dict(last.position)
                trader_data = last.trader_data
        return combined_log
