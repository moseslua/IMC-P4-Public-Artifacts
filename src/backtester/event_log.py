"""Event logging types for the backtester."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.core.models import Listing, Observation, Order, OrderDepth, Trade


RUN_ARTIFACT_SCHEMA_VERSION = 2

@dataclass
class Fill:
    """Record of a single order fill."""
    symbol: str
    price: int
    quantity: int
    side: str  # "BUY" or "SELL"
    fill_source: str  # "depth" or "market_trade"


@dataclass
class TimestepEvent:
    """Full record of what happened at one timestep.

    The first block of fields drives our in-house dashboard and analytics.
    The second block (market_trades / observations / listings / trader_data)
    is only needed by `imc_log_writer` to emit visualizer-compatible logs —
    cheap to carry along since the engine already has the data at hand.
    """
    timestamp: int
    order_depths: dict[str, OrderDepth] = field(default_factory=dict)
    submitted_orders: dict[str, list[Order]] = field(default_factory=dict)
    fills: list[Fill] = field(default_factory=list)
    position: dict[str, int] = field(default_factory=dict)
    pnl: dict[str, float] = field(default_factory=dict)
    cash: dict[str, float] = field(default_factory=dict)
    mid_prices: dict[str, float] = field(default_factory=dict)
    conversions: int = 0
    errors: list[str] = field(default_factory=list)
    # Fields needed to reconstruct the IMC-format log for jmerle's visualizer.
    market_trades: dict[str, list[Trade]] = field(default_factory=dict)
    observations: Observation = field(default_factory=Observation)
    listings: dict[str, Listing] = field(default_factory=dict)
    trader_data: str = ""  # value the strategy RETURNED at this timestep


@dataclass
class BacktestConfig:
    """Configuration for a backtest run."""
    fill_model: str = "intercept"  # "intercept" (authoritative) or "accelerated" (pessimistic floor)
    position_limits: dict[str, int] = field(default_factory=dict)
    conversion_limit: int = 10
    data_dir: str = "tutorial-data"
    # Persist per-tick orderbook snapshots + market_trades when saving the run.
    # Default on for hand-run backtests; off for sweep/compare harnesses.
    capture_detail: bool = True
    orderbook_levels: int = 3


class EventLog:
    """Accumulates TimestepEvent records across a backtest run."""

    def __init__(self) -> None:
        self._events: list[TimestepEvent] = []

    def add_event(self, event: TimestepEvent) -> None:
        self._events.append(event)

    @property
    def events(self) -> list[TimestepEvent]:
        return self._events

    def to_dataframe(self) -> pd.DataFrame:
        """Convert event log to a flat DataFrame for analysis."""
        rows = []
        for ev in self._events:
            for product in ev.position:
                rows.append({
                    "timestamp": ev.timestamp,
                    "product": product,
                    "position": ev.position.get(product, 0),
                    "pnl": ev.pnl.get(product, 0.0),
                    "cash": ev.cash.get(product, 0.0),
                    "mid_price": ev.mid_prices.get(product, 0.0),
                    "num_fills": sum(
                        1 for f in ev.fills if f.symbol == product
                    ),
                    "fill_volume": sum(
                        f.quantity for f in ev.fills if f.symbol == product
                    ),
                    "conversions": ev.conversions,
                    "has_error": len(ev.errors) > 0,
                })
        return pd.DataFrame(rows)

