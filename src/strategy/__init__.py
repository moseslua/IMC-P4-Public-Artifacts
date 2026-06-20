"""Strategy framework for IMC Prosperity 4.

Provides:
  - ``BaseTrader`` — abstract base class with shared helpers
  - ``registry`` — strategy discovery and loading
  - ``samples`` — reference implementations demonstrating common patterns

Quick start::

    from src.strategy import BaseTrader, registry

    # List built-in samples
    print(registry.list_sample_strategies())

    # Load and run a sample
    trader = registry.load("sample:simple_mm")
    orders = trader.run(state)

    # Load a strategy from disk
    trader = registry.load("strategies/my_strategy.py")
"""

from __future__ import annotations

from src.strategy.base import (
    BaseTrader,
    best_bid_ask,
    clip,
    ewma_update,
    guard_position_limit,
    load_state,
    mid_price,
    order_imbalance,
    save_state,
    session_reset_if_needed,
    spread,
    total_depth,
    wall_mid,
)
from src.strategy.registry import describe, list_all, load, load_disk_strategy, load_sample

__all__ = [
    # Base class and helpers
    "BaseTrader",
    "best_bid_ask",
    "mid_price",
    "spread",
    "wall_mid",
    "total_depth",
    "order_imbalance",
    "guard_position_limit",
    "load_state",
    "save_state",
    "session_reset_if_needed",
    "clip",
    "ewma_update",
    # Registry
    "load",
    "load_sample",
    "load_disk_strategy",
    "list_all",
    "describe",
]
