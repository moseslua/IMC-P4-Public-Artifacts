"""ARCHIVED — LegacyFill model.

ARCHIVED 2026-04-21 as part of `backtester-refresh` change §A.

Why archived:
    `LegacyFill` wraps `src/backtester/matching.py::process_orders`, the
    pre-fill-model-refactor matching engine. It has no production callers;
    every active backtest path uses `InterceptFill` (authoritative, Tier-1
    100%) or `AcceleratedFill` (pessimistic floor). Preserved for reference
    in case a behavioral comparison against the pre-refactor engine is ever
    needed.

Note: `src/backtester/matching.py` itself is NOT archived. It still exports
`check_position_limits`, which is used by
`src/backtester/reconcile/replay_runner.py` for the `cancel_all` position-
limit rule toggle.
"""

from __future__ import annotations

from src.core.models import Order, OrderDepth, Trade
from src.backtester.event_log import Fill
from src.backtester.matching import process_orders


class LegacyFill:
    """Wraps the original matching.py behavior. ARCHIVED — see module docstring."""

    def __init__(self, match_trades: str = "all", fill_mode: str = "yours") -> None:
        self.match_trades = match_trades
        self.fill_mode = fill_mode

    def on_timestep(
        self,
        orders: dict[str, list[Order]],
        order_depths: dict[str, OrderDepth],
        market_trades: dict[str, list[Trade]],
        position: dict[str, int],
        limits: dict[str, int],
    ) -> tuple[list[Fill], dict[str, int]]:
        return process_orders(
            orders, order_depths, market_trades, position, limits,
            match_trades=self.match_trades,
            fill_mode=self.fill_mode,
        )
