"""Typed data model for portal replay reconciliation."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.core.models import Order, OrderDepth, Trade


@dataclass
class PortalTick:
    """One exchange tick as observed by the portal.

    Fields come from three sources in the portal download:
        - lambdaLog: timestamp, book, market_trades, position_before,
                     submitted_orders, conversions
        - tradeHistory: gt_fills (SUBMISSION only at this timestamp)
        - activitiesLog: gt_mid, gt_pnl (per product at this timestamp)
    """
    timestamp: int
    book: dict[str, OrderDepth]
    market_trades: dict[str, list[Trade]]
    position_before: dict[str, int]
    submitted_orders: dict[str, list[Order]]
    conversions: int
    gt_fills: list[Trade] = field(default_factory=list)
    gt_mid: dict[str, float] = field(default_factory=dict)
    gt_pnl: dict[str, float] = field(default_factory=dict)


@dataclass
class PortalRun:
    submission_id: str
    day: int
    products: list[str]
    ticks: list[PortalTick]


@dataclass
class TickDiff:
    """Per-(timestamp, product) diff record across the 5-tier gate."""
    timestamp: int
    product: str
    replay_fills: list[dict]   # [{price, side, qty}, ...]
    gt_fills: list[dict]
    fill_symdiff: list[dict]   # (replay XOR gt) fills
    replay_position: int
    gt_position: int
    replay_cash: float
    gt_cash: float
    replay_mid: float | None
    gt_mid: float | None
    replay_pnl: float
    gt_pnl: float
    tier1: bool  # fill-set
    tier2: bool  # position
    tier3: bool  # cash
    tier4: bool  # mid
    tier5: bool  # pnl
    first_fail_tier: int | None  # 1..5 or None if all pass


@dataclass
class RunMetadata:
    submission_id: str
    fill_model: str
    position_limit_rule: str
    parsed_ticks: int
    wall_seconds: float
    state_mode: str = "oracle"


@dataclass
class ReplayResult:
    meta: RunMetadata
    diffs: list[TickDiff]
    final_position: dict[str, int]
    final_cash: dict[str, float]
    final_pnl: dict[str, float]
    final_gt_pnl: dict[str, float]
