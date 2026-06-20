"""Extended metadata types for internal use by the suite.

These wrap IMC's official types with additional computed fields
(fair values, true prices) that are NOT accessible from strategy code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from src.core.models import TradingState


class FVMethod(Enum):
    """Fair value estimation methods."""
    MAX_VOLUME_WALL = "max_volume_wall"
    ADVANCED_DEPTH = "advanced_depth"
    VOLUME_SPIKE = "volume_spike"
    SIMPLE_MID = "simple_mid"


@dataclass
class FairValue:
    """Unified return type for all fair value estimation methods.

    Attributes:
        bid: Fair bid valuation (or None if insufficient data).
        ask: Fair ask valuation (or None if insufficient data).
        mid: Midpoint of bid and ask (or None).
        confidence: 0.0 to 1.0, derived from depth sufficiency.
        method: Which estimation method produced this value.
    """
    bid: float | None
    ask: float | None
    mid: float | None
    confidence: float
    method: FVMethod


@dataclass
class TimestepData:
    """Wraps a TradingState with computed metadata.

    The `state` field is what gets passed to strategies.
    The other fields are only used internally by the analyzer/dashboard.
    """
    state: TradingState
    fair_values: dict[str, FairValue] = field(default_factory=dict)
    true_prices: dict[str, float | None] = field(default_factory=dict)
