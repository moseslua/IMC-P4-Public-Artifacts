"""Shared data schemas for the options analytics layer.

All modules in src/options/ use these dataclasses / type aliases for
inter-module communication. The parquet schemas defined in
options-todolist.md are the serialization layer; these are the
in-memory layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

Side = Literal["C", "P"]

SmileRegime = Literal["stable", "broken", "transitioning"]
UnderlyingRegime = Literal["trending", "mean_reverting", "choppy"]
MarketRegime = Literal["wide", "normal", "tight"]
StrategyGate = Literal["smile_scalp", "cross_strike_arb", "no_trade"]

AlertSeverity = Literal["info", "warning", "critical"]
AlertType = Literal[
    "volume_spike",
    "iv_jump",
    "flow_anomaly",
    "flash_event",
    "strike_concentration",
    "term_dislocation",
    "smile_anomaly",
    "arb_persistence",
    "depth_anomaly",
    "sweep",
]


@dataclass(frozen=True, slots=True)
class OptionChainRow:
    """One row of the normalized option chain."""

    timestamp: int
    underlying_mid: float
    strike: int
    side: Side
    tte: float                 # time to expiry in years
    bid: float
    ask: float
    mid: float
    spread: float
    iv: float | None
    moneyness: float
    smile_residual: float | None
    theo_residual: float | None
    depth_bid: int
    depth_ask: int
    last_trade_price: int | None
    last_trade_qty: int | None
    last_trade_side: str | None


@dataclass(frozen=True, slots=True)
class GreeksRow:
    """Portfolio-level greeks for one (timestamp, strike, side)."""

    timestamp: int
    strike: int
    side: Side
    position: int
    delta: float
    gamma: float
    theta: float
    vega: float
    vanna: float
    charm: float
    notional: float


@dataclass(frozen=True, slots=True)
class ArbViolation:
    """A single no-arbitrage or parity violation."""

    timestamp: int
    violation_type: str
    strikes: list[int]
    sides: list[Side]
    description: str
    metrics: dict[str, float]


@dataclass(frozen=True, slots=True)
class RegimeState:
    """Market regime classification at one timestamp."""

    timestamp: int
    smile_regime: SmileRegime
    underlying_regime: UnderlyingRegime
    market_regime: MarketRegime
    strategy_gate: StrategyGate


@dataclass(frozen=True, slots=True)
class Opportunity:
    """One ranked trading opportunity."""

    timestamp: int
    opp_id: str
    opp_type: str
    strikes: list[int]
    sides: list[Side]
    expected_edge: float
    residual_mag: float
    spread_cost: float
    depth_score: float
    headroom: int
    expected_halflife: float
    confidence: float


@dataclass(frozen=True, slots=True)
class UnusualActivity:
    """One unusual activity alert."""

    timestamp: int
    alert_type: AlertType
    severity: AlertSeverity
    strikes: list[int]
    sides: list[Side]
    description: str
    metrics: dict[str, float]
    related_opportunities: list[str]


# ---------------------------------------------------------------------------
# DataFrame schema helpers (for parquet I/O and validation)
# ---------------------------------------------------------------------------

OPTION_CHAIN_SCHEMA = {
    "timestamp": "int64",
    "underlying_mid": "float64",
    "strike": "int64",
    "side": "str",
    "tte": "float64",
    "bid": "float64",
    "ask": "float64",
    "mid": "float64",
    "spread": "float64",
    "iv": "float64",
    "moneyness": "float64",
    "smile_residual": "float64",
    "theo_residual": "float64",
    "depth_bid": "int64",
    "depth_ask": "int64",
    "last_trade_price": "Int64",   # nullable int
    "last_trade_qty": "Int64",
    "last_trade_side": "str",
}

GREEKS_SCHEMA = {
    "timestamp": "int64",
    "strike": "int64",
    "side": "str",
    "position": "int64",
    "delta": "float64",
    "gamma": "float64",
    "theta": "float64",
    "vega": "float64",
    "vanna": "float64",
    "charm": "float64",
    "notional": "float64",
}

REGIME_SCHEMA = {
    "timestamp": "int64",
    "smile_regime": "str",
    "underlying_regime": "str",
    "market_regime": "str",
    "strategy_gate": "str",
}


def validate_chain_df(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce a DataFrame to the option chain schema, dropping extra columns."""
    cols = {c: t for c, t in OPTION_CHAIN_SCHEMA.items() if c in df.columns}
    out = df[list(cols.keys())].copy()
    for col, dtype in cols.items():
        if dtype == "Int64":
            out[col] = out[col].astype("Int64")
        else:
            out[col] = out[col].astype(dtype)
    return out
