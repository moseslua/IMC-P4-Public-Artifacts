"""Round 3 event normalization and lightweight detectors."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from src.analyzer.r3.schemas import (
    CREATED_BY_VERSION,
    R3_EVENT_COLUMNS,
    canonical_json,
    product_family,
    reorder_columns,
    stable_event_id,
    strike_bucket,
    strike_from_product,
)
from src.options.detectors import detect_all as detect_option_alerts
from src.options.r3 import R3_AUX_PRODUCT, R3_UNDERLYING_PRODUCT
from src.options.schema import UnusualActivity

_DIRECTION_METRICS = ("return", "edge", "parity_edge", "smile_residual", "iv_change", "iv_diff")
_STRENGTH_METRICS = (
    "z_score",
    "z",
    "abs_z",
    "max_z",
    "iv_diff",
    "pc_ratio",
    "n_strikes",
    "run_length",
    "drop",
    "ratio",
    "qty",
    "volume",
    "max_residual",
    "spread",
    "edge_ratio",
    "edge",
    "parity_edge",
    "smile_residual",
    "iv_change",
    "volume_ratio",
    "quantity",
    "spread_compression",
    "depth_ratio",
    "confidence",
    "severity_score",
)
_SEVERITY_SCORE = {"info": 1.0, "warning": 2.5, "critical": 4.0}
TAIL_ZERO_PRODUCTS: tuple[str, ...] = ("VEV_6000", "VEV_6500")
TAIL_ZERO_LINKED_PRODUCTS: tuple[str, ...] = ("VEV_5200", "VEV_5300", "VEV_5400", "VEV_5500")
TAIL_ZERO_TARGET_PRODUCTS: tuple[str, ...] = ("VEV_4000", "VEV_4500", "VEV_5000", "VEV_5100", "VEV_5200")


def _finite_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _sign(value: float | None) -> int:
    if value is None or value == 0:
        return 0
    return 1 if value > 0 else -1


def _truthy_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    return bool(value)


def _make_event(row: Mapping[str, Any]) -> dict[str, Any]:
    context = row.get("context_json") or {}
    direction = int(row.get("direction", 0) or 0)
    event = dict(row)
    event["context_json"] = context if isinstance(context, str) else canonical_json(context)
    event["created_by_version"] = row.get("created_by_version") or CREATED_BY_VERSION
    event["event_id"] = row.get("event_id") or stable_event_id(
        day=int(row["day"]),
        timestamp=int(row["timestamp"]),
        event_family=str(row["event_family"]),
        event_name=str(row["event_name"]),
        primary_product=row.get("primary_product"),
        secondary_product=row.get("secondary_product"),
        direction=direction,
        source_detector=str(row.get("source_detector") or ""),
        context=event["context_json"],
    )
    for col in R3_EVENT_COLUMNS:
        event.setdefault(col, None)
    return event


def _events_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=R3_EVENT_COLUMNS)
    df = pd.DataFrame(rows)
    df["abs_strength"] = pd.to_numeric(df["strength"], errors="coerce").abs().fillna(0)
    df = (
        df.sort_values(["event_id", "abs_strength"])
        .drop_duplicates("event_id", keep="last")
        .drop(columns=["abs_strength"])
    )
    return reorder_columns(df, R3_EVENT_COLUMNS).sort_values(["day", "timestamp", "event_id"]).reset_index(drop=True)


def adapt_analyzer_events(events_df: pd.DataFrame) -> pd.DataFrame:
    """Adapt legacy single-symbol analyzer events into canonical R3 events."""
    rows: list[dict[str, Any]] = []
    if events_df.empty:
        return _events_frame(rows)
    for i, row in events_df.reset_index(drop=True).iterrows():
        symbol = str(row.get("symbol", ""))
        family = "hydrogel_book" if symbol == R3_AUX_PRODUCT else "ve_book" if symbol == R3_UNDERLYING_PRODUCT else "cross_product"
        context = row.get("meta_json", "{}")
        rows.append(
            _make_event(
                {
                    "day": int(row.get("day", 0)),
                    "timestamp": int(row["timestamp"]),
                    "event_family": family,
                    "event_name": str(row.get("detector", "unknown")),
                    "source_detector": str(row.get("detector", "unknown")),
                    "source_schema": "analyzer.events.v1",
                    "primary_product": symbol,
                    "secondary_product": None,
                    "product_family": product_family(symbol),
                    "strike": strike_from_product(symbol),
                    "strike_bucket": strike_bucket(strike_from_product(symbol)) if strike_from_product(symbol) else None,
                    "side": None,
                    "direction": int(row.get("direction", 0) or 0),
                    "strength": abs(float(row.get("direction", 0) or 0)) or 1.0,
                    "trigger_price": row.get("price"),
                    "ref_price": row.get("mid"),
                    "is_executable": False,
                    "context_json": context,
                    "source_row_id": f"analyzer:{i}",
                }
            )
        )
    return _events_frame(rows)


def _alert_direction(alert: UnusualActivity) -> int:
    metrics = alert.metrics or {}
    for key in ("direction", "side_sign"):
        sign = _sign(_finite_float(metrics.get(key)))
        if sign:
            return sign
    for key in _DIRECTION_METRICS:
        sign = _sign(_finite_float(metrics.get(key)))
        if sign:
            return sign
    if len(alert.sides) == 1 and alert.sides[0] == "C" and alert.alert_type in {"iv_jump", "flow_anomaly", "sweep"}:
        return 1
    return 0


def _alert_strength(alert: UnusualActivity, direction: int) -> float:
    metrics = alert.metrics or {}
    for key in _STRENGTH_METRICS:
        value = _finite_float(metrics.get(key))
        if value is not None:
            magnitude = abs(value)
            return float(direction * magnitude if direction else magnitude)
    return float(_SEVERITY_SCORE.get(alert.severity, 1.0))


def adapt_options_alert(alert: UnusualActivity, *, day: int, source_row_id: str | None = None) -> dict[str, Any]:
    """Adapt one options `UnusualActivity` into canonical R3 event shape."""
    strikes = [int(s) for s in alert.strikes if s is not None]
    sides = [str(s) for s in alert.sides if s is not None]
    singular_strike = strikes[0] if len(strikes) == 1 else None
    is_multi = len(strikes) > 1
    primary = f"VEV_{singular_strike}" if singular_strike is not None else "VEV_CHAIN"
    metrics = alert.metrics or {}
    secondary = None
    if any(key in metrics for key in ("underlying_move", "parity_edge", "delta", "moneyness", "spot_move")):
        secondary = R3_UNDERLYING_PRODUCT
    elif alert.alert_type in {"iv_jump", "smile_anomaly", "arb_persistence", "term_dislocation"}:
        secondary = R3_UNDERLYING_PRODUCT
    direction = _alert_direction(alert)
    strength = _alert_strength(alert, direction)
    context = {
        "strikes": strikes,
        "sides": sides,
        "description": alert.description,
        "metrics": metrics,
        "related_opportunities": alert.related_opportunities,
        "adapter": {
            "primary_product": primary,
            "secondary_product": secondary,
            "singular_strike": singular_strike,
            "is_multi_strike": is_multi,
        },
    }
    return _make_event(
        {
            "day": int(day),
            "timestamp": int(alert.timestamp),
            "event_family": "vev_chain",
            "event_name": str(alert.alert_type),
            "source_detector": "src.options.detectors",
            "source_schema": "options.unusual_activity.v1",
            "primary_product": primary,
            "secondary_product": secondary,
            "product_family": "vev",
            "strike": singular_strike,
            "strike_bucket": strike_bucket(singular_strike, is_multi=is_multi),
            "side": sides[0] if len(sides) == 1 else None,
            "direction": direction,
            "strength": strength,
            "trigger_price": None,
            "ref_price": None,
            "is_executable": False,
            "context_json": context,
            "source_row_id": source_row_id,
        }
    )


def adapt_options_alerts(alerts: list[UnusualActivity], *, day: int) -> pd.DataFrame:
    rows = [adapt_options_alert(alert, day=day, source_row_id=f"options_alert:{day}:{i}") for i, alert in enumerate(alerts)]
    return _events_frame(rows)


def detect_market_structure_events(market_tape: pd.DataFrame, trades: pd.DataFrame | None = None) -> pd.DataFrame:
    """Emit conservative Hydrogel/VE book events from canonical market tape."""
    rows: list[dict[str, Any]] = []
    if market_tape.empty:
        return _events_frame(rows)
    work = market_tape.sort_values(["day", "product", "timestamp"]).reset_index(drop=True).copy()
    work["spread_roll_median"] = work.groupby(["day", "product"])["spread"].transform(
        lambda s: pd.to_numeric(s, errors="coerce").rolling(50, min_periods=10).median()
    )
    work["spread_roll_std"] = work.groupby(["day", "product"])["spread"].transform(
        lambda s: pd.to_numeric(s, errors="coerce").rolling(50, min_periods=10).std(ddof=0)
    )
    for i, row in work.reset_index(drop=True).iterrows():
        product = str(row["product"])
        family = product_family(product)
        if family not in {"hydrogel", "ve"}:
            continue
        day = int(row["day"])
        ts = int(row["timestamp"])
        wall_bid = _finite_float(row.get("wall_bid_raw"))
        wall_ask = _finite_float(row.get("wall_ask_raw"))
        best_bid = _finite_float(row.get("best_bid"))
        best_ask = _finite_float(row.get("best_ask"))
        wall_mid = _finite_float(row.get("wall_mid_raw"))
        spread = _finite_float(row.get("spread"))
        depth_bid = _finite_float(row.get("depth_bid_total_l3"))
        depth_ask = _finite_float(row.get("depth_ask_total_l3"))
        event_family = f"{family}_book"
        if wall_mid is not None:
            rows.append(
                _make_event(
                    {
                        "day": day,
                        "timestamp": ts,
                        "event_family": event_family,
                        "event_name": "wall_state",
                        "source_detector": "src.analyzer.r3.events.market_structure",
                        "source_schema": "r3.market_tape.v1",
                        "primary_product": product,
                        "product_family": family,
                        "direction": 0,
                        "strength": 1.0,
                        "trigger_price": wall_mid,
                        "ref_price": row.get("mid"),
                        "is_executable": False,
                        "spread": spread,
                        "depth_bid": depth_bid,
                        "depth_ask": depth_ask,
                        "wall_mid": wall_mid,
                        "wall_mid_is_carried": False,
                        "context_json": {"wall_bid": wall_bid, "wall_ask": wall_ask},
                        "source_row_id": f"market_tape:{i}:wall",
                    }
                )
            )
        if wall_bid is not None and best_bid is not None and best_bid > wall_bid:
            rows.append(
                _make_event(
                    {
                        "day": day,
                        "timestamp": ts,
                        "event_family": event_family,
                        "event_name": "inside_wall_bid_spike",
                        "source_detector": "src.analyzer.r3.events.market_structure",
                        "source_schema": "r3.market_tape.v1",
                        "primary_product": product,
                        "product_family": family,
                        "direction": 1,
                        "strength": best_bid - wall_bid,
                        "trigger_price": best_bid,
                        "ref_price": row.get("mid"),
                        "is_executable": True,
                        "executable_side": "sell",
                        "executable_price": best_bid,
                        "executable_qty": row.get("depth_bid_l1"),
                        "spread": spread,
                        "depth_bid": depth_bid,
                        "depth_ask": depth_ask,
                        "wall_mid": wall_mid,
                        "wall_mid_is_carried": False,
                        "context_json": {"wall_bid": wall_bid, "best_bid": best_bid},
                        "source_row_id": f"market_tape:{i}",
                    }
                )
            )
        if wall_ask is not None and best_ask is not None and best_ask < wall_ask:
            rows.append(
                _make_event(
                    {
                        "day": day,
                        "timestamp": ts,
                        "event_family": event_family,
                        "event_name": "inside_wall_ask_spike",
                        "source_detector": "src.analyzer.r3.events.market_structure",
                        "source_schema": "r3.market_tape.v1",
                        "primary_product": product,
                        "product_family": family,
                        "direction": -1,
                        "strength": wall_ask - best_ask,
                        "trigger_price": best_ask,
                        "ref_price": row.get("mid"),
                        "is_executable": True,
                        "executable_side": "buy",
                        "executable_price": best_ask,
                        "executable_qty": row.get("depth_ask_l1"),
                        "spread": spread,
                        "depth_bid": depth_bid,
                        "depth_ask": depth_ask,
                        "wall_mid": wall_mid,
                        "wall_mid_is_carried": False,
                        "context_json": {"wall_ask": wall_ask, "best_ask": best_ask},
                        "source_row_id": f"market_tape:{i}",
                    }
                )
            )
        if family == "hydrogel" and wall_mid is not None and best_bid is not None and best_ask is not None:
            bid_dist = wall_mid - best_bid
            ask_dist = best_ask - wall_mid
            tilt = ask_dist - bid_dist
            if abs(tilt) >= 1.0:
                direction = 1 if tilt > 0 else -1
                rows.append(
                    _make_event(
                        {
                            "day": day,
                            "timestamp": ts,
                            "event_family": event_family,
                            "event_name": "liquidity_pricing_tilt",
                            "source_detector": "src.analyzer.r3.events.market_structure",
                            "source_schema": "r3.market_tape.v1",
                            "primary_product": product,
                            "product_family": family,
                            "direction": direction,
                            "strength": abs(tilt),
                            "trigger_price": best_bid if direction > 0 else best_ask,
                            "ref_price": wall_mid,
                            "is_executable": False,
                            "spread": spread,
                            "depth_bid": depth_bid,
                            "depth_ask": depth_ask,
                            "wall_mid": wall_mid,
                            "wall_mid_is_carried": False,
                            "context_json": {
                                "bid_distance_to_wall_mid": bid_dist,
                                "ask_distance_to_wall_mid": ask_dist,
                                "tilt": tilt,
                            },
                            "source_row_id": f"market_tape:{i}:tilt",
                        }
                    )
                )
        bid_levels = [row.get(f"bid_price_{level}") for level in (1, 2, 3)]
        ask_levels = [row.get(f"ask_price_{level}") for level in (1, 2, 3)]
        if family == "ve" and sum(pd.notna(v) for v in bid_levels) >= 2:
            rows.append(
                _make_event(
                    {
                        "day": day,
                        "timestamp": ts,
                        "event_family": event_family,
                        "event_name": "bid_level_split",
                        "source_detector": "src.analyzer.r3.events.market_structure",
                        "source_schema": "r3.market_tape.v1",
                        "primary_product": product,
                        "product_family": family,
                        "direction": 1,
                        "strength": sum(pd.notna(v) for v in bid_levels),
                        "trigger_price": best_bid,
                        "ref_price": row.get("mid"),
                        "is_executable": False,
                        "spread": spread,
                        "depth_bid": depth_bid,
                        "depth_ask": depth_ask,
                        "wall_mid": wall_mid,
                        "wall_mid_is_carried": False,
                        "context_json": {"bid_levels": bid_levels},
                        "source_row_id": f"market_tape:{i}",
                    }
                )
            )
        if family == "ve":
            spread_median = _finite_float(row.get("spread_roll_median"))
            spread_std = _finite_float(row.get("spread_roll_std"))
            if (
                spread is not None
                and spread_median is not None
                and spread_std is not None
                and spread <= spread_median - max(1.0, spread_std)
            ):
                rows.append(
                    _make_event(
                        {
                            "day": day,
                            "timestamp": ts,
                            "event_family": event_family,
                            "event_name": "spread_compression",
                            "source_detector": "src.analyzer.r3.events.market_structure",
                            "source_schema": "r3.market_tape.v1",
                            "primary_product": product,
                            "product_family": family,
                            "direction": 0,
                            "strength": spread_median - spread,
                            "trigger_price": row.get("mid"),
                            "ref_price": row.get("mid"),
                            "is_executable": False,
                            "spread": spread,
                            "depth_bid": depth_bid,
                            "depth_ask": depth_ask,
                            "wall_mid": wall_mid,
                            "wall_mid_is_carried": False,
                            "context_json": {"rolling_median": spread_median, "rolling_std": spread_std},
                            "source_row_id": f"market_tape:{i}:spread_compression",
                        }
                    )
                )
        if family == "ve" and sum(pd.notna(v) for v in ask_levels) >= 2:
            rows.append(
                _make_event(
                    {
                        "day": day,
                        "timestamp": ts,
                        "event_family": event_family,
                        "event_name": "ask_level_split",
                        "source_detector": "src.analyzer.r3.events.market_structure",
                        "source_schema": "r3.market_tape.v1",
                        "primary_product": product,
                        "product_family": family,
                        "direction": -1,
                        "strength": sum(pd.notna(v) for v in ask_levels),
                        "trigger_price": best_ask,
                        "ref_price": row.get("mid"),
                        "is_executable": False,
                        "spread": spread,
                        "depth_bid": depth_bid,
                        "depth_ask": depth_ask,
                        "wall_mid": wall_mid,
                        "wall_mid_is_carried": False,
                        "context_json": {"ask_levels": ask_levels},
                        "source_row_id": f"market_tape:{i}",
                    }
                )
            )
    trade_events = detect_taker_events(trades) if trades is not None else pd.DataFrame(columns=R3_EVENT_COLUMNS)
    tail_zero_events = detect_tail_zero_flow_events(trades) if trades is not None else pd.DataFrame(columns=R3_EVENT_COLUMNS)
    return _events_frame(rows + trade_events.to_dict("records") + tail_zero_events.to_dict("records"))


def detect_taker_events(trades: pd.DataFrame | None) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if trades is None or trades.empty:
        return _events_frame(rows)
    df = trades.copy()
    df["qty_z"] = df.groupby(["day", "symbol"])["quantity"].transform(
        lambda s: (s - s.rolling(50, min_periods=3).mean()) / s.rolling(50, min_periods=3).std(ddof=0).replace(0, np.nan)
    )
    for i, row in df.reset_index(drop=True).iterrows():
        qty = _finite_float(row.get("quantity")) or 0.0
        z = _finite_float(row.get("qty_z"))
        if qty < 1:
            continue
        product = str(row["symbol"])
        family = product_family(product)
        if family == "unknown":
            continue
        direction = 1 if row.get("aggressor_side") == "buy" else -1 if row.get("aggressor_side") == "sell" else 0
        strength = abs(z) if z is not None and abs(z) >= 2.0 else qty
        if strength < 2:
            continue
        if family == "hydrogel":
            event_name = "taker_box_normal" if 2 <= qty <= 7 else "taker_box_abnormal"
        elif family == "ve":
            event_name = "taker_bot_trade"
        else:
            event_name = "taker_trade"
        rows.append(
            _make_event(
                {
                    "day": int(row["day"]),
                    "timestamp": int(row["timestamp"]),
                    "event_family": f"{family}_flow",
                    "event_name": event_name,
                    "source_detector": "src.analyzer.r3.events.taker",
                    "source_schema": "r3.trades.v1",
                    "primary_product": product,
                    "product_family": family,
                    "strike": strike_from_product(product),
                    "strike_bucket": strike_bucket(strike_from_product(product)) if strike_from_product(product) else None,
                    "side": "C" if strike_from_product(product) else None,
                    "direction": direction,
                    "strength": strength if direction >= 0 else -strength,
                    "trigger_price": row.get("price"),
                    "ref_price": row.get("price"),
                    "is_executable": False,
                    "context_json": {
                        "quantity": qty,
                        "aggressor_side": row.get("aggressor_side"),
                        "qty_z": z,
                    },
                    "source_row_id": f"trade:{i}",
                }
            )
        )
    return _events_frame(rows)


def detect_tail_zero_flow_events(trades: pd.DataFrame | None) -> pd.DataFrame:
    """Detect synchronized zero-price prints in the far VEV tail.

    The static `0 x 1` tail quote is deliberately ignored here.  This detector
    only fires on fresh trade rows where both tail contracts print at zero on
    the same day/timestamp, then records same-timestamp linked voucher flow for
    research and event-study filtering.
    """
    rows: list[dict[str, Any]] = []
    if trades is None or trades.empty:
        return _events_frame(rows)
    required = {"day", "timestamp", "symbol", "price", "quantity"}
    if not required <= set(trades.columns):
        return _events_frame(rows)

    df = trades.copy()
    df["symbol"] = df["symbol"].astype(str)
    df["_price"] = pd.to_numeric(df["price"], errors="coerce")
    df["_quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0.0)
    zero_tail = df[df["symbol"].isin(TAIL_ZERO_PRODUCTS) & df["_price"].eq(0)]
    if zero_tail.empty:
        return _events_frame(rows)

    for (day_value, ts_value), tail_grp in zero_tail.groupby(["day", "timestamp"], sort=True):
        day = int(day_value)
        ts = int(ts_value)
        tail_products = sorted(set(tail_grp["symbol"]))
        if not set(TAIL_ZERO_PRODUCTS) <= set(tail_products):
            continue
        same_ts = df[(df["day"].astype(int) == day) & (df["timestamp"].astype(int) == ts)].copy()
        traded_products = sorted(set(same_ts["symbol"]))
        linked_products = [product for product in TAIL_ZERO_LINKED_PRODUCTS if product in set(traded_products)]
        qty_by_product = (
            same_ts.groupby("symbol")["_quantity"].sum().sort_index().to_dict()
        )
        zero_tail_qty_by_product = (
            tail_grp.groupby("symbol")["_quantity"].sum().sort_index().to_dict()
        )
        tail_qty = float(sum(zero_tail_qty_by_product.get(product, 0.0) for product in TAIL_ZERO_PRODUCTS))
        linked_qty = float(sum(qty_by_product.get(product, 0.0) for product in linked_products))
        strength = tail_qty
        context = {
            "tail_zero_products": list(TAIL_ZERO_PRODUCTS),
            "qty_6000": float(zero_tail_qty_by_product.get("VEV_6000", 0.0)),
            "qty_6500": float(zero_tail_qty_by_product.get("VEV_6500", 0.0)),
            "linked_products": linked_products,
            "linked_symbols_present": linked_products,
            "traded_products": traded_products,
            "target_products": list(TAIL_ZERO_TARGET_PRODUCTS),
            "quantity_by_product": qty_by_product,
            "zero_tail_quantity_by_product": zero_tail_qty_by_product,
            "linked_qty_by_symbol": {product: float(qty_by_product.get(product, 0.0)) for product in linked_products},
            "tail_zero_total_qty": tail_qty,
            "linked_total_qty": linked_qty,
            "usage": "regime_filter_only",
            "rejected_direct_trades": ["buy_tail_ask_1", "bid_tail_0_collector", "aggressive_linked_chase"],
        }
        rows.append(
            _make_event(
                {
                    "day": day,
                    "timestamp": ts,
                    "event_family": "vev_chain",
                    "event_name": "tail_zero_linked_flow",
                    "source_detector": "src.analyzer.r3.events.tail_zero_flow",
                    "source_schema": "r3.trades.v1",
                    "primary_product": "VEV_6000",
                    "secondary_product": "VEV_6500",
                    "product_family": "vev",
                    "strike": None,
                    "strike_bucket": "multi",
                    "side": "C",
                    "direction": 0,
                    "strength": strength,
                    "trigger_price": 0.0,
                    "ref_price": None,
                    "is_executable": False,
                    "context_json": context,
                    "source_row_id": f"tail_zero:{day}:{ts}",
                    "tail_zero_linked_count": len(linked_products),
                    "tail_zero_tail_qty": tail_qty,
                    "tail_zero_linked_qty": linked_qty,
                }
            )
        )
    return _events_frame(rows)


def detect_option_chain_structural_events(option_chain: pd.DataFrame) -> pd.DataFrame:
    """Emit VEV parity, regime, boundary, and linkage events from option rows."""
    rows: list[dict[str, Any]] = []
    if option_chain.empty:
        return _events_frame(rows)
    chain = option_chain.sort_values(["day", "timestamp", "strike"]).reset_index(drop=True)
    for i, row in chain.iterrows():
        day = int(row["day"])
        ts = int(row["timestamp"])
        product = str(row["product"])
        strike = int(row["strike"])
        bucket = str(row.get("strike_bucket") or strike_bucket(strike))
        spread = _finite_float(row.get("spread"))
        depth_bid = _finite_float(row.get("depth_bid"))
        depth_ask = _finite_float(row.get("depth_ask"))
        bid = _finite_float(row.get("bid"))
        ask = _finite_float(row.get("ask"))
        parity = _finite_float(row.get("parity_edge"))
        if parity is not None and abs(parity) >= 10.0:
            direction = 1 if parity < 0 else -1
            executable_side = "buy" if direction > 0 else "sell"
            executable_price = ask if direction > 0 else bid
            rows.append(
                _make_event(
                    {
                        "day": day,
                        "timestamp": ts,
                        "event_family": "vev_chain",
                        "event_name": "parity_dislocation",
                        "source_detector": "src.analyzer.r3.events.option_chain",
                        "source_schema": "r3.option_chain.v1",
                        "primary_product": product,
                        "secondary_product": R3_UNDERLYING_PRODUCT,
                        "product_family": "vev",
                        "strike": strike,
                        "strike_bucket": bucket,
                        "side": "C",
                        "direction": direction,
                        "strength": abs(parity),
                        "trigger_price": row.get("mid"),
                        "ref_price": row.get("intrinsic"),
                        "is_executable": executable_price is not None,
                        "executable_side": executable_side,
                        "executable_price": executable_price,
                        "executable_qty": depth_ask if direction > 0 else depth_bid,
                        "spread": spread,
                        "depth_bid": depth_bid,
                        "depth_ask": depth_ask,
                        "context_json": {"parity_edge": parity, "intrinsic": row.get("intrinsic")},
                        "source_row_id": f"option_chain:{i}:parity",
                    }
                )
            )
        if _truthy_bool(row.get("iv_low_vega", False)) or _truthy_bool(row.get("iv_boundary", False)):
            rows.append(
                _make_event(
                    {
                        "day": day,
                        "timestamp": ts,
                        "event_family": "vev_chain",
                        "event_name": "low_vega_boundary",
                        "source_detector": "src.analyzer.r3.events.option_chain",
                        "source_schema": "r3.option_chain.v1",
                        "primary_product": product,
                        "secondary_product": R3_UNDERLYING_PRODUCT,
                        "product_family": "vev",
                        "strike": strike,
                        "strike_bucket": bucket,
                        "side": "C",
                        "direction": 0,
                        "strength": 1.0,
                        "trigger_price": row.get("mid"),
                        "ref_price": row.get("intrinsic"),
                        "is_executable": False,
                        "spread": spread,
                        "depth_bid": depth_bid,
                        "depth_ask": depth_ask,
                        "context_json": {
                            "iv_solver_status": row.get("iv_solver_status"),
                            "iv_low_vega": row.get("iv_low_vega"),
                            "iv_boundary": row.get("iv_boundary"),
                        },
                        "source_row_id": f"option_chain:{i}:boundary",
                    }
                )
            )
        if bucket == "zero_quote_far_otm" and bid is not None and ask is not None and bid <= 0 and ask <= 1:
            rows.append(
                _make_event(
                    {
                        "day": day,
                        "timestamp": ts,
                        "event_family": "vev_chain",
                        "event_name": "zero_quote_far_otm",
                        "source_detector": "src.analyzer.r3.events.option_chain",
                        "source_schema": "r3.option_chain.v1",
                        "primary_product": product,
                        "product_family": "vev",
                        "strike": strike,
                        "strike_bucket": bucket,
                        "side": "C",
                        "direction": 0,
                        "strength": 1.0,
                        "trigger_price": row.get("mid"),
                        "ref_price": 0.0,
                        "is_executable": ask is not None,
                        "executable_side": "buy",
                        "executable_price": ask,
                        "executable_qty": depth_ask,
                        "spread": spread,
                        "depth_bid": depth_bid,
                        "depth_ask": depth_ask,
                        "context_json": {"bid": bid, "ask": ask},
                        "source_row_id": f"option_chain:{i}:zero_quote",
                    }
                )
            )

    traded = chain[pd.to_numeric(chain.get("last_trade_qty"), errors="coerce").fillna(0).gt(0)]
    for (day, ts), grp in traded.groupby(["day", "timestamp"]):
        products = set(grp["product"].astype(str))
        if {"VEV_4000", "VEV_4500"} <= products:
            rows.append(
                _make_event(
                    {
                        "day": int(day),
                        "timestamp": int(ts),
                        "event_family": "ve_vev_link",
                        "event_name": "linked_voucher_mirror_flow",
                        "source_detector": "src.analyzer.r3.events.option_chain",
                        "source_schema": "r3.option_chain.v1",
                        "primary_product": "VEV_4000",
                        "secondary_product": "VEV_4500",
                        "product_family": "vev",
                        "strike": None,
                        "strike_bucket": "multi",
                        "side": "C",
                        "direction": 0,
                        "strength": float(pd.to_numeric(grp["last_trade_qty"], errors="coerce").fillna(0).sum()),
                        "trigger_price": None,
                        "ref_price": None,
                        "is_executable": False,
                        "context_json": {
                            "products": sorted(products),
                            "trade_qty": pd.to_numeric(grp["last_trade_qty"], errors="coerce").fillna(0).tolist(),
                        },
                        "source_row_id": f"option_chain:{int(day)}:{int(ts)}:linked",
                    }
                )
            )
    return _events_frame(rows)


def detect_option_events(option_chain: pd.DataFrame) -> pd.DataFrame:
    """Run existing options-alert detectors per day and adapt them."""
    if option_chain.empty:
        return pd.DataFrame(columns=R3_EVENT_COLUMNS)
    frames: list[pd.DataFrame] = []
    for day, grp in option_chain.groupby("day"):
        alerts = detect_option_alerts(grp)
        frames.append(adapt_options_alerts(alerts, day=int(day)))
    frames.append(detect_option_chain_structural_events(option_chain))
    return _events_frame([row for frame in frames for row in frame.to_dict("records")])


def detect_legacy_analyzer_events(
    market_tape: pd.DataFrame,
    trades: pd.DataFrame | None = None,
    *,
    products: tuple[str, ...] = (R3_AUX_PRODUCT, R3_UNDERLYING_PRODUCT),
) -> pd.DataFrame:
    """Run the existing analyzer-event registry and adapt outputs to R3 events."""
    if market_tape.empty:
        return pd.DataFrame(columns=R3_EVENT_COLUMNS)
    from src.analyzer.events import DayFrame, all_detectors, build_book_df

    frames: list[pd.DataFrame] = []
    trade_df = trades if trades is not None else pd.DataFrame()
    for (day, product), grp in market_tape[market_tape["product"].isin(products)].groupby(
        ["day", "product"],
        sort=False,
    ):
        prices = grp.sort_values("timestamp").copy()
        if "mid_price" not in prices.columns:
            prices["mid_price"] = prices["mid"]
        product_trades = pd.DataFrame()
        if not trade_df.empty and {"day", "symbol"} <= set(trade_df.columns):
            product_trades = trade_df[
                (trade_df["day"].astype(int) == int(day))
                & (trade_df["symbol"].astype(str) == str(product))
            ].copy()
            if "currency" not in product_trades.columns:
                product_trades["currency"] = "XIRECS"
        book = build_book_df(prices)
        day_frame = DayFrame(
            round=3,
            day=int(day),
            symbol=str(product),
            prices_df=prices,
            trades_df=product_trades,
            book_df=book,
        )
        for detector_name, detector in all_detectors().items():
            try:
                detected = detector(day_frame)
            except Exception as exc:  # noqa: BLE001 - adapter lane must not block canonical events.
                detected = pd.DataFrame(
                    [
                        {
                            "timestamp": int(prices["timestamp"].iloc[0]),
                            "round": 3,
                            "day": int(day),
                            "symbol": str(product),
                            "detector": f"{detector_name}_adapter_error",
                            "direction": 0,
                            "price": math.nan,
                            "mid": math.nan,
                            "meta_json": canonical_json({"error": repr(exc)}),
                        }
                    ]
                )
            if not detected.empty:
                frames.append(detected)
    if not frames:
        return pd.DataFrame(columns=R3_EVENT_COLUMNS)
    return adapt_analyzer_events(pd.concat(frames, ignore_index=True))


def build_r3_events(
    market_tape: pd.DataFrame,
    *,
    trades: pd.DataFrame | None = None,
    option_chain: pd.DataFrame | None = None,
    legacy_analyzer_events: pd.DataFrame | None = None,
    include_legacy_analyzer: bool = True,
) -> pd.DataFrame:
    """Build canonical R3 events from market, trade, and option-chain inputs."""
    frames = [detect_market_structure_events(market_tape, trades)]
    if legacy_analyzer_events is not None:
        frames.append(adapt_analyzer_events(legacy_analyzer_events))
    elif include_legacy_analyzer:
        frames.append(detect_legacy_analyzer_events(market_tape, trades))
    if option_chain is not None and not option_chain.empty:
        frames.append(detect_option_events(option_chain))
    rows = [row for frame in frames for row in frame.to_dict("records")]
    return _events_frame(rows)
