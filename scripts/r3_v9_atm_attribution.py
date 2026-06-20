"""Offline attribution for the R3 V9 distilled ATM voucher sleeve.

The analyzer runs the existing uploadable-style V9 maker through the Python
BacktestEngine, then replays the strategy's smile-fit and ATM quote-decision
logic offline. That lets us classify ticks where no order was emitted without
adding logging noise to the strategy itself.
"""

from __future__ import annotations

import argparse
import csv
import html as html_lib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.backtester.engine import BacktestEngine  # noqa: E402
from src.backtester.event_log import BacktestConfig, EventLog, Fill, TimestepEvent  # noqa: E402
from src.core.models import OrderDepth  # noqa: E402
from strategies import r3_v9_distilled_iv_maker as v9  # noqa: E402

TARGET_SYMBOLS: tuple[str, ...] = tuple(v9.SMILE_TRADE_VOUCHERS)
DEFAULT_HORIZONS: tuple[int, ...] = (10, 50, 100)
DEFAULT_REPORT_STEM = "r3_v9_atm_attribution"
_SAFE_STEM_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


@dataclass(frozen=True)
class FitDiagnostics:
    status: str
    point_count: int
    r2: float | None
    coeffs: tuple[float, float, float] | None


@dataclass(frozen=True)
class EventCoefficients:
    underlying_mid: float | None
    old_coeffs: tuple[float, float, float] | None
    usable_coeffs: tuple[float, float, float] | None
    coeff_source: str
    fresh_fit: FitDiagnostics


def _round_or_none(value: float | None, digits: int = 6) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, Counter):
        return dict(value)
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return None
    return value


def _fit_live_smile_diag(
    order_depths: dict[str, OrderDepth],
    underlying_mid: float | None,
) -> FitDiagnostics:
    if underlying_mid is None:
        return FitDiagnostics("no_underlying_mid", 0, None, None)

    points: list[tuple[float, float, float]] = []
    for symbol in v9.SMILE_FIT_VOUCHERS:
        depth = order_depths.get(symbol)
        if depth is None:
            continue
        best_bid, best_ask = v9._best_bid_ask(depth)
        option_mid = v9._mid(depth)
        if best_bid is None or best_ask is None or option_mid is None:
            continue
        strike = v9.STRIKES[symbol]
        iv = v9._implied_vol_call(option_mid, underlying_mid, strike, v9.LIVE_TTE_YEARS)
        if iv is None:
            continue
        spread = max(1, best_ask - best_bid)
        liquidity = sum(max(0, qty) for qty in depth.buy_orders.values())
        liquidity += sum(abs(min(0, qty)) for qty in depth.sell_orders.values())
        weight = min(4.0, max(0.25, liquidity / (20.0 * spread)))
        if symbol in v9.SMILE_TRADE_VOUCHERS:
            weight *= 1.35
        points.append((math.log(strike / underlying_mid), iv, weight))

    if len(points) < v9.FIT_MIN_POINTS:
        return FitDiagnostics("FIT_MIN_POINTS", len(points), None, None)

    fitted = v9._fit_quadratic(points)
    if fitted is None:
        return FitDiagnostics("FIT_SOLVE_FAILED", len(points), None, None)

    coeffs, r2 = fitted
    if r2 < v9.FIT_MIN_R2:
        return FitDiagnostics("FIT_MIN_R2", len(points), r2, None)

    return FitDiagnostics("ok", len(points), r2, coeffs)


def _coefficients_for_event(event: TimestepEvent, prior_trader_data: str) -> EventCoefficients:
    model = v9._load_state(prior_trader_data)
    old_coeffs = v9._as_coeffs(model.get("smile"))
    underlying_mid = v9._mid(event.order_depths.get(v9.UNDERLYING))
    fresh_fit = _fit_live_smile_diag(event.order_depths, underlying_mid)

    coeffs = old_coeffs
    coeff_source = "old" if old_coeffs is not None else "none"
    if fresh_fit.coeffs is not None:
        coeffs = v9._blend_coeffs(old_coeffs, fresh_fit.coeffs)
        coeff_source = "fresh" if old_coeffs is None else "blended"

    return EventCoefficients(
        underlying_mid=underlying_mid,
        old_coeffs=old_coeffs,
        usable_coeffs=coeffs,
        coeff_source=coeff_source,
        fresh_fit=fresh_fit,
    )


def _clamped_qty(
    *,
    symbol: str,
    desired_qty: int,
    position: int,
    pending: dict[str, int],
) -> int:
    return v9._clamp_order_qty(
        symbol=symbol,
        desired_qty=desired_qty,
        position=position,
        pending=pending,
        limit=v9.SMILE_SOFT_LIMIT[symbol],
    )


def _try_candidate_order(
    *,
    symbol: str,
    side: str,
    price: int,
    desired_qty: int,
    best_bid: int,
    best_ask: int,
    position: int,
    pending: dict[str, int],
) -> tuple[tuple[int, int] | None, str | None]:
    if not (best_bid < price < best_ask):
        return None, "price_not_inside"
    qty = _clamped_qty(
        symbol=symbol,
        desired_qty=desired_qty,
        position=position,
        pending=pending,
    )
    if qty == 0:
        return None, "inventory_limit"
    pending[symbol] = pending.get(symbol, 0) + qty
    return (int(price), int(qty)), None


def _diagnose_smile_quote(
    *,
    event: TimestepEvent,
    symbol: str,
    pre_position: int,
    coeffs: EventCoefficients,
) -> dict[str, Any]:
    depth = event.order_depths.get(symbol)
    row: dict[str, Any] = {
        "symbol": symbol,
        "underlying_mid": _round_or_none(coeffs.underlying_mid),
        "coeff_source": coeffs.coeff_source,
        "fresh_fit_status": coeffs.fresh_fit.status,
        "fresh_fit_points": coeffs.fresh_fit.point_count,
        "fresh_fit_r2": _round_or_none(coeffs.fresh_fit.r2),
        "usable_coeffs": coeffs.usable_coeffs is not None,
        "best_bid": None,
        "best_ask": None,
        "spread": None,
        "option_mid": None,
        "market_iv": None,
        "model_iv": None,
        "fair_raw": None,
        "fair_inventory_adjusted": None,
        "residual": None,
        "z_score": None,
        "candidate_buy_price": None,
        "candidate_buy_qty": 0,
        "candidate_sell_price": None,
        "candidate_sell_qty": 0,
        "decision_bucket": "unknown",
        "candidate_orders": [],
    }

    if event.timestamp >= v9.FORCE_FLATTEN_START:
        row["decision_bucket"] = "force_flatten_window"
        return row

    if coeffs.underlying_mid is None:
        row["decision_bucket"] = "missing_underlying_mid"
        return row

    if coeffs.usable_coeffs is None:
        row["decision_bucket"] = coeffs.fresh_fit.status
        return row

    if depth is None:
        row["decision_bucket"] = "missing_book"
        return row

    best_bid, best_ask = v9._best_bid_ask(depth)
    option_mid = v9._mid(depth)
    if best_bid is None or best_ask is None or option_mid is None:
        row["decision_bucket"] = "missing_book"
        return row

    spread = best_ask - best_bid
    row.update({
        "best_bid": int(best_bid),
        "best_ask": int(best_ask),
        "spread": int(spread),
        "option_mid": _round_or_none(option_mid),
    })

    if spread < 2:
        row["decision_bucket"] = "spread_too_narrow"
        return row

    strike = v9.STRIKES[symbol]
    model_iv = v9._smile_iv(math.log(strike / coeffs.underlying_mid), coeffs.usable_coeffs)
    fair_raw = v9._bs_call(coeffs.underlying_mid, strike, v9.LIVE_TTE_YEARS, model_iv)
    fair = fair_raw - pre_position * v9.SMILE_INVENTORY_SKEW[symbol]
    market_iv = v9._implied_vol_call(
        option_mid,
        coeffs.underlying_mid,
        strike,
        v9.LIVE_TTE_YEARS,
    )
    row.update({
        "market_iv": _round_or_none(market_iv),
        "model_iv": _round_or_none(model_iv),
        "fair_raw": _round_or_none(fair_raw),
        "fair_inventory_adjusted": _round_or_none(fair),
        "residual": _round_or_none(option_mid - fair),
    })

    if market_iv is None:
        row["decision_bucket"] = "market_iv_unavailable"
        return row

    z_score = (market_iv - model_iv) / v9.SMILE_IV_SIGMA
    residual = option_mid - fair
    row["z_score"] = _round_or_none(z_score)

    max_size = v9.SMILE_MAX_PASSIVE_SIZE[symbol]
    pending: dict[str, int] = {}
    candidate_orders: list[tuple[int, int]] = []

    def add_buy(price: int, qty: int) -> str | None:
        row["candidate_buy_price"] = int(price)
        order, reason = _try_candidate_order(
            symbol=symbol,
            side="BUY",
            price=price,
            desired_qty=qty,
            best_bid=best_bid,
            best_ask=best_ask,
            position=pre_position,
            pending=pending,
        )
        if order is not None:
            candidate_orders.append(order)
            row["candidate_buy_qty"] += order[1]
        return reason

    def add_sell(price: int, qty: int) -> str | None:
        row["candidate_sell_price"] = int(price)
        order, reason = _try_candidate_order(
            symbol=symbol,
            side="SELL",
            price=price,
            desired_qty=-qty,
            best_bid=best_bid,
            best_ask=best_ask,
            position=pre_position,
            pending=pending,
        )
        if order is not None:
            candidate_orders.append(order)
            row["candidate_sell_qty"] += abs(order[1])
        return reason

    if -v9.SMILE_Z_STOP <= z_score <= -v9.SMILE_Z_ONE_SIDED:
        buy_px = min(best_bid + 1, math.floor(fair - v9.SMILE_ONE_SIDED_EDGE))
        reason = add_buy(int(buy_px), max_size)
        row["decision_bucket"] = (
            "one_sided_buy_quote" if reason is None else f"one_sided_buy_{reason}"
        )
    elif v9.SMILE_Z_ONE_SIDED <= z_score <= v9.SMILE_Z_STOP:
        sell_px = max(best_ask - 1, math.ceil(fair + v9.SMILE_ONE_SIDED_EDGE))
        reason = add_sell(int(sell_px), max_size)
        row["decision_bucket"] = (
            "one_sided_sell_quote" if reason is None else f"one_sided_sell_{reason}"
        )
    elif abs(z_score) > v9.SMILE_Z_TWO_SIDED or abs(residual) > v9.SMILE_STABLE_PRICE:
        z_block = abs(z_score) > v9.SMILE_Z_TWO_SIDED
        residual_block = abs(residual) > v9.SMILE_STABLE_PRICE
        if z_block and residual_block:
            row["decision_bucket"] = "z_and_residual_gate"
        elif z_block:
            row["decision_bucket"] = "z_gate"
        else:
            row["decision_bucket"] = "residual_gate"
    else:
        buy_px = min(best_bid + 1, math.floor(fair - v9.SMILE_PASSIVE_EDGE))
        sell_px = max(best_ask - 1, math.ceil(fair + v9.SMILE_PASSIVE_EDGE))
        buy_reason = add_buy(int(buy_px), max_size)
        sell_reason = add_sell(int(sell_px), max_size)
        if row["candidate_buy_qty"] and row["candidate_sell_qty"]:
            row["decision_bucket"] = "two_sided_quote"
        elif row["candidate_buy_qty"]:
            row["decision_bucket"] = "two_sided_buy_only"
        elif row["candidate_sell_qty"]:
            row["decision_bucket"] = "two_sided_sell_only"
        elif buy_reason == "inventory_limit" or sell_reason == "inventory_limit":
            row["decision_bucket"] = "two_sided_inventory_limit"
        else:
            row["decision_bucket"] = "two_sided_price_not_inside"

    row["candidate_orders"] = candidate_orders
    return row


def _actual_order_stats(event: TimestepEvent, symbol: str) -> dict[str, Any]:
    orders = event.submitted_orders.get(symbol, [])
    buy_qty = sum(max(0, order.quantity) for order in orders)
    sell_qty = sum(abs(min(0, order.quantity)) for order in orders)
    order_pairs = [(int(order.price), int(order.quantity)) for order in orders]
    return {
        "actual_order_count": len(orders),
        "actual_buy_qty": int(buy_qty),
        "actual_sell_qty": int(sell_qty),
        "actual_orders": order_pairs,
    }


def _source_counts(fills: list[Fill]) -> dict[str, int]:
    counts = Counter(fill.fill_source for fill in fills)
    return {
        "fill_source_depth": int(counts.get("depth", 0)),
        "fill_source_market_trade": int(counts.get("market_trade", 0)),
    }


def _fill_stats(
    *,
    events: list[TimestepEvent],
    index: int,
    symbol: str,
    horizons: tuple[int, ...],
) -> dict[str, Any]:
    fills = [fill for fill in events[index].fills if fill.symbol == symbol]
    buy_qty = sum(fill.quantity for fill in fills if fill.side == "BUY")
    sell_qty = sum(fill.quantity for fill in fills if fill.side == "SELL")
    stats: dict[str, Any] = {
        "fill_count": len(fills),
        "fill_qty": int(sum(fill.quantity for fill in fills)),
        "fill_buy_qty": int(buy_qty),
        "fill_sell_qty": int(sell_qty),
    }
    stats.update(_source_counts(fills))
    for horizon in horizons:
        future_index = index + horizon
        value: float | None = None
        buy_value: float | None = None
        sell_value: float | None = None
        if future_index < len(events):
            future_mid = events[future_index].mid_prices.get(symbol)
            if future_mid is not None:
                value = 0.0
                buy_value = 0.0
                sell_value = 0.0
                for fill in fills:
                    if fill.side == "BUY":
                        fill_markout = (future_mid - fill.price) * fill.quantity
                        value += fill_markout
                        buy_value += fill_markout
                    else:
                        fill_markout = (fill.price - future_mid) * fill.quantity
                        value += fill_markout
                        sell_value += fill_markout
        stats[f"markout_{horizon}"] = _round_or_none(value)
        stats[f"markout_buy_{horizon}"] = _round_or_none(buy_value)
        stats[f"markout_sell_{horizon}"] = _round_or_none(sell_value)

    final_mid = events[-1].mid_prices.get(symbol)
    eod_buy: float | None = None
    eod_sell: float | None = None
    if final_mid is not None:
        eod_buy = 0.0
        eod_sell = 0.0
        for fill in fills:
            if fill.side == "BUY":
                eod_buy += (final_mid - fill.price) * fill.quantity
            else:
                eod_sell += (fill.price - final_mid) * fill.quantity
    stats["eod_markout_buy"] = _round_or_none(eod_buy)
    stats["eod_markout_sell"] = _round_or_none(eod_sell)
    return stats


def _candidate_matches_actual(
    candidate_orders: list[tuple[int, int]],
    actual_orders: list[tuple[int, int]],
) -> bool:
    return list(candidate_orders) == list(actual_orders)


def analyze_event_log(
    *,
    day: int,
    event_log: EventLog,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    events = event_log.events
    if not events:
        return rows, {"day": day, "events": 0, "errors": 0, "final_pnl": {}}

    prior_trader_data = ""
    pre_position = {product: 0 for product in events[0].order_depths}

    for index, event in enumerate(events):
        coeffs = _coefficients_for_event(event, prior_trader_data)
        for symbol in TARGET_SYMBOLS:
            row = {
                "day": day,
                "timestamp": event.timestamp,
                "symbol": symbol,
                "pre_position": int(pre_position.get(symbol, 0)),
            }
            row.update(
                _diagnose_smile_quote(
                    event=event,
                    symbol=symbol,
                    pre_position=int(pre_position.get(symbol, 0)),
                    coeffs=coeffs,
                )
            )
            order_stats = _actual_order_stats(event, symbol)
            row.update(order_stats)
            row.update(_fill_stats(events=events, index=index, symbol=symbol, horizons=horizons))
            compare_window = event.timestamp < v9.FORCE_FLATTEN_START
            row["candidate_matches_actual"] = (
                True
                if not compare_window
                else _candidate_matches_actual(
                    row["candidate_orders"],
                    order_stats["actual_orders"],
                )
            )
            rows.append(row)

        prior_trader_data = event.trader_data
        pre_position = dict(event.position)

    day_summary = {
        "day": day,
        "events": len(events),
        "errors": sum(1 for event in events if event.errors),
        "final_pnl": dict(events[-1].pnl),
        "total_pnl": float(sum(events[-1].pnl.values())),
        "total_fills": sum(len(event.fills) for event in events),
    }
    return rows, day_summary


def _sum_float(rows: list[dict[str, Any]], key: str) -> float:
    total = 0.0
    for row in rows:
        value = row.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            total += float(value)
    return total


def _numeric_values(rows: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = row.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            values.append(float(value))
    return values


def _quantile(sorted_values: list[float], q: float) -> float | None:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    idx = (len(sorted_values) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_values[lo]
    weight = idx - lo
    return sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight


def _distribution(rows: list[dict[str, Any]], key: str) -> dict[str, float | int | None]:
    values = sorted(_numeric_values(rows, key))
    if not values:
        return {
            "count": 0,
            "mean": None,
            "p10": None,
            "p50": None,
            "p90": None,
            "min": None,
            "max": None,
        }
    return {
        "count": len(values),
        "mean": _round_or_none(sum(values) / len(values)),
        "p10": _round_or_none(_quantile(values, 0.10)),
        "p50": _round_or_none(_quantile(values, 0.50)),
        "p90": _round_or_none(_quantile(values, 0.90)),
        "min": _round_or_none(values[0]),
        "max": _round_or_none(values[-1]),
    }


def _decision_rollup(rows: list[dict[str, Any]]) -> dict[str, Any]:
    bucket_counts = Counter(str(row["decision_bucket"]) for row in rows)
    top_bucket, top_count = bucket_counts.most_common(1)[0]
    emitted_ticks = sum(1 for row in rows if int(row["actual_order_count"]) > 0)
    fill_ticks = sum(1 for row in rows if int(row["fill_count"]) > 0)
    return {
        "rows": len(rows),
        "dominant_failure": _dominant_failure(rows),
        "top_bucket": top_bucket,
        "top_bucket_count": top_count,
        "emitted_ticks": emitted_ticks,
        "fill_ticks": fill_ticks,
        "fill_count": sum(int(row["fill_count"]) for row in rows),
        "actual_orders": sum(int(row["actual_order_count"]) for row in rows),
        "fill_rate": fill_ticks / emitted_ticks if emitted_ticks else 0.0,
        "markout_100": _round_or_none(_sum_float(rows, "markout_100")),
        "markout_buy_100": _round_or_none(_sum_float(rows, "markout_buy_100")),
        "markout_sell_100": _round_or_none(_sum_float(rows, "markout_sell_100")),
    }


def summarize(rows: list[dict[str, Any]], day_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    by_day_symbol: list[dict[str, Any]] = []
    by_day_symbol_side: list[dict[str, Any]] = []
    by_symbol: list[dict[str, Any]] = []
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    symbol_grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["day"]), str(row["symbol"]))].append(row)
        symbol_grouped[str(row["symbol"])].append(row)

    final_pnl_by_day_symbol: dict[tuple[int, str], float] = {}
    for day_summary in day_summaries:
        day = int(day_summary["day"])
        for symbol, pnl in day_summary["final_pnl"].items():
            final_pnl_by_day_symbol[(day, symbol)] = float(pnl)

    for (day, symbol), group in sorted(grouped.items()):
        bucket_counts = Counter(str(row["decision_bucket"]) for row in group)
        fresh_fit_counts = Counter(str(row["fresh_fit_status"]) for row in group)
        top_bucket, top_bucket_count = bucket_counts.most_common(1)[0]
        emitted_ticks = sum(1 for row in group if row["actual_order_count"] > 0)
        fill_ticks = sum(1 for row in group if row["fill_count"] > 0)
        by_day_symbol.append({
            "day": day,
            "symbol": symbol,
            "rows": len(group),
            "complete_book_ticks": sum(
                1
                for row in group
                if row["best_bid"] is not None and row["best_ask"] is not None
            ),
            "usable_coeff_ticks": sum(1 for row in group if row["usable_coeffs"]),
            "fresh_fit_ok_ticks": fresh_fit_counts.get("ok", 0),
            "emitted_ticks": emitted_ticks,
            "fill_ticks": fill_ticks,
            "actual_orders": sum(int(row["actual_order_count"]) for row in group),
            "actual_buy_qty": sum(int(row["actual_buy_qty"]) for row in group),
            "actual_sell_qty": sum(int(row["actual_sell_qty"]) for row in group),
            "fill_count": sum(int(row["fill_count"]) for row in group),
            "fill_qty": sum(int(row["fill_qty"]) for row in group),
            "fill_source_depth": sum(int(row["fill_source_depth"]) for row in group),
            "fill_source_market_trade": sum(
                int(row["fill_source_market_trade"]) for row in group
            ),
            "candidate_mismatch_ticks": sum(
                1 for row in group if not row["candidate_matches_actual"]
            ),
            "final_pnl": final_pnl_by_day_symbol.get((day, symbol), 0.0),
            "markout_10": _round_or_none(_sum_float(group, "markout_10")),
            "markout_50": _round_or_none(_sum_float(group, "markout_50")),
            "markout_100": _round_or_none(_sum_float(group, "markout_100")),
            "markout_buy_100": _round_or_none(_sum_float(group, "markout_buy_100")),
            "markout_sell_100": _round_or_none(_sum_float(group, "markout_sell_100")),
            "eod_markout_buy": _round_or_none(_sum_float(group, "eod_markout_buy")),
            "eod_markout_sell": _round_or_none(_sum_float(group, "eod_markout_sell")),
            "dominant_failure": _dominant_failure(group),
            "top_bucket": top_bucket,
            "top_bucket_count": top_bucket_count,
            "bucket_counts": dict(bucket_counts),
            "fresh_fit_counts": dict(fresh_fit_counts),
            "distributions": {
                "spread": _distribution(group, "spread"),
                "market_iv": _distribution(group, "market_iv"),
                "model_iv": _distribution(group, "model_iv"),
                "residual": _distribution(group, "residual"),
                "z_score": _distribution(group, "z_score"),
            },
        })

        for side in ("buy", "sell"):
            order_qty_key = f"actual_{side}_qty"
            fill_qty_key = f"fill_{side}_qty"
            markout_key = f"markout_{side}_100"
            eod_key = f"eod_markout_{side}"
            by_day_symbol_side.append({
                "day": day,
                "symbol": symbol,
                "side": side.upper(),
                "order_ticks": sum(1 for row in group if int(row.get(order_qty_key, 0)) > 0),
                "order_qty": sum(int(row.get(order_qty_key, 0)) for row in group),
                "fill_ticks": sum(1 for row in group if int(row.get(fill_qty_key, 0)) > 0),
                "fill_qty": sum(int(row.get(fill_qty_key, 0)) for row in group),
                "markout_100": _round_or_none(_sum_float(group, markout_key)),
                "eod_markout": _round_or_none(_sum_float(group, eod_key)),
            })

    for symbol, group in sorted(symbol_grouped.items()):
        symbol_pnl = sum(
            final_pnl_by_day_symbol.get((int(day_summary["day"]), symbol), 0.0)
            for day_summary in day_summaries
        )
        rollup = _decision_rollup(group)
        rollup.update({
            "symbol": symbol,
            "final_pnl": symbol_pnl,
            "distributions": {
                "spread": _distribution(group, "spread"),
                "market_iv": _distribution(group, "market_iv"),
                "model_iv": _distribution(group, "model_iv"),
                "residual": _distribution(group, "residual"),
                "z_score": _distribution(group, "z_score"),
            },
        })
        by_symbol.append(rollup)

    overall_buckets = Counter(str(row["decision_bucket"]) for row in rows)
    no_order_rows = [row for row in rows if int(row["actual_order_count"]) == 0]
    no_order_buckets = Counter(str(row["decision_bucket"]) for row in no_order_rows)
    target_pnl = sum(
        item["final_pnl"]
        for item in by_day_symbol
        if item["symbol"] in TARGET_SYMBOLS
    )
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "strategy": "r3_v9_distilled_iv_maker",
        "target_symbols": list(TARGET_SYMBOLS),
        "days": [int(day_summary["day"]) for day_summary in day_summaries],
        "rows": len(rows),
        "events": sum(int(day_summary["events"]) for day_summary in day_summaries),
        "errors": sum(int(day_summary["errors"]) for day_summary in day_summaries),
        "total_pnl_by_day": {
            str(day_summary["day"]): float(day_summary["total_pnl"])
            for day_summary in day_summaries
        },
        "final_pnl_by_day": {
            str(day_summary["day"]): day_summary["final_pnl"]
            for day_summary in day_summaries
        },
        "target_pnl": target_pnl,
        "overall_bucket_counts": dict(overall_buckets),
        "no_order_bucket_counts": dict(no_order_buckets),
        "by_day_symbol": by_day_symbol,
        "by_day_symbol_side": by_day_symbol_side,
        "by_symbol": by_symbol,
        "dominant_failure": _dominant_failure(rows),
    }


def _dominant_failure(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "no_events"
    emitted = sum(1 for row in rows if int(row["actual_order_count"]) > 0)
    filled = sum(1 for row in rows if int(row["fill_count"]) > 0)
    if emitted == 0:
        return "quote_eligibility"
    if filled == 0:
        return "quoted_but_not_filled"
    markout_100 = _sum_float(rows, "markout_100")
    if (filled / emitted) < 0.01:
        if markout_100 < 0:
            return "quoted_but_rare_fills_adverse"
        return "quoted_but_not_filled"
    if markout_100 < 0:
        return "filled_but_adverse"
    no_order_counts = Counter(
        str(row["decision_bucket"])
        for row in rows
        if int(row["actual_order_count"]) == 0
    )
    top_no_order = no_order_counts.most_common(1)[0][0] if no_order_counts else ""
    if top_no_order in {"FIT_MIN_POINTS", "FIT_MIN_R2", "no_underlying_mid"}:
        return "calibration_or_fit_gate"
    return "thin_executable_atm_flow"


def _csv_value(value: Any) -> Any:
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"))
    return value


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "day",
        "timestamp",
        "symbol",
        "pre_position",
        "underlying_mid",
        "coeff_source",
        "fresh_fit_status",
        "fresh_fit_points",
        "fresh_fit_r2",
        "usable_coeffs",
        "best_bid",
        "best_ask",
        "spread",
        "option_mid",
        "market_iv",
        "model_iv",
        "fair_raw",
        "fair_inventory_adjusted",
        "residual",
        "z_score",
        "candidate_buy_price",
        "candidate_buy_qty",
        "candidate_sell_price",
        "candidate_sell_qty",
        "decision_bucket",
        "candidate_orders",
        "actual_order_count",
        "actual_buy_qty",
        "actual_sell_qty",
        "actual_orders",
        "candidate_matches_actual",
        "fill_count",
        "fill_qty",
        "fill_buy_qty",
        "fill_sell_qty",
        "fill_source_depth",
        "fill_source_market_trade",
        "markout_10",
        "markout_50",
        "markout_100",
        "markout_buy_10",
        "markout_sell_10",
        "markout_buy_50",
        "markout_sell_50",
        "markout_buy_100",
        "markout_sell_100",
        "eod_markout_buy",
        "eod_markout_sell",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(lines)


def _pct(numerator: int | float, denominator: int | float) -> str:
    if denominator == 0:
        return "0.0%"
    return f"{100.0 * float(numerator) / float(denominator):.1f}%"


def _format_float(value: Any, digits: int = 2) -> str:
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return ""
    return f"{float(value):.{digits}f}"


def _dist_fmt(distributions: dict[str, Any], key: str, stat: str, digits: int = 3) -> str:
    value = distributions.get(key, {}).get(stat)
    return _format_float(value, digits)


def _resolve_report_paths(out_dir_arg: str, stem_arg: str) -> dict[str, Path]:
    stem = stem_arg.strip()
    if (
        not stem
        or stem in {".", ".."}
        or Path(stem).name != stem
        or not _SAFE_STEM_RE.fullmatch(stem)
    ):
        raise ValueError(
            "--stem must be a single safe filename stem using letters, numbers, dot, "
            "underscore, or hyphen"
        )

    repo_root = _REPO_ROOT.resolve()
    out_dir = Path(out_dir_arg)
    if not out_dir.is_absolute():
        out_dir = repo_root / out_dir
    out_dir = out_dir.resolve()
    if out_dir != repo_root and repo_root not in out_dir.parents:
        raise ValueError("--out-dir must resolve inside the repository")

    return {
        "markdown": out_dir / f"{stem}.md",
        "html": out_dir / f"{stem}.html",
        "rows_csv": out_dir / f"{stem}_rows.csv",
        "summary_json": out_dir / f"{stem}_summary.json",
    }


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    by_day_symbol = summary["by_day_symbol"]

    symbol_rollup_rows = []
    for item in summary["by_symbol"]:
        symbol_rollup_rows.append([
            item["symbol"],
            item["dominant_failure"],
            item["emitted_ticks"],
            item["fill_ticks"],
            _pct(item["fill_ticks"], item["emitted_ticks"]),
            item["fill_count"],
            _format_float(item["final_pnl"]),
            _format_float(item["markout_100"]),
            item["top_bucket"],
        ])

    strike_rows = []
    for item in by_day_symbol:
        strike_rows.append([
            item["day"],
            item["symbol"],
            item["dominant_failure"],
            item["emitted_ticks"],
            item["fill_ticks"],
            _pct(item["fill_ticks"], item["emitted_ticks"]),
            item["fill_count"],
            item["fill_source_market_trade"],
            _format_float(item["final_pnl"]),
            _format_float(item["markout_100"]),
            item["top_bucket"],
            item["top_bucket_count"],
        ])

    side_rows = []
    for item in summary["by_day_symbol_side"]:
        side_rows.append([
            item["day"],
            item["symbol"],
            item["side"],
            item["order_ticks"],
            item["order_qty"],
            item["fill_ticks"],
            item["fill_qty"],
            _format_float(item["markout_100"]),
            _format_float(item["eod_markout"]),
        ])

    distribution_rows = []
    for item in by_day_symbol:
        dists = item["distributions"]
        distribution_rows.append([
            item["day"],
            item["symbol"],
            _dist_fmt(dists, "spread", "p50", 2),
            _dist_fmt(dists, "spread", "p90", 2),
            _dist_fmt(dists, "market_iv", "p50", 4),
            _dist_fmt(dists, "model_iv", "p50", 4),
            _dist_fmt(dists, "residual", "p10", 2),
            _dist_fmt(dists, "residual", "p50", 2),
            _dist_fmt(dists, "residual", "p90", 2),
            _dist_fmt(dists, "z_score", "p10", 2),
            _dist_fmt(dists, "z_score", "p50", 2),
            _dist_fmt(dists, "z_score", "p90", 2),
        ])

    pnl_rows = []
    for day, pnl_by_product in sorted(summary["final_pnl_by_day"].items()):
        target_pnl = sum(float(pnl_by_product.get(symbol, 0.0)) for symbol in TARGET_SYMBOLS)
        total_pnl = summary["total_pnl_by_day"][str(day)]
        pnl_rows.append([
            day,
            _format_float(total_pnl),
            _format_float(target_pnl),
            _format_float(pnl_by_product.get("VEV_4000", 0.0)),
            _format_float(pnl_by_product.get(v9.UNDERLYING, 0.0)),
        ])

    bucket_rows = [
        [bucket, count, _pct(count, summary["rows"])]
        for bucket, count in Counter(summary["overall_bucket_counts"]).most_common(20)
    ]
    no_order_rows = [
        [bucket, count]
        for bucket, count in Counter(summary["no_order_bucket_counts"]).most_common(20)
    ]

    artifacts = summary.get("artifacts", {})
    rows_csv = artifacts.get("rows_csv", "reports/round-3/r3_v9_atm_attribution_rows.csv")
    summary_json = artifacts.get(
        "summary_json",
        "reports/round-3/r3_v9_atm_attribution_summary.json",
    )
    html_path = artifacts.get("html", "reports/round-3/r3_v9_atm_attribution.html")

    text = f"""# R3 V9 ATM Attribution

Generated: `{summary["generated_at"]}`

Strategy: `strategies/r3_v9_distilled_iv_maker.py`

Target symbols: `{", ".join(TARGET_SYMBOLS)}`

## Verdict

Dominant failure bucket: **{summary["dominant_failure"]}**

The current ATM cluster PnL across the analyzed days is
`{_format_float(summary["target_pnl"])}`. This report diagnoses the existing
uploadable V9 maker surface only; it does not change strategy logic.

## Per-Strike Failure Rollup

{_md_table([
        "symbol",
        "dominant_failure",
        "order_ticks",
        "fill_ticks",
        "fill_rate",
        "fills",
        "final_pnl",
        "markout_100",
        "top_bucket",
    ], symbol_rollup_rows)}

## Day-Level PnL

{_md_table(["day", "total_pnl", "atm_cluster_pnl", "VEV_4000", v9.UNDERLYING], pnl_rows)}

## ATM Strike Attribution

{_md_table([
        "day",
        "symbol",
        "dominant_failure",
        "order_ticks",
        "fill_ticks",
        "fill_rate",
        "fills",
        "market_trade_fills",
        "final_pnl",
        "markout_100",
        "top_bucket",
        "top_bucket_count",
    ], strike_rows)}

## Side-Split Fill And Markout

{_md_table([
        "day",
        "symbol",
        "side",
        "order_ticks",
        "order_qty",
        "fill_ticks",
        "fill_qty",
        "markout_100",
        "eod_markout",
    ], side_rows)}

## IV / Residual / Spread Distributions

{_md_table([
        "day",
        "symbol",
        "spread_p50",
        "spread_p90",
        "market_iv_p50",
        "model_iv_p50",
        "resid_p10",
        "resid_p50",
        "resid_p90",
        "z_p10",
        "z_p50",
        "z_p90",
    ], distribution_rows)}

## Decision Bucket Distribution

{_md_table(["bucket", "rows", "share"], bucket_rows)}

## No-Order Bucket Distribution

{_md_table(["bucket", "rows"], no_order_rows)}

## Method

- Runs `BacktestEngine` with `BacktestConfig(fill_model="intercept")`.
- Replays the V9 live-smile fit and `_trade_smile_voucher` decision logic
  offline using the event-log order books and the actual prior `traderData`.
- Joins actual `TimestepEvent.submitted_orders` and `fills`.
- Fill source is limited to current engine data: `depth` or `market_trade`.
- Markouts are 10/50/100 event rows after each fill, using event-log mid prices.

## Artifacts

- Rows CSV: `{rows_csv}`
- Summary JSON: `{summary_json}`
- HTML view: `{html_path}`
"""
    path.write_text(text, encoding="utf-8")


def _bar(width: float, label: str, value: str) -> str:
    width = max(0.0, min(100.0, width))
    safe_label = html_lib.escape(label, quote=True)
    safe_value = html_lib.escape(value, quote=True)
    return (
        "<div class='bar-row'><span class='bar-label'>"
        f"{safe_label}</span><div class='bar-track'><div class='bar-fill' "
        f"style='width:{width:.1f}%'></div></div>"
        f"<span class='bar-value'>{safe_value}</span></div>"
    )


def write_html(summary: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    by_symbol: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for item in summary["by_day_symbol"]:
        symbol = item["symbol"]
        by_symbol[symbol]["orders"] += item["actual_orders"]
        by_symbol[symbol]["fills"] += item["fill_count"]
        by_symbol[symbol]["pnl"] += item["final_pnl"]

    max_orders = max((v["orders"] for v in by_symbol.values()), default=1.0) or 1.0
    max_fills = max((v["fills"] for v in by_symbol.values()), default=1.0) or 1.0
    max_abs_pnl = max((abs(v["pnl"]) for v in by_symbol.values()), default=1.0) or 1.0

    symbol_cards = []
    for symbol, values in sorted(by_symbol.items()):
        safe_symbol = html_lib.escape(symbol, quote=True)
        pnl_width = 100.0 * abs(values["pnl"]) / max_abs_pnl
        symbol_cards.append(
            "<section class='card'>"
            f"<h2>{safe_symbol}</h2>"
            f"{_bar(100.0 * values['orders'] / max_orders, 'orders', str(int(values['orders'])))}"
            f"{_bar(100.0 * values['fills'] / max_fills, 'fills', str(int(values['fills'])))}"
            f"{_bar(pnl_width, 'pnl', _format_float(values['pnl']))}"
            "</section>"
        )

    bucket_total = sum(summary["overall_bucket_counts"].values()) or 1
    bucket_bars = []
    for bucket, count in Counter(summary["overall_bucket_counts"]).most_common(12):
        bucket_bars.append(_bar(100.0 * count / bucket_total, bucket, str(count)))

    rollup_rows = []
    for item in summary["by_symbol"]:
        safe_fill_rate = html_lib.escape(
            _pct(item["fill_ticks"], item["emitted_ticks"]),
            quote=True,
        )
        rollup_rows.append(
            "<tr>"
            f"<td>{html_lib.escape(str(item['symbol']), quote=True)}</td>"
            f"<td>{html_lib.escape(str(item['dominant_failure']), quote=True)}</td>"
            f"<td>{int(item['emitted_ticks'])}</td>"
            f"<td>{int(item['fill_ticks'])}</td>"
            f"<td>{safe_fill_rate}</td>"
            f"<td>{html_lib.escape(_format_float(item['final_pnl']), quote=True)}</td>"
            f"<td>{html_lib.escape(_format_float(item['markout_100']), quote=True)}</td>"
            "</tr>"
        )

    generated_at = summary["generated_at"]
    dominant_failure = summary["dominant_failure"]
    safe_generated_at = html_lib.escape(str(generated_at), quote=True)
    safe_dominant_failure = html_lib.escape(str(dominant_failure), quote=True)
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>R3 V9 ATM Attribution</title>
<style>
body {{
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  margin: 32px;
  color: #17202a;
}}
h1 {{ margin-bottom: 4px; }}
.meta {{ color: #5d6d7e; margin-bottom: 24px; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; }}
.card {{ border: 1px solid #d7dbdd; border-radius: 8px; padding: 16px; background: #fbfcfc; }}
.bar-row {{
  display: grid;
  grid-template-columns: 96px 1fr 72px;
  gap: 10px;
  align-items: center;
  margin: 8px 0;
}}
.bar-label {{ font-size: 13px; color: #34495e; overflow: hidden; text-overflow: ellipsis; }}
.bar-value {{ font-variant-numeric: tabular-nums; text-align: right; }}
.bar-track {{ height: 10px; background: #ecf0f1; border-radius: 999px; overflow: hidden; }}
.bar-fill {{ height: 100%; background: #2874a6; }}
table {{ border-collapse: collapse; width: 100%; margin: 16px 0 24px; }}
th, td {{ border-bottom: 1px solid #d7dbdd; padding: 8px 10px; text-align: left; }}
th {{ background: #f4f6f7; font-weight: 600; }}
</style>
</head>
<body>
<h1>R3 V9 ATM Attribution</h1>
<div class="meta">
Generated {safe_generated_at}. Dominant failure:
<strong>{safe_dominant_failure}</strong>.
</div>
<h2>Strike Summary</h2>
<div class="grid">
{''.join(symbol_cards)}
</div>
<h2>Per-Strike Failure Rollup</h2>
<table>
<thead>
<tr>
<th>symbol</th><th>dominant_failure</th><th>order_ticks</th><th>fill_ticks</th>
<th>fill_rate</th><th>final_pnl</th><th>markout_100</th>
</tr>
</thead>
<tbody>
{''.join(rollup_rows)}
</tbody>
</table>
<h2>Decision Buckets</h2>
<section class="card">
{''.join(bucket_bars)}
</section>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


def run_analysis(
    *,
    data_dir: Path,
    days: list[int],
    round_num: int,
    horizons: tuple[int, ...],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    day_summaries: list[dict[str, Any]] = []
    for day in days:
        engine = BacktestEngine(
            BacktestConfig(fill_model="intercept", data_dir=str(data_dir), capture_detail=True)
        )
        event_log = engine.run(v9.Trader(), round_num, day)
        rows, day_summary = analyze_event_log(
            day=day,
            event_log=event_log,
            horizons=horizons,
        )
        all_rows.extend(rows)
        day_summaries.append(day_summary)
    summary = summarize(all_rows, day_summaries)
    summary["data_dir"] = str(data_dir)
    summary["round"] = round_num
    summary["horizons"] = list(horizons)
    return all_rows, day_summaries, summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="ROUND_3", help="R3 CSV data directory")
    parser.add_argument("--round", type=int, default=3, dest="round_num")
    parser.add_argument("--days", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out-dir", default="reports/round-3")
    parser.add_argument("--stem", default=DEFAULT_REPORT_STEM)
    parser.add_argument("--horizons", type=int, nargs="+", default=list(DEFAULT_HORIZONS))
    return parser.parse_args(argv)


def _validate_horizons(horizons: tuple[int, ...]) -> None:
    if not horizons:
        raise ValueError("--horizons must include at least one positive integer")
    bad = [horizon for horizon in horizons if horizon <= 0]
    if bad:
        raise ValueError(f"--horizons must be positive integers, got {bad}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    horizons = tuple(int(h) for h in args.horizons)
    try:
        _validate_horizons(horizons)
        report_paths = _resolve_report_paths(args.out_dir, args.stem)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    rows, _day_summaries, summary = run_analysis(
        data_dir=data_dir,
        days=[int(day) for day in args.days],
        round_num=int(args.round_num),
        horizons=horizons,
    )

    md_path = report_paths["markdown"]
    html_path = report_paths["html"]
    rows_path = report_paths["rows_csv"]
    summary_path = report_paths["summary_json"]

    write_csv(rows, rows_path)
    summary["artifacts"] = {
        "markdown": str(md_path),
        "html": str(html_path),
        "rows_csv": str(rows_path),
        "summary_json": str(summary_path),
    }
    write_markdown(summary, md_path)
    write_html(summary, html_path)
    summary_path.write_text(
        json.dumps(_jsonable(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(f"Wrote {md_path}")
    print(f"Wrote {html_path}")
    print(f"Wrote {rows_path}")
    print(f"Wrote {summary_path}")
    print(f"Dominant failure: {summary['dominant_failure']}")
    print(f"Target ATM PnL: {summary['target_pnl']:+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
