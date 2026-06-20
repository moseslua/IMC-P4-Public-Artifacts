"""Parse a Prosperity portal download into a typed `PortalRun`.

A portal download (`performance/<id>/<id>.log`) is a JSON envelope with:
    activitiesLog : str  - semicolon CSV per (day, ts, product)
    tradeHistory  : list - SUBMISSION + bot-bot trades, timestamp-ordered
    logs          : list - per-tick records; `lambdaLog` is the tick state

Each `lambdaLog` decodes to a 5-tuple:
    [state, own_orders, conversions, post_traderData, algo_log]
with `state` = [timestamp, prev_traderData, listings, order_depths,
                own_trades, market_trades, position, observations].

No strategy code runs during parsing.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from src.core.models import Order, OrderDepth, Trade
from src.backtester.reconcile.diff_types import PortalRun, PortalTick


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# v2 marker emitted at compressed-state slot 8 by `_logger_template.py`.
# When present across all ticks in a log, state[5] is already per-tick fresh
# (diffed at the Logger level) and tradeHistory reconstruction is redundant.
V2_FRESH_MT_MARKER = "v2:fresh_mt"


def parse_portal_log(path: str | Path) -> PortalRun:
    """Parse `performance/<id>/<id>.log` into a `PortalRun`.

    Logger-version aware: if every tick's compressed state carries the
    ``"v2:fresh_mt"`` marker at slot 8, ``PortalTick.market_trades`` is
    taken directly from the per-tick fresh ``state[5]``. Otherwise
    (pre-v2 logs), ``market_trades`` is reconstructed from ``tradeHistory``
    via ``synthesize_aggressor_trades`` — preserving the pre-v2 fallback
    path described in `backtester-refresh` §C.

    Raises on schema drift or non-integral float prices.
    """
    p = Path(path)
    with open(p) as f:
        env = json.load(f)

    # Prefer the numeric portal ID (filename stem) over the UUID in `submissionId`.
    submission_id = p.stem
    activities = env.get("activitiesLog") or ""
    logs = env.get("logs") or []
    trade_history = env.get("tradeHistory") or []

    # --- parse activitiesLog: (day, ts, product) -> (mid, pnl) ---
    day, act_by_ts = _parse_activities_log(activities)

    # --- parse tradeHistory ---
    # SUBMISSION fills per timestamp (ground truth for matcher)
    gt_fills_by_ts = _submission_trades_by_ts(trade_history)

    # First pass: parse all lambdaLog records and detect whether every tick
    # carries the v2 marker. A single non-marker tick forces the whole run
    # into the v1/reconstruction branch.
    parsed_ticks: list[tuple[PortalTick, bool]] = []
    all_have_marker = bool(logs)  # empty-logs run: stays False
    for entry in logs:
        raw = entry.get("lambdaLog") or ""
        if not raw:
            continue
        tick, has_marker = _parse_lambda_record(raw)
        parsed_ticks.append((tick, has_marker))
        if not has_marker:
            all_have_marker = False

    # Per-tick aggressive flow source: trust state[5] on v2 logs; else
    # reconstruct from tradeHistory (synthesize SUBMISSION → BOT_AGGRESSOR).
    market_trades_by_ts: dict[int, dict[str, list[Trade]]]
    if all_have_marker:
        market_trades_by_ts = {}  # use tick.market_trades directly below
    else:
        market_trades_by_ts = _non_submission_trades_by_ts(trade_history)

    # Second pass: attach per-tick ground truth + finalize market_trades
    ticks: list[PortalTick] = []
    products: set[str] = set()
    for tick, _has_marker in parsed_ticks:
        ts = tick.timestamp
        if not all_have_marker:
            # Reconstruction branch — override sticky state[5] with
            # synthesized per-tick market trades.
            tick.market_trades = market_trades_by_ts.get(ts, {})
        # else: tick.market_trades already populated from fresh state[5]
        act = act_by_ts.get(ts, {})
        tick.gt_mid = {p: v[0] for p, v in act.items()}
        tick.gt_pnl = {p: v[1] for p, v in act.items()}
        tick.gt_fills = gt_fills_by_ts.get(ts, [])
        products.update(tick.book.keys())
        products.update(act.keys())
        ticks.append(tick)

    return PortalRun(
        submission_id=submission_id,
        day=day,
        products=sorted(products),
        ticks=ticks,
    )


# ---------------------------------------------------------------------------
# lambdaLog
# ---------------------------------------------------------------------------

def _parse_lambda_record(raw: str) -> tuple[PortalTick, bool]:
    """Parse one lambdaLog tick record. Returns (tick, has_v2_marker).

    `has_v2_marker` is True when compressed-state slot 8 equals
    `V2_FRESH_MT_MARKER` — in that case `state[5]` is already per-tick fresh
    (the Logger diffed it). Pre-v2 logs have 8-element compressed states;
    v2 logs have 9 elements with the marker at index 8.
    """
    rec = json.loads(raw)
    if not (isinstance(rec, list) and len(rec) >= 4):
        raise ValueError(f"lambdaLog record is not a 4/5-tuple: {rec[:60] if isinstance(rec, list) else rec}")
    state, own_orders, conversions, _post_trader_data, *_rest = (
        rec if len(rec) >= 5 else rec + [""]
    )
    if not (isinstance(state, list) and len(state) >= 8):
        raise ValueError(f"lambdaLog state is not a 8-tuple: got len={len(state) if isinstance(state, list) else 'n/a'}")

    has_v2_marker = (
        len(state) >= 9 and state[8] == V2_FRESH_MT_MARKER
    )

    timestamp = int(state[0])
    order_depths_raw = state[3] or {}
    market_trades_raw = state[5] or []  # flat list of [sym,px,qty,buyer,seller,ts]
    position_raw = state[6] or {}

    book: dict[str, OrderDepth] = {}
    for product, sides in order_depths_raw.items():
        # sides is [buy_orders, sell_orders], each {"price_str": vol}
        buys_raw, sells_raw = sides[0] or {}, sides[1] or {}
        buys = {int(px): int(vol) for px, vol in buys_raw.items()}
        sells = {int(px): int(vol) for px, vol in sells_raw.items()}
        book[product] = OrderDepth(buy_orders=buys, sell_orders=sells)

    # market_trades arrives as a flat list of 6-tuples: [sym, px, qty, buyer, seller, ts]
    market_trades: dict[str, list[Trade]] = {}
    for t in market_trades_raw or []:
        sym = str(t[0])
        trade = Trade(
            symbol=sym,
            price=_coerce_int_price(t[1]),
            quantity=int(t[2]),
            buyer=str(t[3]) if len(t) > 3 else "",
            seller=str(t[4]) if len(t) > 4 else "",
            timestamp=int(t[5]) if len(t) > 5 else timestamp,
        )
        market_trades.setdefault(sym, []).append(trade)

    position_before = {str(p): int(q) for p, q in position_raw.items()}

    submitted: dict[str, list[Order]] = {}
    for row in own_orders or []:
        # row is [symbol, price, quantity]
        sym = str(row[0])
        px = _coerce_int_price(row[1])
        qty = int(row[2])
        submitted.setdefault(sym, []).append(Order(symbol=sym, price=px, quantity=qty))

    tick = PortalTick(
        timestamp=timestamp,
        book=book,
        market_trades=market_trades,
        position_before=position_before,
        submitted_orders=submitted,
        conversions=int(conversions or 0),
    )
    return tick, has_v2_marker


def _coerce_int_price(v) -> int:
    """Portal prices arrive as floats like `13007.0` — coerce, reject non-integral."""
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        if not v.is_integer():
            raise ValueError(f"non-integral price in portal log: {v!r}")
        return int(v)
    if isinstance(v, str):
        try:
            return int(v)
        except ValueError:
            fv = float(v)
            if not fv.is_integer():
                raise ValueError(f"non-integral price in portal log: {v!r}")
            return int(fv)
    raise ValueError(f"unexpected price type {type(v).__name__}: {v!r}")


# ---------------------------------------------------------------------------
# tradeHistory
# ---------------------------------------------------------------------------

def _submission_trades_by_ts(history: list[dict]) -> dict[int, list[Trade]]:
    out: dict[int, list[Trade]] = {}
    for t in history:
        buyer = t.get("buyer", "") or ""
        seller = t.get("seller", "") or ""
        if buyer != "SUBMISSION" and seller != "SUBMISSION":
            continue
        ts = int(t.get("timestamp", 0))
        trade = Trade(
            symbol=str(t.get("symbol", "")),
            price=_coerce_int_price(t.get("price", 0)),
            quantity=int(t.get("quantity", 0)),
            buyer=buyer,
            seller=seller,
            timestamp=ts,
        )
        out.setdefault(ts, []).append(trade)
    return out


def _non_submission_trades_by_ts(history: list[dict]) -> dict[int, dict[str, list[Trade]]]:
    """Per-tick market flow observable by our fill model, by (ts, symbol).

    Delegates row-level SUBMISSION→BOT_AGGRESSOR promotion to the shared
    `synthesize_aggressor_trades` primitive, then groups by `(timestamp,
    symbol)` into the dict-of-dict shape the reconcile harness expects.

    Shape matches TradingState.market_trades (dict[symbol, list[Trade]]).
    """
    # Lazy import to avoid circular deps during package import.
    from src.backtester.trade_xform import synthesize_aggressor_trades

    synthesized = synthesize_aggressor_trades(history)
    out: dict[int, dict[str, list[Trade]]] = {}
    for t in synthesized:
        ts = int(t.get("timestamp", 0))
        sym = str(t.get("symbol", ""))
        trade = Trade(
            symbol=sym,
            price=_coerce_int_price(t.get("price", 0)),
            quantity=int(t.get("quantity", 0)),
            buyer=str(t.get("buyer", "") or ""),
            seller=str(t.get("seller", "") or ""),
            timestamp=ts,
        )
        out.setdefault(ts, {}).setdefault(sym, []).append(trade)
    return out


# ---------------------------------------------------------------------------
# activitiesLog
# ---------------------------------------------------------------------------

def _parse_activities_log(csv_text: str) -> tuple[int, dict[int, dict[str, tuple[float, float]]]]:
    """Returns (day, {timestamp: {product: (mid, pnl)}})."""
    reader = csv.DictReader(io.StringIO(csv_text), delimiter=";")
    out: dict[int, dict[str, tuple[float, float]]] = {}
    day_val: int = 0
    for row in reader:
        try:
            ts = int(row["timestamp"])
            product = row["product"]
            mid_raw = row.get("mid_price", "") or ""
            pnl_raw = row.get("profit_and_loss", "") or ""
            mid = float(mid_raw) if mid_raw != "" else float("nan")
            pnl = float(pnl_raw) if pnl_raw != "" else 0.0
            day_val = int(row.get("day", day_val))
        except (KeyError, ValueError):
            continue
        out.setdefault(ts, {})[product] = (mid, pnl)
    return day_val, out
