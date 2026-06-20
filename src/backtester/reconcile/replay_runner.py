"""Forced-replay runner: feed portal's submitted orders through our fill model.

The runner is oblivious to strategy code. It iterates `PortalRun.ticks` in
order, invokes the fill model with `(orders, book, market_trades, position,
limits)`, accumulates cash + position, and produces one `TickDiff` per
(timestamp, product) against the ground-truth attached to the tick.
"""

from __future__ import annotations

import time
from typing import Protocol

from src.core.models import Order, OrderDepth, Trade
from src.backtester.event_log import Fill
from src.backtester.fill_models import AcceleratedFill, InterceptFill, _check_limits
from src.backtester.matching import check_position_limits as _cancel_all_limits
from src.backtester.reconcile.diff_types import (
    PortalRun, PortalTick, RunMetadata, ReplayResult, TickDiff,
)
from src.backtester.reconcile.mid_rules import portal_mid


# Round-1/2 limits (per CLAUDE.md). Extended as new products appear.
DEFAULT_LIMITS: dict[str, int] = {
    "ASH_COATED_OSMIUM": 80,
    "INTARIAN_PEPPER_ROOT": 80,
    "EMERALDS": 50,
    "TOMATOES": 50,
    "RAINFOREST_RESIN": 50,
    "KELP": 50,
    "SQUID_INK": 50,
}


class FillModelProtocol(Protocol):
    def on_timestep(
        self,
        orders: dict[str, list[Order]],
        order_depths: dict[str, OrderDepth],
        market_trades: dict[str, list[Trade]],
        position: dict[str, int],
        limits: dict[str, int],
    ) -> tuple[list[Fill], dict[str, int]]: ...


def get_fill_model(name: str) -> FillModelProtocol:
    n = name.lower()
    if n in ("accel", "accelerated"):
        return AcceleratedFill()
    if n in ("intercept",):
        return InterceptFill()
    raise ValueError(f"unknown fill model: {name!r}")


# ---------------------------------------------------------------------------
# Position-limit rule toggle
# ---------------------------------------------------------------------------

def _apply_limit_rule(
    orders: dict[str, list[Order]],
    position: dict[str, int],
    limits: dict[str, int],
    rule: str,
) -> dict[str, list[Order]]:
    """Apply either 'cancel_all' or 'keep_one_side' pre-filtering.

    This runs BEFORE the fill model. The fill model's internal _check_limits
    also runs, but since we've pre-filtered, it's a no-op (orders we kept
    are already within limits per the same rule the fill model uses).
    """
    if rule == "cancel_all":
        return _cancel_all_limits(orders, position, limits)
    if rule == "keep_one_side":
        return _check_limits(orders, position, limits)
    raise ValueError(f"unknown position_limit_rule: {rule!r}")


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------

def replay_portal_run(
    run: PortalRun,
    fill_model_name: str = "intercept",
    position_limit_rule: str = "keep_one_side",
    limits: dict[str, int] | None = None,
    state_mode: str = "oracle",
) -> ReplayResult:
    """Replay a portal run through the chosen fill model + limit rule.

    state_mode:
      - "oracle": position reset to portal's position_before at each tick
                  (each tick's Tier 1/2 is independent; diagnostic mode).
      - "accumulate": our own fills feed back into next tick's position
                      (cumulative drift; answers "does our engine reproduce
                      the entire run end-to-end").
    """
    if state_mode not in ("oracle", "accumulate"):
        raise ValueError(f"unknown state_mode: {state_mode!r}")
    limit_map = dict(DEFAULT_LIMITS)
    if limits:
        limit_map.update(limits)
    fill_model = get_fill_model(fill_model_name)

    start = time.perf_counter()

    # Running state
    position: dict[str, int] = {p: 0 for p in run.products}
    cash: dict[str, float] = {p: 0.0 for p in run.products}
    # Ground-truth cash accumulated from portal's own SUBMISSION fills
    # (this is the authoritative cash; gt_pnl uses a portal-internal mark
    # formula that isn't simply cash + pos*mid).
    gt_cash: dict[str, float] = {p: 0.0 for p in run.products}
    diffs: list[TickDiff] = []

    for tick in run.ticks:
        # In oracle mode, reset replay position to portal's pre-tick state.
        # In accumulate mode, rely on the carry-over from the last tick.
        if state_mode == "oracle":
            position = {p: tick.position_before.get(p, 0) for p in run.products}
        # Pre-filter using chosen rule, then call fill model (its internal
        # limit-check will no-op because the remaining orders are compliant).
        filtered = _apply_limit_rule(
            tick.submitted_orders, position, limit_map, position_limit_rule,
        )
        fills, new_position = fill_model.on_timestep(
            filtered, tick.book, tick.market_trades, position, limit_map,
        )
        # Per-tick cash delta from this tick's fills
        tick_cash_delta: dict[str, float] = {}
        for f in fills:
            signed = -f.price * f.quantity if f.side == "BUY" else f.price * f.quantity
            cash[f.symbol] = cash.get(f.symbol, 0.0) + signed
            tick_cash_delta[f.symbol] = tick_cash_delta.get(f.symbol, 0.0) + signed

        # Produce one diff record per product present this tick
        products_seen = sorted(
            set(tick.book.keys())
            | set(tick.gt_mid.keys())
            | set(tick.submitted_orders.keys())
        )
        # Index ground-truth fills by product
        gt_by_prod: dict[str, list[Trade]] = {}
        for t in tick.gt_fills:
            gt_by_prod.setdefault(t.symbol, []).append(t)
        replay_by_prod: dict[str, list[Fill]] = {}
        for f in fills:
            replay_by_prod.setdefault(f.symbol, []).append(f)

        gt_position = _apply_gt_fills(tick.position_before, tick.gt_fills)
        # Per-tick GT cash delta from SUBMISSION fills this tick
        gt_cash_delta: dict[str, float] = {}
        for t in tick.gt_fills:
            side_sign = -1 if t.buyer == "SUBMISSION" else 1  # BUY spends, SELL earns
            signed = side_sign * t.price * t.quantity
            gt_cash[t.symbol] = gt_cash.get(t.symbol, 0.0) + signed
            gt_cash_delta[t.symbol] = gt_cash_delta.get(t.symbol, 0.0) + signed

        for product in products_seen:
            replay_fills = [_fill_tuple(f) for f in replay_by_prod.get(product, [])]
            gt_fills = [_trade_tuple(t) for t in gt_by_prod.get(product, [])]
            fill_symdiff = _symdiff(replay_fills, gt_fills)

            rp_pos = new_position.get(product, position.get(product, 0))
            gt_pos = gt_position.get(product, tick.position_before.get(product, 0))

            rp_cash = cash.get(product, 0.0)
            cur_gt_cash = gt_cash.get(product, 0.0)
            gt_mid = tick.gt_mid.get(product)
            gt_pnl = tick.gt_pnl.get(product)

            rp_mid = portal_mid(tick.book.get(product))
            rp_pnl = rp_cash + (rp_pos * rp_mid if rp_mid is not None else 0.0)

            # Per-tick cash delta (integer-exact — all prices and qtys are ints)
            rp_delta = tick_cash_delta.get(product, 0.0)
            gt_delta = gt_cash_delta.get(product, 0.0)

            tier1 = _multiset_equal(replay_fills, gt_fills)
            tier2 = rp_pos == gt_pos
            tier3 = int(round(rp_delta)) == int(round(gt_delta))
            tier4 = _mid_equals_gt(rp_mid, gt_mid)
            tier5 = _floats_equal(rp_pnl, gt_pnl, eps=1e-6)

            first_fail = next(
                (i for i, ok in enumerate([tier1, tier2, tier3, tier4, tier5], start=1) if not ok),
                None,
            )

            diffs.append(TickDiff(
                timestamp=tick.timestamp,
                product=product,
                replay_fills=replay_fills,
                gt_fills=gt_fills,
                fill_symdiff=fill_symdiff,
                replay_position=rp_pos,
                gt_position=gt_pos,
                replay_cash=rp_cash,
                gt_cash=cur_gt_cash,
                replay_mid=rp_mid,
                gt_mid=gt_mid,
                replay_pnl=rp_pnl,
                gt_pnl=gt_pnl,
                tier1=tier1, tier2=tier2, tier3=tier3, tier4=tier4, tier5=tier5,
                first_fail_tier=first_fail,
            ))

        position = new_position

    wall = time.perf_counter() - start
    meta = RunMetadata(
        submission_id=run.submission_id,
        fill_model=fill_model_name,
        position_limit_rule=position_limit_rule,
        parsed_ticks=len(run.ticks),
        wall_seconds=wall,
        state_mode=state_mode,
    )
    # Final PnL using last-tick gt_mid for reference
    final_gt_pnl: dict[str, float] = {}
    final_pnl: dict[str, float] = {}
    if run.ticks:
        last = run.ticks[-1]
        for p in run.products:
            gt_mid = last.gt_mid.get(p)
            gt_pnl = last.gt_pnl.get(p)
            if gt_pnl is not None and not _isnan(gt_pnl):
                final_gt_pnl[p] = gt_pnl
            rp_mid = portal_mid(last.book.get(p))
            pos = position.get(p, 0)
            rp_cash = cash.get(p, 0.0)
            final_pnl[p] = rp_cash + (pos * rp_mid if rp_mid is not None else 0.0)
    return ReplayResult(
        meta=meta,
        diffs=diffs,
        final_position=dict(position),
        final_cash=dict(cash),
        final_pnl=final_pnl,
        final_gt_pnl=final_gt_pnl,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fill_tuple(f: Fill) -> dict:
    return {"price": int(f.price), "side": f.side, "qty": int(f.quantity)}


def _trade_tuple(t: Trade) -> dict:
    side = "BUY" if t.buyer == "SUBMISSION" else "SELL"
    return {"price": int(t.price), "side": side, "qty": int(t.quantity)}


def _multiset_equal(a: list[dict], b: list[dict]) -> bool:
    return _canon(a) == _canon(b)


def _canon(fills: list[dict]) -> list[tuple]:
    return sorted((f["price"], f["side"], f["qty"]) for f in fills)


def _symdiff(a: list[dict], b: list[dict]) -> list[dict]:
    """Symmetric difference as a stable list. Tags source as 'replay_only' / 'gt_only'."""
    ca = sorted((f["price"], f["side"], f["qty"]) for f in a)
    cb = sorted((f["price"], f["side"], f["qty"]) for f in b)
    out: list[dict] = []
    # Consume pairwise
    i = j = 0
    while i < len(ca) and j < len(cb):
        if ca[i] == cb[j]:
            i += 1; j += 1
        elif ca[i] < cb[j]:
            out.append({"price": ca[i][0], "side": ca[i][1], "qty": ca[i][2], "src": "replay_only"})
            i += 1
        else:
            out.append({"price": cb[j][0], "side": cb[j][1], "qty": cb[j][2], "src": "gt_only"})
            j += 1
    out.extend({"price": p, "side": s, "qty": q, "src": "replay_only"} for (p, s, q) in ca[i:])
    out.extend({"price": p, "side": s, "qty": q, "src": "gt_only"} for (p, s, q) in cb[j:])
    return out


def _apply_gt_fills(pre: dict[str, int], fills: list[Trade]) -> dict[str, int]:
    out = dict(pre)
    for t in fills:
        sign = 1 if t.buyer == "SUBMISSION" else -1
        out[t.symbol] = out.get(t.symbol, 0) + sign * t.quantity
    return out


def _floats_equal(a, b, eps: float) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if _isnan(a) or _isnan(b):
        # NaN means GT missing (empty mid row) — treat as not-checkable, pass by default
        return True
    return abs(float(a) - float(b)) <= eps


def _mid_equals_gt(rp_mid, gt_mid, eps: float = 1e-9) -> bool:
    """Mid-rule Tier-4 comparison. Portal serializes empty-book mid as 0.0;
    our `portal_mid` returns None. Treat that specific pair as a match."""
    if rp_mid is None and gt_mid == 0.0:
        return True
    return _floats_equal(rp_mid, gt_mid, eps=eps)


def _isnan(x) -> bool:
    try:
        return x != x
    except Exception:
        return False
