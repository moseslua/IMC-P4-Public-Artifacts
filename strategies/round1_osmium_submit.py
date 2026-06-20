"""ASH_COATED_OSMIUM — Algo A: anchor-locked penny-improve + MA(1) tilt.

NOTE: Superseded by `strategies/round1_combined_submit.py`, which trades
OSMIUM + PEPPER in one portal upload with failure isolation and an optional
L1 directional layer. Kept here as an emergency single-product fallback.


Strategy (see plan at ~/.claude/plans/starting-with-algo-a-zesty-turtle.md):

1. FV = 10_000 + clip(THETA_MA1 * (prev_mid - mid_t), ±TILT_CAP_TICKS)
2. TAKE any ask ≤ FV - EDGE_MIN_TAKE; any bid ≥ FV + EDGE_MIN_TAKE.
3. MAKE inside the wall: bid = best_bid+1, ask = best_ask-1, subject to
   a reservation-price skew = FV - SKEW_INTENSITY * (pos/MAX_INV) * half_spread.
4. FORCE_FLATTEN in the last 5% of the day: IOC against opposite L1.

All parameters below were derived by the archived OSMIUM
parameter-derivation workflow (see
strategies/archive/round-1/osmium_params.json) under stability gates
on the three Round-1 days. MAX_INV is intentionally excluded from derivation — it is an
emergent backtest knob swept separately (see
reports/round-1/osmium-max-inv-sweep.md when generated).

Upload directly to the IMC Prosperity portal.
"""

from __future__ import annotations

import json
from typing import Any

try:  # Portal runtime
    from datamodel import (  # type: ignore[import-not-found]
        Listing,
        Observation,
        Order,
        OrderDepth,
        ProsperityEncoder,
        Symbol,
        Trade,
        TradingState,
    )
except ImportError:  # Local backtester / tests
    from src.core.models import (  # type: ignore[import-not-found]
        Listing,
        Observation,
        Order,
        OrderDepth,
        Trade,
        TradingState,
    )
    Symbol = str  # type: ignore[misc,assignment]
    from json import JSONEncoder

    class ProsperityEncoder(JSONEncoder):  # type: ignore[no-redef]
        def default(self, o: Any) -> Any:
            try:
                return o.__dict__
            except AttributeError:
                return str(o)


PRODUCT = "ASH_COATED_OSMIUM"

# ---------------------------------------------------------------------------
# Data-derived constants. DO NOT edit by hand — re-run
# the archived OSMIUM parameter-derivation workflow and copy from its output.
# Derivation input: data/raw/round-1/prices_round_1_day_{-2,-1,0}.csv
# Stability gates passed for all values below (see osmium_params.json).
# ---------------------------------------------------------------------------
FV_ANCHOR = 10_000
THETA_MA1 = 0.4944       # mean |AC(1)| of Δmid across days -2,-1,0
TILT_CAP_TICKS = 1       # VR(2) ≈ 0.5 → 1-step half-life; don't over-tilt
EDGE_MIN_TAKE = 2        # ceil(|AC1| · σ(Δmid) · 1.645) — 95% one-tail
SKEW_INTENSITY = 0.5056  # (1 − |AC1|); half-spread multiplier
ORDER_SIZE = 8           # ceil(avg_qty + σ_qty) of bot trades; ≤ L1 wall (14)
POSITION_LIMIT = 80      # src/backtester/engine.py:40
FORCE_FLATTEN_START = 950_000   # last 5% of day; end-σ ≤ 1.1× baseline

# ADAPTIVE-WIDENING trigger (formerly named "degraded mode"). When the slow
# EWMA of mid drifts more than ANCHOR_DRIFT_MAX ticks from the known anchor
# for DEGRADE_TICKS consecutive steps, we switch from penny-improve to
# join-at-BBO: wider quotes, fewer fills, better average price on each fill.
#
# Value choice: **empirically** swept at {3, 5, 8, 12, 16} with MAX_INV=70
# fixed (scripts/sweep_osmium_drift_threshold.py). PnL is monotonically
# decreasing in the threshold (3:$50,437 → 16:$49,331). The tight threshold
# correctly identifies intraday regime shifts (e.g., mid anchored at 10008
# in the back half of day 0) and responds by widening quotes — an
# ADAPTIVE-WIDENING mechanism, NOT a structural-break fallback. Keep 3.
ANCHOR_DRIFT_MAX = 3
DAY_LENGTH_TS = 1_000_000

# Working inventory cap. = POSITION_LIMIT to maximize throughput. Portal-safe
# because the TAKE and MAKE phases share a monotonically-decrementing
# `remaining_buy = MAX_INV − position` counter, so the cumulative quantity
# of emitted buy orders can never exceed `MAX_INV − position`. Verified by
# `test_cumulative_buy_respects_capacity` and the assertion guards in run().
# Re-confirmed on the 3-day sweep (scripts/sweep_osmium_max_inv.py): argmax
# at 80 with plateau guard passing.
MAX_INV = POSITION_LIMIT  # = 80

DEGRADE_TICKS = 50               # consecutive ticks over threshold
EWMA_ALPHA = 0.01                # must match the archived derivation constants
SPREAD_COLLAPSE = 4              # best_ask − best_bid
SPREAD_COLLAPSE_TICKS = 5
VG_TICKS = 10                    # log FV vs mid for first N ticks


# ---------------------------------------------------------------------------
# Canonical IMC Logger (verbatim from strategies/round1_pepper_submit.py).
# ---------------------------------------------------------------------------


class Logger:
    def __init__(self) -> None:
        self.logs = ""
        self.max_log_length = 3750

    def print(self, *objects: Any, sep: str = " ", end: str = "\n") -> None:
        self.logs += sep.join(map(str, objects)) + end

    def flush(
        self,
        state: TradingState,
        orders: dict[Symbol, list[Order]],
        conversions: int,
        trader_data: str,
    ) -> None:
        base_length = len(
            self.to_json(
                [
                    self.compress_state(state, ""),
                    self.compress_orders(orders),
                    conversions,
                    "",
                    "",
                ]
            )
        )
        max_item_length = (self.max_log_length - base_length) // 3

        print(
            self.to_json(
                [
                    self.compress_state(state, self.truncate(state.traderData, max_item_length)),
                    self.compress_orders(orders),
                    conversions,
                    self.truncate(trader_data, max_item_length),
                    self.truncate(self.logs, max_item_length),
                ]
            )
        )

        self.logs = ""

    def compress_state(self, state: TradingState, trader_data: str) -> list[Any]:
        return [
            state.timestamp,
            trader_data,
            self.compress_listings(state.listings),
            self.compress_order_depths(state.order_depths),
            self.compress_trades(state.own_trades),
            self.compress_trades(state.market_trades),
            state.position,
            self.compress_observations(state.observations),
        ]

    def compress_listings(self, listings: dict[Symbol, Listing]) -> list[list[Any]]:
        return [[lst.symbol, lst.product, lst.denomination] for lst in listings.values()]

    def compress_order_depths(
        self, order_depths: dict[Symbol, OrderDepth]
    ) -> dict[Symbol, list[Any]]:
        return {
            symbol: [od.buy_orders, od.sell_orders]
            for symbol, od in order_depths.items()
        }

    def compress_trades(self, trades: dict[Symbol, list[Trade]]) -> list[list[Any]]:
        compressed: list[list[Any]] = []
        for arr in trades.values():
            for t in arr:
                compressed.append([t.symbol, t.price, t.quantity, t.buyer, t.seller, t.timestamp])
        return compressed

    def compress_observations(self, obs: Observation) -> list[Any]:
        conv: dict[str, list[float]] = {}
        conv_obs = getattr(obs, "conversionObservations", {}) or {}
        for product, o in conv_obs.items():
            conv[product] = [
                getattr(o, "bidPrice", None),
                getattr(o, "askPrice", None),
                getattr(o, "transportFees", None),
                getattr(o, "exportTariff", None),
                getattr(o, "importTariff", None),
                getattr(o, "sugarPrice", None),
                getattr(o, "sunlightIndex", None),
            ]
        plain = getattr(obs, "plainValueObservations", {}) or {}
        return [plain, conv]

    def compress_orders(self, orders: dict[Symbol, list[Order]]) -> list[list[Any]]:
        compressed: list[list[Any]] = []
        for arr in orders.values():
            for o in arr:
                compressed.append([o.symbol, o.price, o.quantity])
        return compressed

    def to_json(self, value: Any) -> str:
        return json.dumps(value, cls=ProsperityEncoder, separators=(",", ":"))

    def truncate(self, value: str, max_length: int) -> str:
        if len(value) <= max_length:
            return value
        return value[: max_length - 3] + "..."


logger = Logger()


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


def _best_bid_ask(depth: OrderDepth) -> tuple[int | None, int | None]:
    bid = max(depth.buy_orders.keys()) if depth.buy_orders else None
    ask = min(depth.sell_orders.keys()) if depth.sell_orders else None
    return bid, ask


def _clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _compute_fv(mid_t: float, prev_mid: float | None) -> float:
    """Anchor + MA(1) tilt, capped at TILT_CAP_TICKS."""
    if prev_mid is None:
        return float(FV_ANCHOR)
    tilt = THETA_MA1 * (prev_mid - mid_t)
    tilt = _clip(tilt, -TILT_CAP_TICKS, TILT_CAP_TICKS)
    return FV_ANCHOR + tilt


# ---------------------------------------------------------------------------
# Trader.
# ---------------------------------------------------------------------------


class Trader:
    def run(self, state: TradingState) -> tuple[dict[Symbol, list[Order]], int, str]:
        orders: dict[Symbol, list[Order]] = {}
        td_state = self._load_state(state.traderData)

        if PRODUCT not in state.order_depths:
            trader_data_out = self._dump_state(td_state)
            logger.flush(state, orders, 0, trader_data_out)
            return orders, 0, trader_data_out

        depth = state.order_depths[PRODUCT]
        best_bid, best_ask = _best_bid_ask(depth)
        if best_bid is None or best_ask is None or best_bid >= best_ask:
            trader_data_out = self._dump_state(td_state)
            orders[PRODUCT] = []
            logger.flush(state, orders, 0, trader_data_out)
            return orders, 0, trader_data_out

        mid_t = (best_bid + best_ask) / 2.0
        prev_mid = td_state.get("prev_mid")
        fv = _compute_fv(mid_t, prev_mid)

        # Risk fallbacks: track EWMA of mid and spread-collapse counter.
        ewma_mid = td_state.get("ewma_mid")
        ewma_mid = mid_t if ewma_mid is None else (1 - EWMA_ALPHA) * ewma_mid + EWMA_ALPHA * mid_t
        degraded_ticks = td_state.get("degraded_ticks", 0)
        if abs(ewma_mid - FV_ANCHOR) > ANCHOR_DRIFT_MAX:
            degraded_ticks += 1
        else:
            degraded_ticks = 0
        anchor_degraded = degraded_ticks >= DEGRADE_TICKS

        spread = best_ask - best_bid
        collapse_ticks = td_state.get("collapse_ticks", 0)
        collapse_ticks = collapse_ticks + 1 if spread <= SPREAD_COLLAPSE else 0
        spread_collapsed = collapse_ticks >= SPREAD_COLLAPSE_TICKS

        # First-VG_TICKS logging (helps portal-dashboard triage).
        vg_count = td_state.get("vg_count", 0)
        if vg_count < VG_TICKS:
            logger.print(
                f"[osmium.vg] ts={state.timestamp} mid={mid_t:.1f} fv={fv:.2f} "
                f"ewma={ewma_mid:.2f} spread={spread}"
            )
            td_state["vg_count"] = vg_count + 1

        if anchor_degraded and td_state.get("degraded_mode") is not True:
            logger.print(
                f"[osmium.adapt] ewma drift {ewma_mid - FV_ANCHOR:+.2f} — "
                "widening quotes (join BBO, halt TAKE)"
            )
            td_state["degraded_mode"] = True
        if spread_collapsed and td_state.get("spread_collapse_mode") is not True:
            logger.print(
                f"[osmium.WARN] spread collapsed to {spread} — disabling MAKE"
            )
            td_state["spread_collapse_mode"] = True

        position = int(state.position.get(PRODUCT, 0))
        in_flatten = state.timestamp >= FORCE_FLATTEN_START

        product_orders = self._build_orders(
            depth=depth,
            position=position,
            fv=fv,
            best_bid=best_bid,
            best_ask=best_ask,
            in_flatten=in_flatten,
            anchor_degraded=anchor_degraded,
            spread_collapsed=spread_collapsed,
        )

        # Position-limit guards (matches pepper_submit pattern).
        net_buy = sum(o.quantity for o in product_orders if o.quantity > 0)
        net_sell = sum(-o.quantity for o in product_orders if o.quantity < 0)
        assert position + net_buy <= POSITION_LIMIT, (
            f"buy guard: pos={position} net_buy={net_buy}"
        )
        assert position - net_sell >= -POSITION_LIMIT, (
            f"sell guard: pos={position} net_sell={net_sell}"
        )

        orders[PRODUCT] = product_orders
        td_state["prev_mid"] = mid_t
        td_state["ewma_mid"] = ewma_mid
        td_state["degraded_ticks"] = degraded_ticks
        td_state["collapse_ticks"] = collapse_ticks
        trader_data_out = self._dump_state(td_state)
        logger.flush(state, orders, 0, trader_data_out)
        return orders, 0, trader_data_out

    # --- Order construction: TAKE → MAKE → FLATTEN ---

    def _build_orders(
        self,
        *,
        depth: OrderDepth,
        position: int,
        fv: float,
        best_bid: int,
        best_ask: int,
        in_flatten: bool,
        anchor_degraded: bool,
        spread_collapsed: bool,
    ) -> list[Order]:
        out: list[Order] = []
        remaining_buy = MAX_INV - position
        remaining_sell = MAX_INV + position
        half_spread = max((best_ask - best_bid) / 2.0, 1.0)

        # In flatten mode: IOC against opposite L1 until pos → 0, skip MAKE.
        if in_flatten and position != 0:
            if position > 0:
                available = int(depth.buy_orders.get(best_bid, 0))
                qty = min(available, position)
                if qty > 0:
                    out.append(Order(PRODUCT, best_bid, -qty))
            else:  # position < 0
                available = abs(int(depth.sell_orders.get(best_ask, 0)))
                qty = min(available, -position)
                if qty > 0:
                    out.append(Order(PRODUCT, best_ask, qty))
            return out
        if in_flatten and position == 0:
            return out  # already flat — quiet for the rest of the day

        # Phase 1: TAKE (skip if anchor is in degraded mode).
        if not anchor_degraded:
            buy_threshold = fv - EDGE_MIN_TAKE
            for ask_px in sorted(depth.sell_orders.keys()):
                if remaining_buy <= 0 or ask_px > buy_threshold:
                    break
                available = abs(int(depth.sell_orders[ask_px]))
                qty = min(available, remaining_buy, ORDER_SIZE)
                if qty > 0:
                    out.append(Order(PRODUCT, int(ask_px), qty))
                    remaining_buy -= qty

            sell_threshold = fv + EDGE_MIN_TAKE
            for bid_px in sorted(depth.buy_orders.keys(), reverse=True):
                if remaining_sell <= 0 or bid_px < sell_threshold:
                    break
                available = int(depth.buy_orders[bid_px])
                qty = min(available, remaining_sell, ORDER_SIZE)
                if qty > 0:
                    out.append(Order(PRODUCT, int(bid_px), -qty))
                    remaining_sell -= qty

        # Phase 2: MAKE with inventory skew — penny-improve inside the wall.
        # Skip if spread has collapsed (no edge left in making).
        if not spread_collapsed:
            inv_ratio = position / MAX_INV if MAX_INV > 0 else 0.0
            reservation = fv - SKEW_INTENSITY * inv_ratio * half_spread

            # Degraded mode: join BBO instead of penny-improve.
            inside_bid = best_bid if anchor_degraded else best_bid + 1
            inside_ask = best_ask if anchor_degraded else best_ask - 1

            # Respect the wall: never quote through the other side.
            if inside_bid >= best_ask:
                inside_bid = best_ask - 1
            if inside_ask <= best_bid:
                inside_ask = best_bid + 1

            if position < MAX_INV and remaining_buy > 0 and inside_bid < reservation:
                # Never buy above FV_ANCHOR when degraded.
                if not anchor_degraded or inside_bid <= FV_ANCHOR:
                    qty = min(ORDER_SIZE, remaining_buy, MAX_INV - position)
                    if qty > 0:
                        out.append(Order(PRODUCT, int(inside_bid), qty))
                        remaining_buy -= qty

            if position > -MAX_INV and remaining_sell > 0 and inside_ask > reservation:
                if not anchor_degraded or inside_ask >= FV_ANCHOR:
                    qty = min(ORDER_SIZE, remaining_sell, MAX_INV + position)
                    if qty > 0:
                        out.append(Order(PRODUCT, int(inside_ask), -qty))
                        remaining_sell -= qty

        return out

    # --- State persistence via traderData JSON ---

    @staticmethod
    def _load_state(td: str) -> dict[str, Any]:
        if not td:
            return {}
        try:
            loaded = json.loads(td)
            return loaded if isinstance(loaded, dict) else {}
        except (ValueError, TypeError):
            return {}

    @staticmethod
    def _dump_state(st: dict[str, Any]) -> str:
        return json.dumps(st, separators=(",", ":"))
