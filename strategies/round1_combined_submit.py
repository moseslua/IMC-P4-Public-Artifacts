"""Round-1 combined submission — trades OSMIUM + PEPPER in one Trader.

OSMIUM handler : Algo A (anchor-locked penny-improve + MA(1) tilt) with an
                 optional L1 asymmetric MAKE layer gated by TILT_SIGN_GATE.
                 Data-derived constants frozen by the archived OSMIUM
                 parameter-derivation workflow.

PEPPER handler : V3-symmetric drift MM (wider-band variant, MIN_INV = 65).
                 FV model is the linear ramp
                     FV(d, ts) = 10_000 + 1000·(day_offset + ts / 1_000_000)
                 Ported verbatim from `strategies/round1_pepper_submit_wider.py`.

Failure isolation: each handler runs inside its own try/except. A crash in
OSMIUM cannot prevent PEPPER from emitting orders on the same tick, and vice
versa. Errors are logged with `[osmium.ERROR]` / `[pepper.ERROR]` prefixes.

Variant-generated sibling files live in `strategies/generated/` and differ
ONLY in the constants between the VARIANT CONSTANTS sentinels below; see
`scripts/gen_submission_variants.py`.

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


ASH = "ASH_COATED_OSMIUM"
IPR = "INTARIAN_PEPPER_ROOT"


# --- VARIANT CONSTANTS BEGIN ---
# Knobs below are variant-substitutable. The generator
# `scripts/gen_submission_variants.py` reads this block, substitutes per-variant
# overrides, and writes `strategies/generated/combined_<variant>.py`. Do NOT
# edit generated files — edit this template and regenerate.

# OSMIUM — data-derived statistical parameters
ASH_FV_ANCHOR = 10_000
ASH_THETA_MA1 = 0.4944
ASH_TILT_CAP_TICKS = 1
ASH_EDGE_MIN_TAKE = 2
ASH_SKEW_INTENSITY = 0.5056
ASH_ORDER_SIZE = 8
ASH_POSITION_LIMIT = 80
ASH_FORCE_FLATTEN_START = 950_000
ASH_ANCHOR_DRIFT_MAX = 3
ASH_MAX_INV = 80
ASH_DEGRADE_TICKS = 50
ASH_EWMA_ALPHA = 0.01
ASH_SPREAD_COLLAPSE = 4
ASH_SPREAD_COLLAPSE_TICKS = 5
ASH_VG_TICKS = 10
# OSMIUM — inventory-conditional EDGE scaling (R2 lift; portal A/B tested)
# "none"   = shipped behaviour (constant ASH_EDGE_MIN_TAKE)
# "linear" = edge = ASH_EDGE_MIN_TAKE * max(0, 1 - |position|/ASH_MAX_INV)
ASH_INVENTORY_EDGE_SCALING = "none"

# OSMIUM — analytically-optimal maker geometry (Ahuja-Papanicolaou-Ren-Yang 2017)
# "penny_improve"   = shipped behaviour (best_bid + 1 / best_ask - 1 around mid)
# "anchor_constant" = quote at ASH_FV_ANCHOR ± ASH_OPTIMAL_HALF_SPREAD (OU-optimal)
ASH_MAKER_MODE = "penny_improve"
ASH_OPTIMAL_HALF_SPREAD = 2  # log(1 + 1/κ) in ticks — matches ASH_EDGE_MIN_TAKE

# OSMIUM — narrowing-event reservation tilt (R2 analyzer; book-event-signals-r3 supersedes)
# False = no tilt; True = detect depth_narrowing in-handler, shift reservation down after event
ASH_NARROWING_TILT_ENABLED = False
ASH_NARROWING_TILT_MAGNITUDE = 1.0       # ticks of reservation shift at event time
ASH_NARROWING_TILT_DECAY_TICKS = 5       # linear decay over N ticks (1 tick = 100 ts)
ASH_NARROWING_MIN_DELTA = 1              # strict inequality in best-px move > N ticks
ASH_NARROWING_SIDE_SPECIFIC = False      # True: bid-narrow tilts DOWN, ask-narrow tilts UP (per r2-hidden-pattern-validation T4)
ASH_NARROWING_MAG_THRESHOLD = 1          # event must have |mag| >= this to fire tilt (1 = no gating)

# OSMIUM — OBI (orderbook-imbalance) reservation tilt (r2-v3-signal-composition)
# off by default; set ASH_OBI_TILT_ENABLED=True to add weighted-OBI shift to MAKE reservation.
# Re-activation governed by change `osmium-event-tilt-integration` — subsumes the
# atlas's `signed_ofi_z` class as a continuous form.
ASH_OBI_TILT_ENABLED = False
ASH_OBI_TILT_SCALE = 3.0                 # tilt = SCALE · weighted_OBI, clipped
ASH_OBI_TILT_CAP_TICKS = 2               # max absolute tilt magnitude
ASH_OBI_WEIGHT_L1 = 1.0                  # L1 volume weight in numerator & denominator
ASH_OBI_WEIGHT_L2 = 0.5
ASH_OBI_WEIGHT_L3 = 0.25

# OSMIUM — daily-extreme reservation tilt (osmium-event-tilt-integration).
# Fires on market trades at/below running-min mid (buy, +1) or at/above running-max mid (sell, -1).
# P3-Olivia analogue — atlas observed +0.596σ mean edge at h=100, 6/6 days sign-agree.
ASH_DAILY_EXTREME_TILT_ENABLED = False
ASH_DAILY_EXTREME_TILT_MAGNITUDE = 1.0   # ticks of reservation shift at event time
ASH_DAILY_EXTREME_TILT_DECAY_TICKS = 100 # linear decay over N ticks (1 tick = 100 ts)
ASH_DAILY_EXTREME_TILT_CAP_TICKS = 1.5   # per-signal cap before total-tilt clip
ASH_DAILY_EXTREME_SIDE_SPECIFIC = True   # True = buy side and sell side fire independently

# OSMIUM — level-sweep reservation tilt (osmium-event-tilt-integration).
# Fires when a market trade's quantity equals the prior-tick BBO size at the aggressed side.
# Atlas observed +0.872σ effect at h=100 with 90% hit rate (rare: ~1 event/day).
ASH_LEVEL_SWEEP_TILT_ENABLED = False
ASH_LEVEL_SWEEP_TILT_MAGNITUDE = 1.0
ASH_LEVEL_SWEEP_TILT_DECAY_TICKS = 100
ASH_LEVEL_SWEEP_TILT_CAP_TICKS = 1.5

# OSMIUM — asymmetric-make on DE events (osmium-r2-hidden-pattern-hunt).
# On DE_BUY (new-extremum filter): widen ask by +WIDTH ticks (refuse to sell normally).
# On DE_SELL (new-extremum filter): widen bid-side by -WIDTH ticks (refuse to buy normally).
# Builds inventory on the signal rather than shifting reservation; decays linearly over TTL.
ASH_ASYMMAKE_ENABLED = False
ASH_ASYMMAKE_WIDTH = 3                   # ticks of quote-distance widening
ASH_ASYMMAKE_DECAY_TICKS = 100           # linear decay over N ticks
ASH_ASYMMAKE_CAP_TICKS = 5               # hard cap on width after decay
ASH_ASYMMAKE_NEW_EXTREMUM_ONLY = True    # True = only fire on strictly-new running min/max
ASH_ASYMMAKE_SIDES = "both"              # "both" | "buy_only" | "sell_only"

# OSMIUM — hybrid anchor mode (r2-v3 deferred candidate; M7_clamp3 winner of T1 sweep)
# "static":  FV = ASH_FV_ANCHOR (+ MA(1) tilt)  — shipped behaviour
# "hybrid":  FV = ASH_FV_ANCHOR + clip(ewma_mid − anchor, ±clamp) (+ MA(1) tilt)
ASH_ANCHOR_MODE = "static"
ASH_ANCHOR_EWMA_ALPHA = 0.01
ASH_ANCHOR_CLAMP_TICKS = 3

# OSMIUM — L1 directional layer (empirical; portal A/B tested)
L1_ASYM_MAKE = False
TILT_SIGN_GATE = 0.5

# PEPPER — V3-symmetric drift MM with time-dependent MIN_INV
# min_inv_t = max(IPR_MIN_INV_FLOOR, round(IPR_MAX_INV - IPR_DECAY_K * t / DAY_LENGTH_TS))
# Flat mode (IPR_DECAY_K = 0) pins min_inv at IPR_MIN_INV_FLOOR all day.
# Dynamic mode lets the band widen over the day as remaining drift carry shrinks.
IPR_POSITION_LIMIT = 80
IPR_MAX_INV = 80
IPR_MIN_INV_FLOOR = 70        # historical portal peak (was IPR_MIN_INV=65; see docs)
IPR_DECAY_K = 0               # 0 = flat mode; 30 = linear 80 → 50 over the day
IPR_UNWIND_TS_FRACTION = 0.95
IPR_NO_UNWIND = False          # True = skip unwind, trust IMC end-of-day MtM
IPR_MIN_EDGE = 1
IPR_QUOTE_SIZE = 10
IPR_RAMP_WINDOW_TS = 5000
IPR_RAMP_SLACK = 8
IPR_VG_TICKS = 10
IPR_VG_DELTA_WARN = 20.0

# PEPPER — OBI reservation tilt (r2-v3 sweep variant H; tested local-only, ship-gated)
IPR_OBI_TILT_ENABLED = False
IPR_OBI_TILT_SCALE = 3.0
IPR_OBI_TILT_CAP_TICKS = 2
IPR_OBI_WEIGHT_L1 = 1.0
IPR_OBI_WEIGHT_L2 = 0.5
IPR_OBI_WEIGHT_L3 = 0.25

# PEPPER — circuit breaker (off by default; see docs for derivation)
IPR_CIRCUIT_BREAKER = False
IPR_BREAKER_THRESHOLD = 22.5  # = 3× max(|mid − linear_FV|) across training days (= 3×7.50); see reports/round-1/pepper-informed-trader-scan.md
IPR_BREAKER_EWMA_ALPHA = 0.01
IPR_BREAKER_HOLD_TICKS = 50

DAY_LENGTH_TS = 1_000_000

# OPTIONS — R3 IV-scalping scaffold (inert until OPTION_SYMBOLS is non-empty)
# Populate OPTION_SYMBOLS + OPTION_UNDERLYING after R3 data drops; until then
# the handler returns immediately and leaves no trace.
OPTION_SYMBOLS: tuple[str, ...] = ()
OPTION_UNDERLYING: str = ""
OPTION_POSITION_LIMIT = 200
OPTION_EXPIRY_DAY = 7               # days from session start to expiry
DAYS_PER_YEAR = 250                 # convention from FH reference
IV_SCALPING_THR_OPEN = 3.0          # z-score to open
IV_SCALPING_THR_CLOSE = 1.0         # z-score to close
DEV_EMA_WINDOW = 200                # ticks for EMA of deviation
DEV_WARMUP_TICKS = 500              # no trades before this tick count
MIN_ABS_DEV_FLOOR = 0.5             # prevents division-by-zero in z-score
SMILE_MIN_R2 = 0.5                  # degrade handler if fit R² drops below this

# OSMIUM — trade-flow signal (r2-moses-edge-validation §1)
# When enabled, adds a weighted imbalance of the last LOOKBACK market_trades
# to the OSMIUM reservation price. FILTER_BOTH_NAMED toggles whether
# bot-to-bot trades (both buyer and seller populated) are signed by price-
# vs-mid heuristic (True) or zeroed out (False, Moses verbatim).
ASH_TRADE_FLOW_ENABLED = False
ASH_TRADE_FLOW_LOOKBACK = 15
ASH_TRADE_FLOW_WEIGHT = 0.12
ASH_TRADE_FLOW_CAP_TICKS = 2.0
ASH_TRADE_FLOW_FILTER_BOTH_NAMED = False

# OSMIUM — zero-edge cap-relief TAKE at FV (r2-moses-edge-validation §1b)
# Fires before standard TAKE when |position| ≥ THRESHOLD, crossing any
# counterparty line within EDGE_FLOOR ticks of the configured FV anchor.
# ANCHOR ∈ {"ma1_fv", "static_anchor", "hybrid_fv"}.
ASH_CAP_RELIEF_ENABLED = False
ASH_CAP_RELIEF_THRESHOLD = 72
ASH_CAP_RELIEF_SIZE = 8
ASH_CAP_RELIEF_EDGE_FLOOR = 0
ASH_CAP_RELIEF_ANCHOR = "ma1_fv"

IPR_CAP_RELIEF_ENABLED = False
IPR_CAP_RELIEF_THRESHOLD = 72
IPR_CAP_RELIEF_SIZE = 8
IPR_CAP_RELIEF_EDGE_FLOOR = 0

# Directional inventory block — post-filter that removes orders which would
# increase |position| when |position| ≥ THRESHOLD. Closes the linear-edge-
# scaling loophole that permits near-FV adverse adds at high inventory.
# Cap-relief exits (always reduce |pos|) pass through by construction.
ASH_DIRECTIONAL_BLOCK_ENABLED = False
ASH_DIRECTIONAL_BLOCK_THRESHOLD = 72
IPR_DIRECTIONAL_BLOCK_ENABLED = False
IPR_DIRECTIONAL_BLOCK_THRESHOLD = 72
# --- VARIANT CONSTANTS END ---


# ---------------------------------------------------------------------------
# Canonical IMC Logger — verbatim from `strategies/round1_pepper_submit.py`.
# Required by the portal and jmerle's visualizer.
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
# Shared helpers
# ---------------------------------------------------------------------------


def _best_bid_ask(depth: OrderDepth) -> tuple[int | None, int | None]:
    bid = max(depth.buy_orders.keys()) if depth.buy_orders else None
    ask = min(depth.sell_orders.keys()) if depth.sell_orders else None
    return bid, ask


def _clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _session_reset_if_needed(state_block: dict[str, Any], timestamp: int) -> dict[str, Any]:
    """Detect a new-session (new day) boundary and wipe stale per-day state.

    The IMC portal starts each day at ts=0. If `state.traderData` is somehow
    carried across days (or a crash restart), the stored `last_timestamp`
    will be >= the current timestamp and we SHOULD NOT reuse cached values
    like PEPPER's `day_offset`, OSMIUM's `degraded_mode`, or EWMA seeds —
    they would all be calibrated to the previous day's mid / FV / regime.

    Returns a fresh empty dict on detected session reset, preserving only
    `last_timestamp`. Otherwise returns the input unchanged.
    """
    last = state_block.get("last_timestamp")
    if last is not None and timestamp <= int(last):
        return {}
    return state_block


# ---------------------------------------------------------------------------
# OSMIUM — FV computation & handler
# ---------------------------------------------------------------------------


def _osmium_effective_anchor(ewma_mid: float | None) -> float:
    """Compute the effective anchor used by FV.

    "static" mode: returns ASH_FV_ANCHOR (shipped behaviour).
    "hybrid" mode: ASH_FV_ANCHOR + clip(ewma_mid − anchor, ±CLAMP_TICKS).
    """
    if ASH_ANCHOR_MODE != "hybrid" or ewma_mid is None:
        return float(ASH_FV_ANCHOR)
    drift = float(ewma_mid) - float(ASH_FV_ANCHOR)
    clamp = float(ASH_ANCHOR_CLAMP_TICKS)
    drift = _clip(drift, -clamp, clamp)
    return float(ASH_FV_ANCHOR) + drift


def _osmium_compute_fv(mid_t: float, prev_mid: float | None,
                       ewma_mid: float | None = None) -> float:
    """Effective anchor + MA(1) tilt, capped at ASH_TILT_CAP_TICKS.

    When ASH_ANCHOR_MODE == "static", ewma_mid is ignored and behaviour is
    byte-identical to the shipped formula.
    """
    effective_anchor = _osmium_effective_anchor(ewma_mid)
    if prev_mid is None:
        return effective_anchor
    tilt = ASH_THETA_MA1 * (prev_mid - mid_t)
    tilt = _clip(tilt, -ASH_TILT_CAP_TICKS, ASH_TILT_CAP_TICKS)
    return effective_anchor + tilt


def _osmium_detect_narrowing_event(
    depth: OrderDepth,
    best_bid: int,
    best_ask: int,
    prev_best_bid: int | None,
    prev_best_ask: int | None,
) -> dict[str, Any] | None:
    """Detect narrowing and return side + magnitude, or None if no event.

    Returns {"side": "bid"|"ask", "magnitude": int} on event, else None.
    Bid narrowing takes priority if both sides qualify (rare).
    """
    if prev_best_bid is not None and best_bid - prev_best_bid > ASH_NARROWING_MIN_DELTA:
        if prev_best_bid in depth.buy_orders:
            return {"side": "bid", "magnitude": int(best_bid - prev_best_bid)}
    if prev_best_ask is not None and prev_best_ask - best_ask > ASH_NARROWING_MIN_DELTA:
        if prev_best_ask in depth.sell_orders:
            return {"side": "ask", "magnitude": int(prev_best_ask - best_ask)}
    return None


def _osmium_detect_narrowing(
    depth: OrderDepth,
    best_bid: int,
    best_ask: int,
    prev_best_bid: int | None,
    prev_best_ask: int | None,
) -> bool:
    """Legacy boolean wrapper for backward compatibility (used by tests)."""
    return _osmium_detect_narrowing_event(
        depth, best_bid, best_ask, prev_best_bid, prev_best_ask,
    ) is not None


def _compute_weighted_obi(
    depth: OrderDepth,
    w1: float,
    w2: float,
    w3: float,
) -> float:
    """Distance-weighted orderbook imbalance from up to 3 levels each side.

    Returns value in [-1, +1]. +1 = bid-heavy (predicts UP), -1 = ask-heavy.
    """
    # Sort descending bids (highest first) and ascending asks (lowest first).
    bids = sorted(depth.buy_orders.items(), key=lambda kv: -kv[0])[:3]
    asks = sorted(((p, abs(v)) for p, v in depth.sell_orders.items()), key=lambda kv: kv[0])[:3]
    weights = (w1, w2, w3)
    num = 0.0
    den = 0.0
    for i in range(3):
        bv = float(bids[i][1]) if i < len(bids) else 0.0
        av = float(asks[i][1]) if i < len(asks) else 0.0
        w = weights[i]
        num += w * (bv - av)
        den += w * (bv + av)
    return num / den if den > 0 else 0.0


def _osmium_compute_obi_tilt(depth: OrderDepth) -> float:
    """Weighted OBI tilt in ticks, gated by ASH_OBI_TILT_ENABLED.

    Sign: positive OBI (bid-heavy) → positive tilt (reservation UP).
    """
    if not ASH_OBI_TILT_ENABLED:
        return 0.0
    obi = _compute_weighted_obi(
        depth, ASH_OBI_WEIGHT_L1, ASH_OBI_WEIGHT_L2, ASH_OBI_WEIGHT_L3,
    )
    cap = float(ASH_OBI_TILT_CAP_TICKS)
    return _clip(ASH_OBI_TILT_SCALE * obi, -cap, cap)


def _osmium_compute_narrowing_tilt(osmium_state: dict[str, Any]) -> float:
    """Reservation shift from decaying narrowing-event state.

    Legacy mode (ASH_NARROWING_SIDE_SPECIFIC=False): always negative, matches
    shipped behaviour.
    Side-specific mode: bid-narrow → negative (expect price DOWN), ask-narrow
    → positive (expect price UP).
    """
    if not ASH_NARROWING_TILT_ENABLED:
        return 0.0
    remaining = int(osmium_state.get("tilt_ticks_remaining", 0))
    if remaining <= 0 or ASH_NARROWING_TILT_DECAY_TICKS <= 0:
        return 0.0
    # Cap magnitude to avoid crossing the bid/ask in anchor_constant mode.
    mag_cap = max(0.0, ASH_OPTIMAL_HALF_SPREAD - 1)
    magnitude = min(ASH_NARROWING_TILT_MAGNITUDE, mag_cap)
    # Sign convention — see T4 histograms.
    if ASH_NARROWING_SIDE_SPECIFIC:
        side = osmium_state.get("tilt_side", "bid")
        sign = -1.0 if side == "bid" else +1.0
    else:
        sign = -1.0   # shipped symmetric-down behaviour
    return sign * magnitude * (remaining / ASH_NARROWING_TILT_DECAY_TICKS)


def _osmium_update_daily_extremes(
    osmium_state: dict[str, Any], mid_t: float | None
) -> tuple[float | None, float | None]:
    """Update running_min/max_mid in place; return (running_min, running_max) post-update."""
    if mid_t is None:
        return (
            osmium_state.get("running_min_mid"),
            osmium_state.get("running_max_mid"),
        )
    prev_min = osmium_state.get("running_min_mid")
    prev_max = osmium_state.get("running_max_mid")
    new_min = mid_t if prev_min is None else min(float(prev_min), float(mid_t))
    new_max = mid_t if prev_max is None else max(float(prev_max), float(mid_t))
    osmium_state["running_min_mid"] = new_min
    osmium_state["running_max_mid"] = new_max
    return new_min, new_max


def _osmium_detect_daily_extreme_event(
    market_trades: list[Trade] | None,
    running_min: float | None,
    running_max: float | None,
) -> dict[str, Any] | None:
    """Fire when any market trade price <= running_min (buy) or >= running_max (sell)."""
    if not market_trades:
        return None
    hit_buy = False
    hit_sell = False
    for t in market_trades:
        px = float(t.price)
        if running_min is not None and px <= running_min + 1e-9:
            hit_buy = True
        if running_max is not None and px >= running_max - 1e-9:
            hit_sell = True
    if hit_buy and hit_sell:
        # Both directions fired this tick — buy takes priority (P3 Olivia was stronger buy-side).
        return {"side": "buy", "magnitude": 1}
    if hit_buy:
        return {"side": "buy", "magnitude": 1}
    if hit_sell:
        return {"side": "sell", "magnitude": 1}
    return None


def _osmium_compute_daily_extreme_tilt(osmium_state: dict[str, Any]) -> float:
    """Reservation shift from decaying daily-extreme-event state."""
    if not ASH_DAILY_EXTREME_TILT_ENABLED:
        return 0.0
    remaining = int(osmium_state.get("daily_extreme_ttl", 0))
    if remaining <= 0 or ASH_DAILY_EXTREME_TILT_DECAY_TICKS <= 0:
        return 0.0
    mag_cap = max(0.0, ASH_OPTIMAL_HALF_SPREAD - 1)
    magnitude = min(
        float(ASH_DAILY_EXTREME_TILT_MAGNITUDE),
        float(ASH_DAILY_EXTREME_TILT_CAP_TICKS),
        mag_cap,
    )
    side = osmium_state.get("daily_extreme_sign", "buy")
    sign = +1.0 if side == "buy" else -1.0
    return sign * magnitude * (remaining / ASH_DAILY_EXTREME_TILT_DECAY_TICKS)


def _osmium_detect_level_sweep_event(
    market_trades: list[Trade] | None,
    prev_best_bid: int | None,
    prev_best_bid_size: int | None,
    prev_best_ask: int | None,
    prev_best_ask_size: int | None,
) -> dict[str, Any] | None:
    """Fire when a market trade qty matches the prior-tick BBO size at aggressed side."""
    if not market_trades:
        return None
    for t in market_trades:
        px = int(t.price) if float(t.price).is_integer() else float(t.price)
        qty = int(t.quantity)
        if qty <= 0:
            continue
        if (prev_best_ask is not None and prev_best_ask_size is not None
                and prev_best_ask_size > 0 and abs(float(px) - float(prev_best_ask)) < 1e-9
                and qty == prev_best_ask_size):
            return {"side": "buy", "swept_qty": qty}
        if (prev_best_bid is not None and prev_best_bid_size is not None
                and prev_best_bid_size > 0 and abs(float(px) - float(prev_best_bid)) < 1e-9
                and qty == prev_best_bid_size):
            return {"side": "sell", "swept_qty": qty}
    return None


def _osmium_compute_level_sweep_tilt(osmium_state: dict[str, Any]) -> float:
    """Reservation shift from decaying level-sweep-event state."""
    if not ASH_LEVEL_SWEEP_TILT_ENABLED:
        return 0.0
    remaining = int(osmium_state.get("level_sweep_ttl", 0))
    if remaining <= 0 or ASH_LEVEL_SWEEP_TILT_DECAY_TICKS <= 0:
        return 0.0
    mag_cap = max(0.0, ASH_OPTIMAL_HALF_SPREAD - 1)
    magnitude = min(
        float(ASH_LEVEL_SWEEP_TILT_MAGNITUDE),
        float(ASH_LEVEL_SWEEP_TILT_CAP_TICKS),
        mag_cap,
    )
    side = osmium_state.get("level_sweep_sign", "buy")
    sign = +1.0 if side == "buy" else -1.0
    return sign * magnitude * (remaining / ASH_LEVEL_SWEEP_TILT_DECAY_TICKS)


def _osmium_compute_asymmetric_make_delta(
    osmium_state: dict[str, Any],
) -> tuple[int, int]:
    """Return (bid_delta_ticks, ask_delta_ticks) from active asymmake state.

    On DE_BUY: keep bid, widen ask by +decayed_width (refuse normal sells).
    On DE_SELL: widen bid-side by -decayed_width, keep ask (refuse normal buys).
    """
    if not ASH_ASYMMAKE_ENABLED:
        return 0, 0
    remaining = int(osmium_state.get("asymmake_ttl", 0))
    if remaining <= 0 or ASH_ASYMMAKE_DECAY_TICKS <= 0:
        return 0, 0
    width = min(float(ASH_ASYMMAKE_WIDTH), float(ASH_ASYMMAKE_CAP_TICKS))
    decayed = width * (remaining / ASH_ASYMMAKE_DECAY_TICKS)
    # Round to integer ticks — quotes are integers.
    decayed_int = int(round(decayed))
    if decayed_int <= 0:
        return 0, 0
    side = osmium_state.get("asymmake_sign", "buy")
    if side == "buy":
        return 0, +decayed_int  # widen ask
    return -decayed_int, 0      # widen bid-side (pull bid down)


def _ash_compute_trade_flow_imbalance(
    market_trades: list[Trade] | None,
    lookback: int,
    filter_both_named: bool,
    recent_mid: float | None,
) -> float:
    """Return signed-flow imbalance in [-1, +1] over the last `lookback` trades.

    r2-moses-edge-validation §1.3. Buy-initiated flow (buyer-only named) → +qty;
    seller-initiated (seller-only named) → -qty; both-named bot-to-bot trades
    are zeroed when `filter_both_named=False` (Moses verbatim) or signed by
    price-vs-mid heuristic when `filter_both_named=True` (fixed-filter variant).
    Crash-isolated — a bad trade contributes signed_qty=0 rather than raising.
    """
    if not market_trades or lookback <= 0:
        return 0.0
    recent = market_trades[-lookback:]
    total_abs = 0.0
    net_signed = 0.0
    for t in recent:
        try:
            qty_raw = getattr(t, "quantity", None)
            if qty_raw is None:
                continue
            qty = abs(int(qty_raw))
            if qty <= 0:
                continue
            buyer = (getattr(t, "buyer", None) or "").strip()
            seller = (getattr(t, "seller", None) or "").strip()
            if buyer and not seller:
                signed = qty
            elif seller and not buyer:
                signed = -qty
            elif buyer and seller and filter_both_named:
                # Fixed-filter B1 heuristic: sign by trade price vs recent mid.
                if recent_mid is None:
                    signed = 0
                else:
                    price = float(getattr(t, "price", recent_mid))
                    if price > recent_mid + 0.5:
                        signed = qty
                    elif price < recent_mid - 0.5:
                        signed = -qty
                    else:
                        signed = 0
            else:
                signed = 0
            total_abs += qty
            net_signed += signed
        except Exception:  # noqa: BLE001 — per-trade resilience
            continue
    if total_abs <= 0:
        return 0.0
    return net_signed / total_abs


def _ash_apply_directional_block(
    orders: list[Order],
    position: int,
    threshold: int,
) -> list[Order]:
    """Post-filter: remove orders that would increase |position| at or above threshold.

    r2-moses-edge-validation §1b.5a. Preserves cap-relief exits by construction
    (they always reduce |position|). Leaves the list unchanged if disabled or
    |position| is below threshold.
    """
    if abs(position) < threshold:
        return orders
    out: list[Order] = []
    for o in orders:
        qty = int(o.quantity)
        # Skip orders that grow |position|:
        #   long at threshold → filter out BUYs
        #   short at threshold → filter out SELLs
        if position >= threshold and qty > 0:
            continue
        if position <= -threshold and qty < 0:
            continue
        out.append(o)
    return out


def _trade_osmium(
    depth: OrderDepth,
    position: int,
    timestamp: int,
    state_block: dict[str, Any],
    market_trades: list[Trade] | None = None,
) -> tuple[list[Order], dict[str, Any]]:
    """OSMIUM handler. Raises on genuine state violations; caller wraps in try/except."""
    osmium_state = _session_reset_if_needed(state_block, timestamp)
    best_bid, best_ask = _best_bid_ask(depth)
    if best_bid is None or best_ask is None or best_bid >= best_ask:
        osmium_state["last_timestamp"] = int(timestamp)
        return [], osmium_state

    mid_t = (best_bid + best_ask) / 2.0
    prev_mid = osmium_state.get("prev_mid")

    # EWMA-driven adaptive-widening trigger (shipped α).
    ewma_mid = osmium_state.get("ewma_mid")
    ewma_mid = mid_t if ewma_mid is None else (1 - ASH_EWMA_ALPHA) * ewma_mid + ASH_EWMA_ALPHA * mid_t

    # Hybrid-anchor EWMA: may use a different α than the degraded-mode EWMA.
    # When α values match (default 0.01), this collapses to the same series.
    anchor_ewma_mid = osmium_state.get("anchor_ewma_mid")
    if anchor_ewma_mid is None:
        anchor_ewma_mid = mid_t
    else:
        anchor_ewma_mid = (
            (1 - ASH_ANCHOR_EWMA_ALPHA) * anchor_ewma_mid
            + ASH_ANCHOR_EWMA_ALPHA * mid_t
        )

    # FV uses the anchor_ewma only when hybrid mode is active (see
    # `_osmium_effective_anchor`); in static mode, the ewma argument is ignored.
    fv = _osmium_compute_fv(mid_t, prev_mid, anchor_ewma_mid)
    degraded_ticks = osmium_state.get("degraded_ticks", 0)
    if abs(ewma_mid - ASH_FV_ANCHOR) > ASH_ANCHOR_DRIFT_MAX:
        degraded_ticks += 1
    else:
        degraded_ticks = 0
    anchor_degraded = degraded_ticks >= ASH_DEGRADE_TICKS

    spread = best_ask - best_bid
    collapse_ticks = osmium_state.get("collapse_ticks", 0)
    collapse_ticks = collapse_ticks + 1 if spread <= ASH_SPREAD_COLLAPSE else 0
    spread_collapsed = collapse_ticks >= ASH_SPREAD_COLLAPSE_TICKS

    vg_count = osmium_state.get("vg_count", 0)
    if vg_count < ASH_VG_TICKS:
        logger.print(
            f"[osmium.vg] ts={timestamp} mid={mid_t:.1f} fv={fv:.2f} "
            f"ewma={ewma_mid:.2f} spread={spread}"
        )
        osmium_state["vg_count"] = vg_count + 1

    if anchor_degraded and osmium_state.get("degraded_mode") is not True:
        logger.print(
            f"[osmium.adapt] ewma drift {ewma_mid - ASH_FV_ANCHOR:+.2f} — "
            "widening quotes (join BBO, halt TAKE)"
        )
        osmium_state["degraded_mode"] = True
    if spread_collapsed and osmium_state.get("spread_collapse_mode") is not True:
        logger.print(f"[osmium.WARN] spread collapsed to {spread} — disabling MAKE")
        osmium_state["spread_collapse_mode"] = True

    # tilt is also used for L1 asymmetric MAKE decision (expose as local).
    tilt = 0.0 if prev_mid is None else _clip(
        ASH_THETA_MA1 * (prev_mid - mid_t), -ASH_TILT_CAP_TICKS, ASH_TILT_CAP_TICKS
    )

    # Narrowing-event detection + decaying tilt (event-gated short-term alpha).
    prev_bb = osmium_state.get("prev_best_bid")
    prev_ba = osmium_state.get("prev_best_ask")
    prev_bb_sz = osmium_state.get("prev_best_bid_size")
    prev_ba_sz = osmium_state.get("prev_best_ask_size")
    tilt_ticks_remaining = int(osmium_state.get("tilt_ticks_remaining", 0))
    tilt_side = osmium_state.get("tilt_side", "bid")  # default for legacy state
    if ASH_NARROWING_TILT_ENABLED:
        ev = _osmium_detect_narrowing_event(depth, best_bid, best_ask, prev_bb, prev_ba)
        if ev is not None and abs(ev["magnitude"]) >= ASH_NARROWING_MAG_THRESHOLD:
            tilt_ticks_remaining = ASH_NARROWING_TILT_DECAY_TICKS
            tilt_side = ev["side"]
            logger.print(
                f"[osmium.narrow] ts={timestamp} side={ev['side']} mag={ev['magnitude']} tilt reset"
            )
        elif tilt_ticks_remaining > 0:
            tilt_ticks_remaining -= 1
    else:
        tilt_ticks_remaining = 0
    osmium_state["tilt_ticks_remaining"] = tilt_ticks_remaining
    osmium_state["tilt_side"] = tilt_side
    narrowing_tilt = _osmium_compute_narrowing_tilt(osmium_state)
    obi_tilt = _osmium_compute_obi_tilt(depth)

    # Daily-extreme event detection + decaying tilt (osmium-event-tilt-integration).
    prev_running_min = osmium_state.get("running_min_mid")  # pre-update value
    prev_running_max = osmium_state.get("running_max_mid")
    running_min, running_max = _osmium_update_daily_extremes(osmium_state, mid_t)
    de_ttl = int(osmium_state.get("daily_extreme_ttl", 0))
    de_sign = osmium_state.get("daily_extreme_sign", "buy")
    if ASH_DAILY_EXTREME_TILT_ENABLED:
        de_ev = _osmium_detect_daily_extreme_event(market_trades, running_min, running_max)
        if de_ev is not None:
            de_ttl = ASH_DAILY_EXTREME_TILT_DECAY_TICKS
            de_sign = de_ev["side"]
        elif de_ttl > 0:
            de_ttl -= 1
    else:
        de_ttl = 0
    osmium_state["daily_extreme_ttl"] = de_ttl
    osmium_state["daily_extreme_sign"] = de_sign
    daily_extreme_tilt = _osmium_compute_daily_extreme_tilt(osmium_state)

    # Asymmetric-make event (osmium-r2-hidden-pattern-hunt) — independent of reservation tilt.
    # Uses the same DE event detector, optionally filtered to NEW-extremum-only.
    asymmake_ttl = int(osmium_state.get("asymmake_ttl", 0))
    asymmake_sign = osmium_state.get("asymmake_sign", "buy")
    if ASH_ASYMMAKE_ENABLED:
        am_ev = _osmium_detect_daily_extreme_event(market_trades, running_min, running_max)
        if am_ev is not None and ASH_ASYMMAKE_NEW_EXTREMUM_ONLY:
            # Keep only strictly-new extremum events.
            if am_ev["side"] == "buy":
                is_new = prev_running_min is None or (running_min is not None and running_min < prev_running_min - 1e-9)
            else:
                is_new = prev_running_max is None or (running_max is not None and running_max > prev_running_max + 1e-9)
            if not is_new:
                am_ev = None
        # Side filter — atlas showed DE_SELL is much weaker than DE_BUY.
        if am_ev is not None:
            if ASH_ASYMMAKE_SIDES == "buy_only" and am_ev["side"] != "buy":
                am_ev = None
            elif ASH_ASYMMAKE_SIDES == "sell_only" and am_ev["side"] != "sell":
                am_ev = None
        if am_ev is not None:
            asymmake_ttl = ASH_ASYMMAKE_DECAY_TICKS
            asymmake_sign = am_ev["side"]
        elif asymmake_ttl > 0:
            asymmake_ttl -= 1
    else:
        asymmake_ttl = 0
    osmium_state["asymmake_ttl"] = asymmake_ttl
    osmium_state["asymmake_sign"] = asymmake_sign
    asymmake_bid_delta, asymmake_ask_delta = _osmium_compute_asymmetric_make_delta(osmium_state)

    # Level-sweep event detection + decaying tilt (osmium-event-tilt-integration).
    ls_ttl = int(osmium_state.get("level_sweep_ttl", 0))
    ls_sign = osmium_state.get("level_sweep_sign", "buy")
    if ASH_LEVEL_SWEEP_TILT_ENABLED:
        ls_ev = _osmium_detect_level_sweep_event(
            market_trades, prev_bb, prev_bb_sz, prev_ba, prev_ba_sz,
        )
        if ls_ev is not None:
            ls_ttl = ASH_LEVEL_SWEEP_TILT_DECAY_TICKS
            ls_sign = ls_ev["side"]
        elif ls_ttl > 0:
            ls_ttl -= 1
    else:
        ls_ttl = 0
    osmium_state["level_sweep_ttl"] = ls_ttl
    osmium_state["level_sweep_sign"] = ls_sign
    level_sweep_tilt = _osmium_compute_level_sweep_tilt(osmium_state)

    # Additive composition: all three event tilts sum into the narrowing_tilt
    # slot passed to _osmium_build_orders (per osmium-event-tilt-integration design).
    event_tilt_total = narrowing_tilt + daily_extreme_tilt + level_sweep_tilt

    # Trade-flow tilt — additive reservation bias from market_trades (r2-moses-edge-validation §1.4).
    trade_flow_tilt = 0.0
    if ASH_TRADE_FLOW_ENABLED:
        try:
            tf_imbalance = _ash_compute_trade_flow_imbalance(
                market_trades,
                ASH_TRADE_FLOW_LOOKBACK,
                ASH_TRADE_FLOW_FILTER_BOTH_NAMED,
                mid_t,
            )
            trade_flow_tilt = _clip(
                ASH_TRADE_FLOW_WEIGHT * tf_imbalance,
                -ASH_TRADE_FLOW_CAP_TICKS,
                ASH_TRADE_FLOW_CAP_TICKS,
            )
        except Exception as exc:  # noqa: BLE001 — never break the handler
            logger.print(f"[osmium.trade_flow.ERROR] {type(exc).__name__}: {exc}")
            trade_flow_tilt = 0.0

    in_flatten = timestamp >= ASH_FORCE_FLATTEN_START

    orders = _osmium_build_orders(
        depth=depth,
        position=position,
        fv=fv,
        tilt=tilt,
        narrowing_tilt=event_tilt_total,
        obi_tilt=obi_tilt,
        trade_flow_tilt=trade_flow_tilt,
        best_bid=best_bid,
        best_ask=best_ask,
        in_flatten=in_flatten,
        anchor_degraded=anchor_degraded,
        spread_collapsed=spread_collapsed,
        asymmake_bid_delta=asymmake_bid_delta,
        asymmake_ask_delta=asymmake_ask_delta,
    )

    # Directional block post-filter (r2-moses-edge-validation §1b.5a).
    if ASH_DIRECTIONAL_BLOCK_ENABLED:
        try:
            orders = _ash_apply_directional_block(orders, position, ASH_DIRECTIONAL_BLOCK_THRESHOLD)
        except Exception as exc:  # noqa: BLE001
            logger.print(f"[osmium.block.ERROR] {type(exc).__name__}: {exc}")

    # Position-limit guards (raise if violated — outer try/except catches).
    net_buy = sum(o.quantity for o in orders if o.quantity > 0)
    net_sell = sum(-o.quantity for o in orders if o.quantity < 0)
    if position + net_buy > ASH_POSITION_LIMIT:
        raise RuntimeError(
            f"osmium buy guard: pos={position} net_buy={net_buy} > {ASH_POSITION_LIMIT}"
        )
    if position - net_sell < -ASH_POSITION_LIMIT:
        raise RuntimeError(
            f"osmium sell guard: pos={position} net_sell={net_sell} < -{ASH_POSITION_LIMIT}"
        )

    osmium_state["prev_mid"] = mid_t
    osmium_state["ewma_mid"] = ewma_mid
    osmium_state["anchor_ewma_mid"] = anchor_ewma_mid
    osmium_state["degraded_ticks"] = degraded_ticks
    osmium_state["collapse_ticks"] = collapse_ticks
    osmium_state["prev_best_bid"] = int(best_bid)
    osmium_state["prev_best_ask"] = int(best_ask)
    # Persist BBO sizes for next tick's level-sweep detection.
    osmium_state["prev_best_bid_size"] = int(depth.buy_orders.get(best_bid, 0))
    osmium_state["prev_best_ask_size"] = int(abs(depth.sell_orders.get(best_ask, 0)))
    osmium_state["last_timestamp"] = int(timestamp)
    return orders, osmium_state


def _osmium_effective_edge(position: int) -> float:
    """Inventory-conditional TAKE edge. See `ASH_INVENTORY_EDGE_SCALING` doc."""
    mode = ASH_INVENTORY_EDGE_SCALING
    if mode == "linear" and ASH_MAX_INV > 0:
        return ASH_EDGE_MIN_TAKE * max(0.0, 1.0 - abs(position) / ASH_MAX_INV)
    return float(ASH_EDGE_MIN_TAKE)


def _osmium_build_orders(
    *,
    depth: OrderDepth,
    position: int,
    fv: float,
    tilt: float,
    best_bid: int,
    best_ask: int,
    in_flatten: bool,
    anchor_degraded: bool,
    spread_collapsed: bool,
    narrowing_tilt: float = 0.0,
    obi_tilt: float = 0.0,
    trade_flow_tilt: float = 0.0,
    asymmake_bid_delta: int = 0,
    asymmake_ask_delta: int = 0,
) -> list[Order]:
    out: list[Order] = []
    remaining_buy = ASH_MAX_INV - position
    remaining_sell = ASH_MAX_INV + position
    half_spread = max((best_ask - best_bid) / 2.0, 1.0)

    # Flatten mode: IOC against opposite L1 until pos → 0.
    if in_flatten and position != 0:
        if position > 0:
            available = int(depth.buy_orders.get(best_bid, 0))
            qty = min(available, position)
            if qty > 0:
                out.append(Order(ASH, best_bid, -qty))
        else:
            available = abs(int(depth.sell_orders.get(best_ask, 0)))
            qty = min(available, -position)
            if qty > 0:
                out.append(Order(ASH, best_ask, qty))
        return out
    if in_flatten and position == 0:
        return out

    # Phase 1: TAKE (skip under anchor-degraded adaptive widening).
    if not anchor_degraded:
        eff_edge = _osmium_effective_edge(position)
        buy_threshold = fv - eff_edge
        for ask_px in sorted(depth.sell_orders.keys()):
            if remaining_buy <= 0 or ask_px > buy_threshold:
                break
            available = abs(int(depth.sell_orders[ask_px]))
            qty = min(available, remaining_buy, ASH_ORDER_SIZE)
            if qty > 0:
                out.append(Order(ASH, int(ask_px), qty))
                remaining_buy -= qty

        sell_threshold = fv + eff_edge
        for bid_px in sorted(depth.buy_orders.keys(), reverse=True):
            if remaining_sell <= 0 or bid_px < sell_threshold:
                break
            available = int(depth.buy_orders[bid_px])
            qty = min(available, remaining_sell, ASH_ORDER_SIZE)
            if qty > 0:
                out.append(Order(ASH, int(bid_px), -qty))
                remaining_sell -= qty

    # Phase 2: MAKE with optional L1 asymmetric side bias.
    if not spread_collapsed:
        inv_ratio = position / ASH_MAX_INV if ASH_MAX_INV > 0 else 0.0
        reservation = (
            fv
            - ASH_SKEW_INTENSITY * inv_ratio * half_spread
            + narrowing_tilt
            + obi_tilt
            + trade_flow_tilt
        )

        # Default (symmetric) placement — geometry depends on ASH_MAKER_MODE.
        if anchor_degraded:
            # Degraded mode always overrides; placement joins BBO regardless of mode.
            inside_bid = best_bid
            inside_ask = best_ask
        elif ASH_MAKER_MODE == "anchor_constant":
            # Ahuja-optimal: constant ± half-spread around the anchor, with
            # inventory skew + narrowing + OBI tilts moving the center.
            center = (
                ASH_FV_ANCHOR
                - ASH_SKEW_INTENSITY * inv_ratio * ASH_OPTIMAL_HALF_SPREAD
                + narrowing_tilt
                + obi_tilt
            )
            inside_bid = int(round(center - ASH_OPTIMAL_HALF_SPREAD))
            inside_ask = int(round(center + ASH_OPTIMAL_HALF_SPREAD))
            # Wall-clamp: never cross the observed book. If optimal quote is
            # tighter than the wall, fall back to penny-improve on that side
            # (the Ahuja quote is BEHIND the wall → we'd get no fill).
            if inside_bid >= best_ask:
                inside_bid = best_ask - 1
            if inside_ask <= best_bid:
                inside_ask = best_bid + 1
        else:
            # "penny_improve" (default, shipped behaviour).
            inside_bid = best_bid + 1
            inside_ask = best_ask - 1

        # L1 directional layer: tilt-gated asymmetric placement (penny_improve only).
        if (
            L1_ASYM_MAKE
            and not anchor_degraded
            and ASH_MAKER_MODE != "anchor_constant"
            and abs(tilt) >= TILT_SIGN_GATE
        ):
            if tilt >= TILT_SIGN_GATE:
                # Expect UP move → tight bid (catch the dip), join ask.
                inside_bid = best_bid + 1
                inside_ask = best_ask
            else:
                # Expect DOWN move → join bid, tight ask.
                inside_bid = best_bid
                inside_ask = best_ask - 1

            # Safety clamp: asymmetric join must not cross.
            if inside_bid >= inside_ask:
                # Fall back to symmetric placement; if still unsafe, skip MAKE.
                inside_bid = best_bid + 1
                inside_ask = best_ask - 1

        # Asymmetric-make deltas (osmium-r2-hidden-pattern-hunt).
        # On DE_BUY (buy-signal): ask_delta > 0 widens ask outward; bid untouched.
        # On DE_SELL: bid_delta < 0 pulls bid inward (lower), ask untouched.
        inside_bid = int(inside_bid) + int(asymmake_bid_delta)
        inside_ask = int(inside_ask) + int(asymmake_ask_delta)

        # Respect the wall in any mode.
        if inside_bid >= best_ask:
            inside_bid = best_ask - 1
        if inside_ask <= best_bid:
            inside_ask = best_bid + 1

        if position < ASH_MAX_INV and remaining_buy > 0 and inside_bid < reservation:
            if not anchor_degraded or inside_bid <= ASH_FV_ANCHOR:
                qty = min(ASH_ORDER_SIZE, remaining_buy, ASH_MAX_INV - position)
                if qty > 0:
                    out.append(Order(ASH, int(inside_bid), qty))
                    remaining_buy -= qty

        if position > -ASH_MAX_INV and remaining_sell > 0 and inside_ask > reservation:
            if not anchor_degraded or inside_ask >= ASH_FV_ANCHOR:
                qty = min(ASH_ORDER_SIZE, remaining_sell, ASH_MAX_INV + position)
                if qty > 0:
                    out.append(Order(ASH, int(inside_ask), -qty))
                    remaining_sell -= qty

    return out


# ---------------------------------------------------------------------------
# PEPPER — FV computation & handler
# ---------------------------------------------------------------------------


def _pepper_fair_value(day_offset: int, ts: int) -> float:
    """Linear ramp. Kept identical to `round1_pepper_submit_wider.py:fair_value`."""
    return 10000.0 + 1000.0 * (day_offset + ts / DAY_LENGTH_TS)


def _pepper_infer_day_offset(observed_mid: float) -> int:
    return int(round((observed_mid - 10000.0) / 1000.0))


def _pepper_min_inv_t(timestamp: int) -> int:
    """Time-decaying operational floor for the PEPPER band.

    Rationale: the value of holding 1 extra unit from t to end-of-day is
    $1000 · (1 - t/1M). Early in the day drift carry dominates (high floor
    → hold long); late in the day MM throughput per unit-of-buffer exceeds
    marginal drift (lower floor → wider band).

    Semantics: IPR_DECAY_K is the "extra headroom above FLOOR at t=0",
    capped at (IPR_MAX_INV - IPR_MIN_INV_FLOOR). Linearly decays to 0 by
    t = DAY_LENGTH_TS. IPR_DECAY_K = 0 ⇒ flat at FLOOR all day.
    """
    if IPR_DECAY_K <= 0:
        return IPR_MIN_INV_FLOOR
    peak_headroom = min(IPR_DECAY_K, IPR_MAX_INV - IPR_MIN_INV_FLOOR)
    extra = peak_headroom * max(0.0, 1.0 - timestamp / DAY_LENGTH_TS)
    return max(IPR_MIN_INV_FLOOR, min(IPR_MAX_INV, round(IPR_MIN_INV_FLOOR + extra)))


def _trade_pepper(
    depth: OrderDepth,
    position: int,
    timestamp: int,
    state_block: dict[str, Any],
    market_trades: list[Trade] | None = None,  # noqa: ARG001 — PEPPER currently ignores; reserved for R3
) -> tuple[list[Order], dict[str, Any]]:
    pepper_state = _session_reset_if_needed(state_block, timestamp)
    best_bid, best_ask = _best_bid_ask(depth)
    if best_bid is None or best_ask is None:
        pepper_state["last_timestamp"] = int(timestamp)
        return [], pepper_state

    observed_mid = (best_bid + best_ask) / 2.0

    day_offset = pepper_state.get("day_offset")
    if day_offset is None:
        day_offset = _pepper_infer_day_offset(observed_mid)
        pepper_state["day_offset"] = day_offset
        logger.print(
            f"[pepper] inferred day_offset={day_offset} "
            f"from mid={observed_mid:.1f} ts={timestamp}"
        )

    fv = _pepper_fair_value(day_offset, timestamp)

    vg_count = pepper_state.get("vg_count", 0)
    if vg_count < IPR_VG_TICKS:
        delta = observed_mid - fv
        logger.print(
            f"[pepper.vg] ts={timestamp} mid={observed_mid:.1f} "
            f"fv={fv:.1f} delta={delta:+.1f}"
        )
        if abs(delta) > IPR_VG_DELTA_WARN:
            logger.print(
                f"[pepper.vg.WARN] |delta|={abs(delta):.1f} > {IPR_VG_DELTA_WARN} — "
                "FV model may be wrong; consider manual fallback."
            )
        pepper_state["vg_count"] = vg_count + 1

    # When IPR_NO_UNWIND flag is True, trust IMC's end-of-day MtM-at-mid rule
    # and never force-flatten. Saves the ~$4K/day drift we were giving up plus
    # closes the asymmetric-over-sell bug in the Phase 3 NEUTRALIZE branch.
    in_unwind = (
        False
        if IPR_NO_UNWIND
        else (timestamp / DAY_LENGTH_TS) > IPR_UNWIND_TS_FRACTION
    )

    # Circuit breaker — track EWMA of |mid - linear_FV|; on sustained breach,
    # halt TAKE and widen MAKE. Telemetry runs even when disabled.
    prev_ewma = pepper_state.get("ewma_fv_dev")
    abs_dev = abs(observed_mid - fv)
    ewma_fv_dev = abs_dev if prev_ewma is None else (
        (1 - IPR_BREAKER_EWMA_ALPHA) * float(prev_ewma) + IPR_BREAKER_EWMA_ALPHA * abs_dev
    )
    breaker_ticks = int(pepper_state.get("breaker_ticks", 0))
    if ewma_fv_dev > IPR_BREAKER_THRESHOLD:
        breaker_ticks += 1
    else:
        breaker_ticks = 0
    breaker_active = IPR_CIRCUIT_BREAKER and breaker_ticks >= IPR_BREAKER_HOLD_TICKS
    prev_active = pepper_state.get("breaker_active", False)
    if breaker_active and not prev_active:
        logger.print(f"[pepper.breaker] active ewma={ewma_fv_dev:.2f}")
    pepper_state["ewma_fv_dev"] = ewma_fv_dev
    pepper_state["breaker_ticks"] = breaker_ticks
    pepper_state["breaker_active"] = breaker_active

    # PEPPER OBI tilt (MAKE-only; TAKE thresholds unchanged). Defaults to 0.
    pepper_obi_tilt = 0.0
    if IPR_OBI_TILT_ENABLED:
        obi = _compute_weighted_obi(
            depth, IPR_OBI_WEIGHT_L1, IPR_OBI_WEIGHT_L2, IPR_OBI_WEIGHT_L3,
        )
        cap = float(IPR_OBI_TILT_CAP_TICKS)
        pepper_obi_tilt = _clip(IPR_OBI_TILT_SCALE * obi, -cap, cap)

    orders = _pepper_build_orders(
        depth=depth,
        position=position,
        fv=fv,
        best_bid=best_bid,
        best_ask=best_ask,
        in_unwind=in_unwind,
        ts=timestamp,
        breaker_active=breaker_active,
        obi_tilt=pepper_obi_tilt,
    )

    net_buy = sum(o.quantity for o in orders if o.quantity > 0)
    net_sell = sum(-o.quantity for o in orders if o.quantity < 0)
    if position + net_buy > IPR_POSITION_LIMIT:
        raise RuntimeError(
            f"pepper buy guard: pos={position} net_buy={net_buy} > {IPR_POSITION_LIMIT}"
        )
    if position - net_sell < -IPR_POSITION_LIMIT:
        raise RuntimeError(
            f"pepper sell guard: pos={position} net_sell={net_sell} < -{IPR_POSITION_LIMIT}"
        )

    pepper_state["last_timestamp"] = int(timestamp)
    return orders, pepper_state


def _pepper_build_orders(
    *,
    depth: OrderDepth,
    position: int,
    fv: float,
    best_bid: int,
    best_ask: int,
    in_unwind: bool,
    ts: int,
    breaker_active: bool = False,
    obi_tilt: float = 0.0,
) -> list[Order]:
    out: list[Order] = []
    min_inv_t = _pepper_min_inv_t(ts)
    # Symmetric non-negative caps. In unwind (legacy behaviour), the sell cap
    # widens to POSITION_LIMIT. Otherwise the cap is the normal operational
    # floor, clamped at zero so we NEVER over-sell into short territory.
    remaining_buy = max(0, IPR_MAX_INV - position)
    remaining_sell = (
        max(0, position - (-IPR_POSITION_LIMIT)) if in_unwind
        else max(0, position - min_inv_t)
    )

    # Phase 1: TAKE (symmetric, with aggressive ramp at start of day).
    # Suppressed entirely when circuit breaker is active.
    if not breaker_active:
        in_ramp = ts < IPR_RAMP_WINDOW_TS
        buy_ceiling = fv + IPR_RAMP_SLACK if in_ramp else fv

        for ask_px in sorted(depth.sell_orders.keys()):
            if remaining_buy <= 0 or ask_px > buy_ceiling:
                break
            available = abs(int(depth.sell_orders[ask_px]))
            qty = min(available, remaining_buy)
            if qty > 0:
                out.append(Order(IPR, int(ask_px), qty))
                remaining_buy -= qty

        for bid_px in sorted(depth.buy_orders.keys(), reverse=True):
            if remaining_sell <= 0 or bid_px < fv:
                break
            available = int(depth.buy_orders[bid_px])
            qty = min(available, remaining_sell)
            if qty > 0:
                out.append(Order(IPR, int(bid_px), -qty))
                remaining_sell -= qty

    eff_pos = position + sum(o.quantity for o in out)

    # Phase 2: QUOTE (skip during unwind). Under breaker: join BBO instead of penny-improve.
    # OBI tilt shifts the effective FV used for go/no-go: positive tilt (bid-heavy book)
    # raises fv_make → buy-side threshold easier, sell-side harder.
    fv_make = fv + obi_tilt
    if not in_unwind:
        bid_offset = 0 if breaker_active else 1
        ask_offset = 0 if breaker_active else 1

        if eff_pos < IPR_MAX_INV and remaining_buy > 0:
            bid_px = best_bid + bid_offset
            if bid_px < best_ask and (fv_make - bid_px) >= IPR_MIN_EDGE:
                qty = min(IPR_QUOTE_SIZE, IPR_MAX_INV - eff_pos, remaining_buy)
                if qty > 0:
                    out.append(Order(IPR, int(bid_px), qty))
                    remaining_buy -= qty

        if eff_pos > min_inv_t and remaining_sell > 0:
            ask_px = best_ask - ask_offset
            if ask_px > best_bid and (ask_px - fv_make) >= IPR_MIN_EDGE:
                qty = min(IPR_QUOTE_SIZE, eff_pos - min_inv_t, remaining_sell)
                if qty > 0:
                    out.append(Order(IPR, int(ask_px), -qty))
                    remaining_sell -= qty

    # Phase 3: NEUTRALIZE (unwind only).
    if in_unwind and eff_pos > 0 and remaining_sell > 0:
        for bid_px in sorted(depth.buy_orders.keys(), reverse=True):
            if eff_pos <= 0 or remaining_sell <= 0:
                break
            available = int(depth.buy_orders[bid_px])
            qty = min(available, remaining_sell, eff_pos)
            if qty > 0:
                out.append(Order(IPR, int(bid_px), -qty))
                remaining_sell -= qty
                eff_pos -= qty

    return out


# ---------------------------------------------------------------------------
# Options handler (R3 IV-scalping) — inert when OPTION_SYMBOLS is empty
# ---------------------------------------------------------------------------


def _bs_call_embedded(S: float, K: float, T: float, sigma: float) -> tuple[float, float]:
    """Portal-local Black-Scholes (see src/analyzer/options_pricer.py for tests).

    Duplicated here because portal uploads are single-file; the test suite
    still covers the logic via `src.analyzer.options_pricer`.
    """
    import math as _math
    if T <= 0 or sigma <= 0:
        return max(S - K, 0.0), (1.0 if S > K else 0.0)
    if S <= 0 or K <= 0:
        return 0.0, 0.0
    sqrt_T = _math.sqrt(T)
    d1 = (_math.log(S / K) + 0.5 * sigma * sigma * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    ncdf = lambda x: 0.5 * (1.0 + _math.erf(x / _math.sqrt(2.0)))
    return S * ncdf(d1) - K * ncdf(d2), ncdf(d1)


def _bs_vega_embedded(S: float, K: float, T: float, sigma: float) -> float:
    import math as _math
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0
    sqrt_T = _math.sqrt(T)
    d1 = (_math.log(S / K) + 0.5 * sigma * sigma * T) / (sigma * sqrt_T)
    return S * _math.exp(-0.5 * d1 * d1) / _math.sqrt(2.0 * _math.pi) * sqrt_T


def _implied_vol_embedded(market_price: float, S: float, K: float, T: float) -> float | None:
    import math as _math
    if T <= 0 or S <= 0 or K <= 0:
        return None
    intrinsic = max(S - K, 0.0)
    if market_price < intrinsic - 1e-6 or market_price > S + 1e-6:
        return None
    sigma = 0.2
    for _ in range(30):
        price, _d = _bs_call_embedded(S, K, T, sigma)
        vega = _bs_vega_embedded(S, K, T, sigma)
        if vega < 1e-10:
            return None
        step = (price - market_price) / vega
        sigma -= step
        if sigma <= 0:
            sigma = 1e-4
        if abs(step) < 1e-6:
            return float(sigma)
    return None


def _fit_smile_embedded(moneyness: list[float], ivs: list[float]) -> tuple[float, float, float, float]:
    """Return (a, b, c, r2) for IV(m) = a m² + b m + c."""
    n = len(moneyness)
    if n < 3:
        return 0.0, 0.0, (ivs[0] if ivs else 0.2), 0.0
    # Solve least-squares manually — avoid numpy dep at portal runtime.
    sum_m = sum(moneyness)
    sum_m2 = sum(m * m for m in moneyness)
    sum_m3 = sum(m ** 3 for m in moneyness)
    sum_m4 = sum(m ** 4 for m in moneyness)
    sum_iv = sum(ivs)
    sum_m_iv = sum(m * iv for m, iv in zip(moneyness, ivs))
    sum_m2_iv = sum(m * m * iv for m, iv in zip(moneyness, ivs))
    # Normal equations: A·[a,b,c]ᵀ = y
    A = [
        [sum_m4, sum_m3, sum_m2],
        [sum_m3, sum_m2, sum_m],
        [sum_m2, sum_m, float(n)],
    ]
    y = [sum_m2_iv, sum_m_iv, sum_iv]
    # 3x3 solve via Cramer's rule
    def det3(M):
        return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
                - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))
    D = det3(A)
    if abs(D) < 1e-12:
        return 0.0, 0.0, sum_iv / n, 0.0
    def col_replace(col_idx, vec):
        return [[vec[i] if j == col_idx else A[i][j] for j in range(3)] for i in range(3)]
    a = det3(col_replace(0, y)) / D
    b = det3(col_replace(1, y)) / D
    c = det3(col_replace(2, y)) / D
    # R²
    mean_iv = sum_iv / n
    ss_res = 0.0
    ss_tot = 0.0
    for m, iv in zip(moneyness, ivs):
        pred = a * m * m + b * m + c
        ss_res += (iv - pred) ** 2
        ss_tot += (iv - mean_iv) ** 2
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
    return a, b, c, r2


def _trade_options(
    *,
    state: TradingState,
    timestamp: int,
    options_state: dict[str, Any],
) -> tuple[dict[str, list[Order]], dict[str, Any]]:
    """Per-tick IV-scalping across OPTION_SYMBOLS. Inert when empty."""
    import math as _math
    if not OPTION_SYMBOLS or not OPTION_UNDERLYING:
        return {}, options_state

    # Fetch underlying mid.
    und_depth = state.order_depths.get(OPTION_UNDERLYING)
    if und_depth is None:
        return {}, options_state
    u_bid, u_ask = _best_bid_ask(und_depth)
    if u_bid is None or u_ask is None:
        return {}, options_state
    S = (u_bid + u_ask) / 2.0

    # TTE
    day_offset = int(options_state.get("day_offset", 0))
    T = max((OPTION_EXPIRY_DAY - day_offset - timestamp / DAY_LENGTH_TS) / DAYS_PER_YEAR, 1e-9)

    # Per-option IV + deviation.
    ivs = []
    moneyness_list = []
    option_mids = {}
    for sym in OPTION_SYMBOLS:
        depth = state.order_depths.get(sym)
        if depth is None:
            continue
        b, a = _best_bid_ask(depth)
        if b is None or a is None:
            continue
        mid = (b + a) / 2.0
        option_mids[sym] = (mid, b, a)
        # Extract strike from trailing integer in the symbol (e.g. VOUCHER_10000 → 10000).
        try:
            K = int(sym.split("_")[-1])
        except ValueError:
            continue
        iv = _implied_vol_embedded(mid, S, K, T)
        if iv is None or iv <= 0:
            continue
        m = _math.log(K / S) / _math.sqrt(T)
        moneyness_list.append(m)
        ivs.append(iv)

    if len(moneyness_list) < 3:
        return {}, options_state

    a_coef, b_coef, c_coef, r2 = _fit_smile_embedded(moneyness_list, ivs)
    if r2 < SMILE_MIN_R2:
        logger.print(f"[options.WARN] smile r2={r2:.2f} below {SMILE_MIN_R2}; skipping signal")
        # Still update EMAs so we don't blow up when quality returns.

    # Per-option theo price + deviation + EMA z-score + IOC orders.
    ema_dev_map = dict(options_state.get("ema_dev", {}))
    ema_abs_dev_map = dict(options_state.get("ema_abs_dev", {}))
    tick_count = int(options_state.get("tick_count", 0)) + 1
    alpha = 2.0 / (DEV_EMA_WINDOW + 1)
    orders_out: dict[str, list[Order]] = {}

    for sym, (mid, best_bid, best_ask) in option_mids.items():
        try:
            K = int(sym.split("_")[-1])
        except ValueError:
            continue
        m = _math.log(K / S) / _math.sqrt(T)
        iv_smile = a_coef * m * m + b_coef * m + c_coef
        if iv_smile <= 0:
            continue
        theo, _delta = _bs_call_embedded(S, K, T, iv_smile)
        dev = mid - theo
        prev_dev_ema = float(ema_dev_map.get(sym, dev))
        new_dev_ema = alpha * dev + (1 - alpha) * prev_dev_ema
        ema_dev_map[sym] = new_dev_ema
        abs_resid = abs(dev - new_dev_ema)
        prev_abs = float(ema_abs_dev_map.get(sym, abs_resid))
        new_abs = alpha * abs_resid + (1 - alpha) * prev_abs
        ema_abs_dev_map[sym] = new_abs

        if tick_count < DEV_WARMUP_TICKS or r2 < SMILE_MIN_R2:
            continue

        z = (dev - new_dev_ema) / max(new_abs, MIN_ABS_DEV_FLOOR)
        pos = int(state.position.get(sym, 0))
        out_sym: list[Order] = []

        if z >= IV_SCALPING_THR_OPEN and pos > -OPTION_POSITION_LIMIT:
            # overpriced — sell at best_bid
            qty = min(int(depth.buy_orders.get(best_bid, 0)) if (depth := state.order_depths.get(sym)) else 0,
                      OPTION_POSITION_LIMIT + pos)
            if qty > 0:
                out_sym.append(Order(sym, int(best_bid), -qty))
        elif z <= -IV_SCALPING_THR_OPEN and pos < OPTION_POSITION_LIMIT:
            # underpriced — buy at best_ask
            depth_s = state.order_depths.get(sym)
            avail = abs(int(depth_s.sell_orders.get(best_ask, 0))) if depth_s else 0
            qty = min(avail, OPTION_POSITION_LIMIT - pos)
            if qty > 0:
                out_sym.append(Order(sym, int(best_ask), qty))
        elif abs(z) < IV_SCALPING_THR_CLOSE and pos != 0:
            # reversion — close position at best opposite
            if pos > 0:
                out_sym.append(Order(sym, int(best_bid), -pos))
            else:
                out_sym.append(Order(sym, int(best_ask), -pos))

        if out_sym:
            orders_out[sym] = out_sym

    new_state = dict(options_state)
    new_state["ema_dev"] = ema_dev_map
    new_state["ema_abs_dev"] = ema_abs_dev_map
    new_state["tick_count"] = tick_count
    new_state["last_r2"] = r2
    return orders_out, new_state


# ---------------------------------------------------------------------------
# Trader
# ---------------------------------------------------------------------------


STATE_SCHEMA_VERSION = 1


# Product handler registry. Each entry maps:
#   product_symbol  →  (state_key_in_traderData, handler_fn_name, log_prefix)
# Adding a new product (e.g. R2 baskets) is a one-line entry here + the
# handler function itself. The handler is resolved via module globals at
# each call so test-time monkeypatching (and variant generator substitution)
# works transparently.
PRODUCT_HANDLERS: dict[str, tuple[str, str, str]] = {
    ASH: ("osmium", "_trade_osmium", "osmium"),
    IPR: ("pepper", "_trade_pepper", "pepper"),
}


class Trader:
    def run(self, state: TradingState) -> tuple[dict[Symbol, list[Order]], int, str]:
        model = self._load_state(state.traderData)
        orders: dict[Symbol, list[Order]] = {}

        # Options pre-pass — inert when OPTION_SYMBOLS is empty.
        if OPTION_SYMBOLS and OPTION_UNDERLYING:
            try:
                opt_orders, model["options"] = _trade_options(
                    state=state,
                    timestamp=state.timestamp,
                    options_state=dict(model.get("options", {})),
                )
                orders.update(opt_orders)
            except Exception as exc:  # noqa: BLE001
                logger.print(f"[options.ERROR] {type(exc).__name__}: {exc}")

        for product, (state_key, fn_name, log_prefix) in PRODUCT_HANDLERS.items():
            depth = state.order_depths.get(product)
            if depth is None:
                continue
            # Late-bind handler via module globals so monkeypatches and variant
            # generator substitutions at module level take effect.
            handler = globals().get(fn_name)
            if handler is None:
                logger.print(f"[{log_prefix}.ERROR] handler {fn_name!r} not found")
                orders[product] = []
                continue
            try:
                product_orders, model[state_key] = handler(
                    depth=depth,
                    position=int(state.position.get(product, 0)),
                    timestamp=state.timestamp,
                    state_block=dict(model.get(state_key, {})),
                    market_trades=state.market_trades.get(product, []) if state.market_trades else [],
                )
                orders[product] = product_orders
            except Exception as exc:  # noqa: BLE001 — per-product failure isolation
                logger.print(f"[{log_prefix}.ERROR] {type(exc).__name__}: {exc}")
                orders[product] = []
                # preserve prior state block on failure

        trader_data_out = self._dump_state(model)
        logger.flush(state, orders, 0, trader_data_out)
        return orders, 0, trader_data_out

    # --- State serialization ---

    @staticmethod
    def _load_state(td: str) -> dict[str, Any]:
        # Default state = empty dict per registered product + options + schema version.
        default: dict[str, Any] = {sk: {} for sk, _, _ in PRODUCT_HANDLERS.values()}
        default["options"] = {}
        default["_v"] = STATE_SCHEMA_VERSION
        if not td:
            return default
        try:
            loaded = json.loads(td)
        except (ValueError, TypeError):
            return default
        if not isinstance(loaded, dict):
            return default
        out = dict(default)
        # Carry forward any recognised state keys; ignore unknown keys gracefully.
        for state_key, _, _ in PRODUCT_HANDLERS.values():
            raw = loaded.get(state_key)
            if isinstance(raw, dict):
                out[state_key] = raw
        raw_opt = loaded.get("options")
        if isinstance(raw_opt, dict):
            out["options"] = raw_opt
        return out

    @staticmethod
    def _dump_state(model: dict[str, Any]) -> str:
        payload: dict[str, Any] = {
            state_key: model.get(state_key, {})
            for state_key, _, _ in PRODUCT_HANDLERS.values()
        }
        payload["options"] = model.get("options", {})
        payload["_v"] = STATE_SCHEMA_VERSION
        return json.dumps(payload, separators=(",", ":"))
