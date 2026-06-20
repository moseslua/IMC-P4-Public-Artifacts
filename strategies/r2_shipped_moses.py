"""R2 locked submission — OSMIUM + PEPPER combined Trader (cleaned).

Derived from `strategies/generated/combined_r2_moses_shipped.py`. Behaviour
is preserved bit-for-bit for the shipped configuration; disabled / inert
branches were removed for readability:
  - OSMIUM hidden-overlay pulses  (ASH_HIDDEN_OVERLAY_ENABLED = False)
  - OSMIUM wall-mid FV alternate  (ASH_WALL_MID_ENABLED     = False)
  - OSMIUM quote-age penalty      (ASH_QUOTE_AGE_STEP       = 0.0)
  - OSMIUM terminal flatten       (start pushed beyond session)
  - PEPPER OBI make-tilt          (IPR_OBI_TILT_ENABLED     = False)
  - PEPPER unwind + Phase-3       (IPR_NO_UNWIND            = True)
  - R3 options IV-scalper scaffold (OPTION_SYMBOLS empty)

See the original file for the full superset of knobs and the variant
generator contract.

ASH handler    — inventory-skew MM ported from `moses_ash_r2.py`.
PEPPER handler — linear-ramp FV (FV = 10_000 + 1000·(day + ts/1e6))
                 with a trigger-gated OLS re-fit and a |mid-FV| EWMA
                 circuit breaker.

Each product handler runs inside its own try/except so a crash in one
product cannot starve the other of orders.
"""

from __future__ import annotations

import json
import math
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


# ---------------------------------------------------------------------------
# Product symbols
# ---------------------------------------------------------------------------

ASH = "ASH_COATED_OSMIUM"
IPR = "INTARIAN_PEPPER_ROOT"

DAY_LENGTH_TS = 1_000_000


# ---------------------------------------------------------------------------
# Tunable parameters  (shipped values; see original file for sweep history)
# ---------------------------------------------------------------------------

# --- OSMIUM: inventory-skew market maker ---
ASH_LOOKBACK = 100                    # mid-history cap
ASH_SIGNAL_WINDOW = 40                # window used for rolling-fair / vol
ASH_MIN_HISTORY = 40                  # require this many ticks before quoting
ASH_MAX_INVENTORY = 70                # soft cap; portal hard cap is 80
ASH_ORDER_SIZE = 80                   # per-side quote size

ASH_FAIR_CLIP = 8.0                   # |fair_gap| clip for alpha
ASH_STRONG_GAP = 8.0                  # threshold for the "tiny taker" override
ASH_MICRO_BUY_COEF = 0.60             # asymmetric alpha coefficients
ASH_MICRO_SELL_COEF = 0.40
ASH_FAIR_BUY_COEF = 0.65
ASH_FAIR_SELL_COEF = 0.45

ASH_SKEW_INTENSITY = 0.4              # inventory reservation-price skew
ASH_SPREAD_ASYMMETRY = 0.35           # asymmetric spread widening by inventory
ASH_VOL_SPREAD_MULTIPLIER = 0.2       # spread widening per unit realised vol

# Time-of-day heat profile (fraction of day-trade volume per 50k bucket).
# Derived from R1 replay; see docs/round-2-insights.md.
ASH_HEAT_PROFILE: tuple[float, ...] = (
    0.061665, 0.053191, 0.047123, 0.037511, 0.052898,
    0.053027, 0.053938, 0.058519, 0.051148, 0.042022,
    0.058520, 0.043516, 0.046499, 0.054774, 0.047249,
    0.056426, 0.039442, 0.048606, 0.051621, 0.042305,
)
ASH_TOP_HEAT_SHARE = 0.059            # high-heat bucket threshold
ASH_BOTTOM_HEAT_SHARE = 0.042         # low-heat floor for normalisation
ASH_HEAT_SPREAD_REDUCTION = 0.15      # tighten spread in high-heat buckets
ASH_HEAT_SKEW_BOOST = 0.25            # amplify inventory skew in high-heat

# OSMIUM cap-relief: zero-edge TAKE against rolling_fair.
# Fires every tick (THRESHOLD=0) — acts as a directional override that
# recycles inventory toward 0 whenever the opposite side quotes at/inside FV.
ASH_CAP_RELIEF_ENABLED = True
ASH_CAP_RELIEF_THRESHOLD = 0
ASH_CAP_RELIEF_SIZE = 80
ASH_CAP_RELIEF_EDGE_FLOOR = 0         # 0 = take exactly at FV (zero edge)


# --- PEPPER: linear-ramp MM ---
IPR_POSITION_LIMIT = 80
IPR_MAX_INV = 80
IPR_MIN_INV_FLOOR = 75                # band top == cap-1; flat all-day
IPR_MIN_EDGE = 1                      # minimum |quote - fv| to post
IPR_QUOTE_SIZE = 10
IPR_RAMP_WINDOW_TS = 2000             # early-day TAKE slack window
IPR_RAMP_SLACK = 8                    # extra ticks above FV accepted during ramp

# Seed FV + adaptive re-fit.  Stays on the known-good linear ramp until
# EWMA |wall_mid − seed_fv| exceeds THRESHOLD for HOLD_TICKS ticks; then
# collects FIT_SAMPLES wall-mid snapshots at SAMPLE_INTERVAL_TS apart and
# freezes an OLS fit `a + b·ts` for the rest of the day.
IPR_FV_ADAPTIVE_ENABLED = True
IPR_FV_ADAPTIVE_TRIGGER_THRESHOLD = 15
IPR_FV_ADAPTIVE_TRIGGER_EWMA_ALPHA = 0.01
IPR_FV_ADAPTIVE_TRIGGER_HOLD_TICKS = 50
IPR_FV_FIT_SAMPLES = 5
IPR_FV_SAMPLE_INTERVAL_TS = 1000
IPR_WALL_MID_LEVELS = 3

# Circuit breaker: halt TAKE + widen MAKE on sustained |mid - fv| blowups.
IPR_CIRCUIT_BREAKER = True
IPR_BREAKER_THRESHOLD = 22.5          # = 3× max|mid - fv| in training
IPR_BREAKER_EWMA_ALPHA = 0.01
IPR_BREAKER_HOLD_TICKS = 50

# Verification-gate telemetry: log the first N ticks' |mid - fv|.
IPR_VG_TICKS = 10
IPR_VG_DELTA_WARN = 20.0


# ---------------------------------------------------------------------------
# Canonical IMC logger (required by the portal + jmerle's visualiser)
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
                [self.compress_state(state, ""), self.compress_orders(orders), conversions, "", ""]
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

    def compress_order_depths(self, order_depths: dict[Symbol, OrderDepth]) -> dict[Symbol, list[Any]]:
        return {s: [od.buy_orders, od.sell_orders] for s, od in order_depths.items()}

    def compress_trades(self, trades: dict[Symbol, list[Trade]]) -> list[list[Any]]:
        out: list[list[Any]] = []
        for arr in trades.values():
            for t in arr:
                out.append([t.symbol, t.price, t.quantity, t.buyer, t.seller, t.timestamp])
        return out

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
        out: list[list[Any]] = []
        for arr in orders.values():
            for o in arr:
                out.append([o.symbol, o.price, o.quantity])
        return out

    def to_json(self, value: Any) -> str:
        return json.dumps(value, cls=ProsperityEncoder, separators=(",", ":"))

    def truncate(self, value: str, max_length: int) -> str:
        return value if len(value) <= max_length else value[: max_length - 3] + "..."


logger = Logger()


# ---------------------------------------------------------------------------
# Shared micro-structure helpers
# ---------------------------------------------------------------------------


def _best_bid_ask(depth: OrderDepth) -> tuple[int | None, int | None]:
    bid = max(depth.buy_orders) if depth.buy_orders else None
    ask = min(depth.sell_orders) if depth.sell_orders else None
    return bid, ask


def _clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _median(values: list[float]) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    return float(ordered[mid]) if n % 2 else float((ordered[mid - 1] + ordered[mid]) / 2.0)


def _diff_std(values: list[float]) -> float:
    """Sample std-dev of first differences. Returns 0 for <3 values."""
    if len(values) < 3:
        return 0.0
    diffs = [values[i] - values[i - 1] for i in range(1, len(values))]
    mean_d = sum(diffs) / len(diffs)
    var = sum((d - mean_d) ** 2 for d in diffs) / max(len(diffs) - 1, 1)
    return math.sqrt(max(var, 0.0))


def _wall_mid(depth: OrderDepth, levels: int) -> float | None:
    """Volume-weighted mid across the top `levels` price levels per side.

    Returns None if either side is empty. More stable than the best-bid/ask
    mid when top-of-book flickers on single-unit orders.
    """
    if not depth.buy_orders or not depth.sell_orders or levels <= 0:
        return None
    top_bids = sorted(depth.buy_orders.items(), key=lambda kv: -kv[0])[:levels]
    top_asks = sorted(depth.sell_orders.items(), key=lambda kv: kv[0])[:levels]
    bid_vol = sum(abs(q) for _, q in top_bids)
    ask_vol = sum(abs(q) for _, q in top_asks)
    if bid_vol <= 0 or ask_vol <= 0:
        return None
    bid_vwap = sum(p * abs(q) for p, q in top_bids) / bid_vol
    ask_vwap = sum(p * abs(q) for p, q in top_asks) / ask_vol
    return (bid_vwap + ask_vwap) / 2.0


def _session_reset_if_needed(state_block: dict[str, Any], timestamp: int) -> dict[str, Any]:
    """Drop stale per-day state if traderData leaked across a day boundary.

    The portal starts every day at ts=0.  If we see a stored `last_timestamp`
    that is >= the current `timestamp` we're on a new day and any cached
    EWMAs / `day_offset` / history belong to the previous day.
    """
    last = state_block.get("last_timestamp")
    if last is not None and timestamp <= int(last):
        return {}
    return state_block


# ===========================================================================
# OSMIUM handler
# ===========================================================================


def _ash_default_state() -> dict[str, Any]:
    return {
        "mid_history": [],
        "last_timestamp": -1,
    }


def _ash_sanitize_state(state_block: Any) -> dict[str, Any]:
    """Defensive coercion of a traderData-round-tripped state block.

    Accepts anything the portal might hand us (stale schema, truncated JSON,
    numeric strings) and returns a fresh, typed dict.
    """
    if not isinstance(state_block, dict):
        return _ash_default_state()

    def is_num(v: Any) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))

    def num_list(v: Any) -> list[float]:
        return [float(x) for x in v if is_num(x)] if isinstance(v, list) else []

    def num_int(v: Any, minimum: int) -> int:
        return max(minimum, int(v)) if is_num(v) else minimum

    return {
        "mid_history": num_list(state_block.get("mid_history"))[-ASH_LOOKBACK:],
        "last_timestamp": num_int(state_block.get("last_timestamp", -1), -1),
    }


def _ash_depth_snapshot(depth: OrderDepth) -> tuple[int | None, int, int | None, int]:
    best_bid = max(depth.buy_orders) if depth.buy_orders else None
    best_ask = min(depth.sell_orders) if depth.sell_orders else None
    bid_qty = int(depth.buy_orders[best_bid]) if best_bid is not None else 0
    ask_qty = abs(int(depth.sell_orders[best_ask])) if best_ask is not None else 0
    return best_bid, bid_qty, best_ask, ask_qty


def _same_sign(lhs: float, rhs: float) -> bool:
    return lhs != 0.0 and rhs != 0.0 and math.copysign(1, lhs) == math.copysign(1, rhs)


def _ash_micro_signal(bid: float, ask: float, bid_v: float, ask_v: float, mid: float) -> float:
    depth = bid_v + ask_v
    if depth <= 0.0:
        return 0.0
    return float((bid * ask_v + ask * bid_v) / depth - mid)


def _ash_heat_share(timestamp: int) -> float:
    bucket = max(0, min(len(ASH_HEAT_PROFILE) - 1, int(timestamp) // 50_000))
    return float(ASH_HEAT_PROFILE[bucket])


def _ash_cap_relief_orders(
    depth: OrderDepth,
    position: int,
    fv: float,
    size: int,
    edge_floor: int,
) -> list[Order]:
    """Zero-edge directional TAKE that recycles inventory toward 0.

    When long: sell into any bid >= fv - edge_floor (rich bid).
    When short: buy at any ask <= fv + edge_floor (cheap ask).
    Never overshoots zero; never exceeds `size` total units per tick.
    """
    if size <= 0 or position == 0:
        return []
    out: list[Order] = []
    if position > 0:
        limit = int(fv) - edge_floor
        remaining = min(size, position)
        for bid_px in sorted(depth.buy_orders.keys(), reverse=True):
            if remaining <= 0 or bid_px < limit:
                break
            qty = min(int(depth.buy_orders[bid_px]), remaining)
            if qty > 0:
                out.append(Order(ASH, int(bid_px), -qty))
                remaining -= qty
    else:
        limit = int(fv) + edge_floor
        remaining = min(size, -position)
        for ask_px in sorted(depth.sell_orders.keys()):
            if remaining <= 0 or ask_px > limit:
                break
            qty = min(abs(int(depth.sell_orders[ask_px])), remaining)
            if qty > 0:
                out.append(Order(ASH, int(ask_px), qty))
                remaining -= qty
    return out


def _trade_ash(
    depth: OrderDepth,
    position: int,
    timestamp: int,
    state_block: dict[str, Any],
    market_trades: list[Trade] | None = None,
) -> tuple[list[Order], dict[str, Any]]:
    """OSMIUM inventory-skew MM.

    Per tick:
      1. Rebuild rolling_fair = median of last SIGNAL_WINDOW mids.
      2. Compute alpha = micro_coef * micro_signal − fair_coef * clipped_gap
         (asymmetric buy/sell coefficients).
      3. Reservation = rolling_fair + alpha − skew(position).
      4. Post bid/ask a penny inside the spread (the side(s) we want).
      5. Prepend a zero-edge cap-relief TAKE to recycle inventory at FV.
    """
    model = _ash_sanitize_state(state_block)
    market_trades = market_trades or []

    # Session-rollover guard (same semantics as _session_reset_if_needed but
    # preserves the traderData key so the portal sees a continuous blob).
    last_ts = int(model.get("last_timestamp", -1))
    if last_ts >= 0 and timestamp <= last_ts:
        model = _ash_default_state()
        model["last_timestamp"] = int(timestamp)
        return [], model

    best_bid, bid_qty, best_ask, ask_qty = _ash_depth_snapshot(depth)
    if best_bid is None or best_ask is None or bid_qty <= 0 or ask_qty <= 0 or best_bid >= best_ask:
        model["last_timestamp"] = int(timestamp)
        return [], model

    mid = (best_bid + best_ask) / 2.0
    half_spread = max((best_ask - best_bid) / 2.0, 1.0)

    history: list[float] = model.setdefault("mid_history", [])
    history_post = (history + [mid])[-ASH_LOOKBACK:]
    window = history_post[-ASH_SIGNAL_WINDOW:]

    rolling_fair = _median(window) if window else mid
    vol = _diff_std(window)
    fair_gap = mid - rolling_fair
    micro = _ash_micro_signal(best_bid, best_ask, bid_qty, ask_qty, mid)

    heat_share = _ash_heat_share(timestamp)
    heat_range = ASH_TOP_HEAT_SHARE - ASH_BOTTOM_HEAT_SHARE
    heat_aggr = _clip((heat_share - ASH_BOTTOM_HEAT_SHARE) / heat_range, 0.0, 1.0) if heat_range > 0 else 0.5
    high_heat = heat_share >= ASH_TOP_HEAT_SHARE

    orders: list[Order] = []
    if len(history_post) >= ASH_MIN_HISTORY:
        # --- Alpha composition -----------------------------------------
        clipped_gap = _clip(fair_gap, -ASH_FAIR_CLIP, ASH_FAIR_CLIP)
        micro_coef = ASH_MICRO_BUY_COEF if micro >= 0.0 else ASH_MICRO_SELL_COEF
        fair_coef = ASH_FAIR_BUY_COEF if fair_gap <= 0.0 else ASH_FAIR_SELL_COEF
        alpha = micro_coef * micro - fair_coef * clipped_gap

        # --- Reservation price + spread geometry -----------------------
        inv_ratio = position / ASH_MAX_INVENTORY if ASH_MAX_INVENTORY > 0 else 0.0
        skew_intensity = ASH_SKEW_INTENSITY * (1.0 + ASH_HEAT_SKEW_BOOST * heat_aggr)
        reservation = rolling_fair + alpha - skew_intensity * inv_ratio * half_spread

        vol_mult = ASH_VOL_SPREAD_MULTIPLIER * vol / half_spread if half_spread > 0 else 0.0
        eff_half = half_spread * (1.0 + vol_mult) * (1.0 - ASH_HEAT_SPREAD_REDUCTION * heat_aggr)
        spread_shift = ASH_SPREAD_ASYMMETRY * inv_ratio * eff_half

        bid_target = reservation - eff_half - spread_shift
        ask_target = reservation + eff_half - spread_shift  # noqa: F841 (kept for symmetry; ask uses tight/join directly)

        # --- Tight vs join decision ------------------------------------
        norm_alpha = alpha / half_spread if half_spread > 0 else 0.0
        inv_alpha = norm_alpha - ASH_SKEW_INTENSITY * inv_ratio
        tight_bid = inv_alpha > 0.0 or abs(inv_alpha) < 0.7
        tight_ask = inv_alpha < 0.0 or abs(inv_alpha) < 0.7

        spread_ticks = best_ask - best_bid
        inside_bid = best_bid + 1 if spread_ticks > 1 else best_bid
        inside_ask = best_ask - 1 if spread_ticks > 1 else best_ask
        bid_px = int(inside_bid) if tight_bid else int(best_bid)
        ask_px = int(inside_ask) if tight_ask else int(best_ask)

        # --- Size & cap gating -----------------------------------------
        quote_bid = position < ASH_MAX_INVENTORY
        quote_ask = position > -ASH_MAX_INVENTORY
        bid_size = ASH_ORDER_SIZE
        ask_size = ASH_ORDER_SIZE

        # "Tiny taker" override in high-heat buckets with a strong fair-gap
        # signal AND flat inventory — size down the leaning side to 2 so we
        # can probe without committing full capacity.
        if high_heat and abs(fair_gap) >= ASH_STRONG_GAP and _same_sign(micro, -fair_gap) and abs(position) <= 1:
            if quote_bid and not quote_ask:
                bid_size = 2
            if quote_ask and not quote_bid:
                ask_size = 2

        if position >= ASH_MAX_INVENTORY:
            quote_bid = False
        if position <= -ASH_MAX_INVENTORY:
            quote_ask = False

        bid_cap = max(0, ASH_MAX_INVENTORY - position)
        ask_cap = max(0, ASH_MAX_INVENTORY + position)
        if quote_bid and bid_cap > 0:
            orders.append(Order(ASH, bid_px, min(bid_size, bid_cap)))
        if quote_ask and ask_cap > 0:
            orders.append(Order(ASH, ask_px, -min(ask_size, ask_cap)))

    # --- Cap-relief ----------------------------------------------------
    # Runs AFTER the passive quotes are built; prepended so it hits the book
    # first on the matching pass. Crash-isolated: any exception here must
    # not break the passive MM quotes computed above.
    if ASH_CAP_RELIEF_ENABLED and abs(position) >= ASH_CAP_RELIEF_THRESHOLD:
        try:
            relief = _ash_cap_relief_orders(
                depth=depth,
                position=position,
                fv=rolling_fair,
                size=ASH_CAP_RELIEF_SIZE,
                edge_floor=ASH_CAP_RELIEF_EDGE_FLOOR,
            )
            orders = relief + orders
        except Exception:  # noqa: BLE001
            pass

    history[:] = history_post
    model["last_timestamp"] = int(timestamp)
    return orders, model


# ===========================================================================
# PEPPER handler
# ===========================================================================


def _pepper_seed_fv(day_offset: int, ts: int) -> float:
    """Linear ramp FV: FV(d, ts) = 10_000 + 1000·(d + ts/1e6)."""
    return 10000.0 + 1000.0 * (day_offset + ts / DAY_LENGTH_TS)


def _pepper_infer_day_offset(observed_mid: float) -> int:
    return int(round((observed_mid - 10000.0) / 1000.0))


def _pepper_adaptive_fv(
    pepper_state: dict[str, Any],
    wall_mid: float | None,
    timestamp: int,
    day_offset: int,
) -> float:
    """Trigger-gated adaptive FV. Defaults to the seed linear ramp.

    Once EWMA(|wall_mid − seed_fv|) holds above THRESHOLD for HOLD_TICKS
    consecutive ticks we start sampling wall_mid at SAMPLE_INTERVAL_TS; after
    FIT_SAMPLES samples we solve OLS for `a + b·ts` and freeze the fit.

    State keys (all JSON-serialisable):
      fv_dev_ewma, fv_trigger_ticks, fv_triggered,
      fv_samples        — list[[ts, wall_mid], ...]
      last_fv_sample_ts — int
      fv_fit            — [slope, intercept] | None
    """
    seed_fv = _pepper_seed_fv(day_offset, timestamp)
    if not IPR_FV_ADAPTIVE_ENABLED or wall_mid is None:
        return seed_fv

    fit = pepper_state.get("fv_fit")
    if isinstance(fit, (list, tuple)) and len(fit) == 2:
        slope, intercept = float(fit[0]), float(fit[1])
        return intercept + slope * float(timestamp)

    # Detect regime break.
    dev = abs(float(wall_mid) - float(seed_fv))
    prev = pepper_state.get("fv_dev_ewma")
    ewma = dev if prev is None else (
        (1.0 - IPR_FV_ADAPTIVE_TRIGGER_EWMA_ALPHA) * float(prev)
        + IPR_FV_ADAPTIVE_TRIGGER_EWMA_ALPHA * dev
    )
    pepper_state["fv_dev_ewma"] = ewma

    trigger_ticks = int(pepper_state.get("fv_trigger_ticks", 0))
    triggered = bool(pepper_state.get("fv_triggered", False))
    if not triggered:
        trigger_ticks = trigger_ticks + 1 if ewma > IPR_FV_ADAPTIVE_TRIGGER_THRESHOLD else 0
        if trigger_ticks >= IPR_FV_ADAPTIVE_TRIGGER_HOLD_TICKS:
            triggered = True
            pepper_state["fv_triggered"] = True
        pepper_state["fv_trigger_ticks"] = trigger_ticks
        if not triggered:
            return seed_fv

    # Post-trigger: collect samples, fit, freeze.
    samples: list[list[float]] = pepper_state.setdefault("fv_samples", [])
    last_sample_ts = int(pepper_state.get("last_fv_sample_ts", -10**9))
    if timestamp - last_sample_ts >= IPR_FV_SAMPLE_INTERVAL_TS:
        samples.append([int(timestamp), float(wall_mid)])
        pepper_state["last_fv_sample_ts"] = int(timestamp)
        if len(samples) >= IPR_FV_FIT_SAMPLES:
            xs = [float(t) for t, _ in samples]
            ys = [float(m) for _, m in samples]
            n = len(samples)
            x_mean = sum(xs) / n
            y_mean = sum(ys) / n
            num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
            den = sum((x - x_mean) ** 2 for x in xs)
            if den > 0.0:
                slope = num / den
                intercept = y_mean - slope * x_mean
                pepper_state["fv_fit"] = [slope, intercept]
                return intercept + slope * float(timestamp)

    return seed_fv


def _pepper_build_orders(
    *,
    depth: OrderDepth,
    position: int,
    fv: float,
    best_bid: int,
    best_ask: int,
    ts: int,
    breaker_active: bool,
) -> list[Order]:
    """Two-phase PEPPER order construction.

    Phase 1 TAKE  — sweep asks ≤ fv (+ RAMP_SLACK early in the day) and
                    bids ≥ fv. Suppressed while the circuit breaker is on.
    Phase 2 QUOTE — post a penny inside the BBO on the side with capacity,
                    requiring MIN_EDGE against fv. Under breaker, join the
                    BBO instead of penny-improving.
    """
    out: list[Order] = []
    remaining_buy = max(0, IPR_MAX_INV - position)
    remaining_sell = max(0, position - IPR_MIN_INV_FLOOR)

    # --- Phase 1: TAKE --------------------------------------------------
    if not breaker_active:
        buy_ceiling = fv + IPR_RAMP_SLACK if ts < IPR_RAMP_WINDOW_TS else fv
        for ask_px in sorted(depth.sell_orders.keys()):
            if remaining_buy <= 0 or ask_px > buy_ceiling:
                break
            qty = min(abs(int(depth.sell_orders[ask_px])), remaining_buy)
            if qty > 0:
                out.append(Order(IPR, int(ask_px), qty))
                remaining_buy -= qty

        for bid_px in sorted(depth.buy_orders.keys(), reverse=True):
            if remaining_sell <= 0 or bid_px < fv:
                break
            qty = min(int(depth.buy_orders[bid_px]), remaining_sell)
            if qty > 0:
                out.append(Order(IPR, int(bid_px), -qty))
                remaining_sell -= qty

    # --- Phase 2: QUOTE -------------------------------------------------
    eff_pos = position + sum(o.quantity for o in out)
    bid_offset = 0 if breaker_active else 1
    ask_offset = 0 if breaker_active else 1

    if eff_pos < IPR_MAX_INV and remaining_buy > 0:
        bid_px = best_bid + bid_offset
        if bid_px < best_ask and (fv - bid_px) >= IPR_MIN_EDGE:
            qty = min(IPR_QUOTE_SIZE, IPR_MAX_INV - eff_pos, remaining_buy)
            if qty > 0:
                out.append(Order(IPR, int(bid_px), qty))

    if eff_pos > IPR_MIN_INV_FLOOR and remaining_sell > 0:
        ask_px = best_ask - ask_offset
        if ask_px > best_bid and (ask_px - fv) >= IPR_MIN_EDGE:
            qty = min(IPR_QUOTE_SIZE, eff_pos - IPR_MIN_INV_FLOOR, remaining_sell)
            if qty > 0:
                out.append(Order(IPR, int(ask_px), -qty))

    return out


def _trade_pepper(
    depth: OrderDepth,
    position: int,
    timestamp: int,
    state_block: dict[str, Any],
) -> tuple[list[Order], dict[str, Any]]:
    """PEPPER handler — adaptive linear-ramp FV + circuit breaker."""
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
        logger.print(f"[pepper] inferred day_offset={day_offset} from mid={observed_mid:.1f} ts={timestamp}")

    wall_mid = _wall_mid(depth, IPR_WALL_MID_LEVELS) if IPR_FV_ADAPTIVE_ENABLED else None
    fv = _pepper_adaptive_fv(pepper_state, wall_mid, timestamp, day_offset)

    # Verification-gate telemetry for the first IPR_VG_TICKS ticks.
    vg_count = int(pepper_state.get("vg_count", 0))
    if vg_count < IPR_VG_TICKS:
        delta = observed_mid - fv
        logger.print(f"[pepper.vg] ts={timestamp} mid={observed_mid:.1f} fv={fv:.1f} delta={delta:+.1f}")
        if abs(delta) > IPR_VG_DELTA_WARN:
            logger.print(f"[pepper.vg.WARN] |delta|={abs(delta):.1f} > {IPR_VG_DELTA_WARN}")
        pepper_state["vg_count"] = vg_count + 1

    # Circuit breaker: halt TAKE + widen MAKE on sustained |mid - fv| blowups.
    prev_ewma = pepper_state.get("ewma_fv_dev")
    abs_dev = abs(observed_mid - fv)
    ewma = abs_dev if prev_ewma is None else (
        (1 - IPR_BREAKER_EWMA_ALPHA) * float(prev_ewma) + IPR_BREAKER_EWMA_ALPHA * abs_dev
    )
    breaker_ticks = int(pepper_state.get("breaker_ticks", 0))
    breaker_ticks = breaker_ticks + 1 if ewma > IPR_BREAKER_THRESHOLD else 0
    breaker_active = IPR_CIRCUIT_BREAKER and breaker_ticks >= IPR_BREAKER_HOLD_TICKS
    if breaker_active and not pepper_state.get("breaker_active", False):
        logger.print(f"[pepper.breaker] active ewma={ewma:.2f}")
    pepper_state["ewma_fv_dev"] = ewma
    pepper_state["breaker_ticks"] = breaker_ticks
    pepper_state["breaker_active"] = breaker_active

    orders = _pepper_build_orders(
        depth=depth,
        position=position,
        fv=fv,
        best_bid=best_bid,
        best_ask=best_ask,
        ts=timestamp,
        breaker_active=breaker_active,
    )

    # Defensive guard — should be impossible given the cap arithmetic above.
    net_buy = sum(o.quantity for o in orders if o.quantity > 0)
    net_sell = sum(-o.quantity for o in orders if o.quantity < 0)
    if position + net_buy > IPR_POSITION_LIMIT:
        raise RuntimeError(f"pepper buy guard: pos={position} net_buy={net_buy}")
    if position - net_sell < -IPR_POSITION_LIMIT:
        raise RuntimeError(f"pepper sell guard: pos={position} net_sell={net_sell}")

    pepper_state["last_timestamp"] = int(timestamp)
    return orders, pepper_state


# ===========================================================================
# Trader — entrypoint + state serialization
# ===========================================================================


STATE_SCHEMA_VERSION = 2  # bumped: dropped options / quote-age fields


class Trader:
    def run(self, state: TradingState) -> tuple[dict[Symbol, list[Order]], int, str]:
        model = self._load_state(state.traderData)
        orders: dict[Symbol, list[Order]] = {}

        # --- OSMIUM ----------------------------------------------------
        ash_depth = state.order_depths.get(ASH)
        if ash_depth is not None:
            try:
                ash_orders, model["osmium"] = _trade_ash(
                    depth=ash_depth,
                    position=int(state.position.get(ASH, 0)),
                    timestamp=state.timestamp,
                    state_block=dict(model.get("osmium", {})),
                    market_trades=(state.market_trades or {}).get(ASH, []),
                )
                orders[ASH] = ash_orders
            except Exception as exc:  # noqa: BLE001
                logger.print(f"[ash.ERROR] {type(exc).__name__}: {exc}")
                orders[ASH] = []

        # --- PEPPER ----------------------------------------------------
        ipr_depth = state.order_depths.get(IPR)
        if ipr_depth is not None:
            try:
                ipr_orders, model["pepper"] = _trade_pepper(
                    depth=ipr_depth,
                    position=int(state.position.get(IPR, 0)),
                    timestamp=state.timestamp,
                    state_block=dict(model.get("pepper", {})),
                )
                orders[IPR] = ipr_orders
            except Exception as exc:  # noqa: BLE001
                logger.print(f"[pepper.ERROR] {type(exc).__name__}: {exc}")
                orders[IPR] = []

        trader_data = self._dump_state(model)
        logger.flush(state, orders, 0, trader_data)
        return orders, 0, trader_data

    # --- state serialization -------------------------------------------
    @staticmethod
    def _load_state(td: str) -> dict[str, Any]:
        default: dict[str, Any] = {"osmium": {}, "pepper": {}, "_v": STATE_SCHEMA_VERSION}
        if not td:
            return default
        try:
            loaded = json.loads(td)
        except (ValueError, TypeError):
            return default
        if not isinstance(loaded, dict):
            return default
        out = dict(default)
        for key in ("osmium", "pepper"):
            raw = loaded.get(key)
            if isinstance(raw, dict):
                out[key] = raw
        return out

    @staticmethod
    def _dump_state(model: dict[str, Any]) -> str:
        payload = {
            "osmium": model.get("osmium", {}),
            "pepper": model.get("pepper", {}),
            "_v": STATE_SCHEMA_VERSION,
        }
        return json.dumps(payload, separators=(",", ":"))
