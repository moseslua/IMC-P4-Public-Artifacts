"""R5 Tier 1 combined submission — monolithic strategy with namespace-isolated handlers.

Alpha sources:
  1. PEBBLES basket residual reversion (Sharpe 27.37, σ=2.80)
  2. SNACKPACK pair trading (CHOCOLATE/VANILLA, PISTACHIO/RASPBERRY/STRAWBERRY)
  3. Quote-skew MM (4 ACF+ARCH products with GARCH width)
  4. Vol-adapted MM (6 ARCH-only products with GARCH width)
  5. Pure MM (30+ IID products)

Constraints: O(1) per product per tick. No runtime fitting. EWM z-scores.
Namespace-isolated state. Basket-wide circuit breaker.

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


# ---------------------------------------------------------------------------
# Parameter constants
# ---------------------------------------------------------------------------

BASKET_TARGET = 50_000
ENTRY_Z = 2.0
EXIT_Z = 0.5
MIN_SIZE = 4
SCALE = 6
EWM_ALPHA = 0.005
SAFETY_MARGIN = 5
EMERGENCY_EXIT_Z = 4.0
PAIR_MAX_POS = 20

# ---------------------------------------------------------------------------
# Product groupings
# ---------------------------------------------------------------------------

PEBBLES_PRODUCTS: tuple[str, ...] = (
    "PEBBLES_XS", "PEBBLES_S", "PEBBLES_M",
    "PEBBLES_L", "PEBBLES_XL",
)

SNACKPACK_CV_PRODUCTS: tuple[str, ...] = (
    "SNACKPACK_CHOCOLATE", "SNACKPACK_VANILLA",
)

SNACKPACK_STRAWBERRY_PRODUCTS: tuple[str, ...] = (
    "SNACKPACK_PISTACHIO", "SNACKPACK_RASPBERRY", "SNACKPACK_STRAWBERRY",
)

SKEW_PRODUCTS: tuple[str, ...] = (
    "ROBOT_DISHES", "ROBOT_IRONING",
    "OXYGEN_SHAKE_CHOCOLATE", "OXYGEN_SHAKE_EVENING_BREATH",
)

VOL_MM_PRODUCTS: tuple[str, ...] = (
    "PEBBLES_XS", "PEBBLES_S", "PEBBLES_M",
    "PEBBLES_L", "PEBBLES_XL",
    "SNACKPACK_STRAWBERRY",
)

# ---------------------------------------------------------------------------
# GARCH(1,1) parameters — from r5-signal-processing-report §11.7
# Keys: alpha_g, beta_g, sigma2_uncond
# ω = σ²_uncond · (1 − α_g − β_g)
# ---------------------------------------------------------------------------

GARCH_PARAMS: dict[str, dict[str, float]] = {
    "PEBBLES_XS":                {"alpha_g": 0.060, "beta_g": 0.936, "sigma2_uncond": 9.97e-7},
    "PEBBLES_S":                 {"alpha_g": 0.012, "beta_g": 0.974, "sigma2_uncond": 1.002e-6},
    "PEBBLES_M":                 {"alpha_g": 0.007, "beta_g": 0.809, "sigma2_uncond": 1.008e-6},
    "PEBBLES_L":                 {"alpha_g": 0.007, "beta_g": 0.809, "sigma2_uncond": 1.002e-6},
    "PEBBLES_XL":                {"alpha_g": 0.013, "beta_g": 0.983, "sigma2_uncond": 1.009e-6},
    "SNACKPACK_STRAWBERRY":      {"alpha_g": 0.012, "beta_g": 0.802, "sigma2_uncond": 1.004e-6},
    "OXYGEN_SHAKE_CHOCOLATE":    {"alpha_g": 0.024, "beta_g": 0.932, "sigma2_uncond": 1.117e-6},
    "OXYGEN_SHAKE_EVENING_BREATH": {"alpha_g": 0.024, "beta_g": 0.962, "sigma2_uncond": 1.170e-6},
    "ROBOT_DISHES":              {"alpha_g": 0.150, "beta_g": 0.630, "sigma2_uncond": 1.703e-6},
    "ROBOT_IRONING":             {"alpha_g": 0.015, "beta_g": 0.972, "sigma2_uncond": 1.177e-6},
}

# Position limits per product — 80 for all R5 Tier 1 products (data-derived default)
# Unknown products default to 80 in handler code
POSITION_LIMITS: dict[str, int] = {
    **{p: 80 for p in PEBBLES_PRODUCTS},
    "SNACKPACK_CHOCOLATE": 80,
    "SNACKPACK_VANILLA": 80,
    "SNACKPACK_PISTACHIO": 80,
    "SNACKPACK_RASPBERRY": 80,
    "SNACKPACK_STRAWBERRY": 80,
    "ROBOT_DISHES": 80,
    "ROBOT_IRONING": 80,
    "OXYGEN_SHAKE_CHOCOLATE": 80,
    "OXYGEN_SHAKE_EVENING_BREATH": 80,
}

# ---------------------------------------------------------------------------
# Core utilities
# ---------------------------------------------------------------------------


def _session_reset_if_needed(
    state_block: dict[str, Any], timestamp: int,
) -> dict[str, Any]:
    """Wipe stale state on session regression; preserve keys ending in _last_mid.

    IMC portal resets timestamp to 0 at each new day. If timestamp regresses,
    all directional/volatility state is stale. Keep _last_mid anchors so the
    first tick of the new session can compute returns immediately.
    """
    last = state_block.get("last_timestamp")
    if last is not None and timestamp <= int(last):
        preserved = {
            k: v for k, v in state_block.items()
            if k.endswith("_last_mid")
        }
        preserved["last_timestamp"] = timestamp
        return preserved
    state_block["last_timestamp"] = timestamp
    return state_block


def _best_bid_ask(
    depth: OrderDepth,
) -> tuple[int | None, int | None]:
    """Return (best_bid, best_ask) from order depth, (None, None) if empty."""
    bid = max(depth.buy_orders.keys()) if depth.buy_orders else None
    ask = min(depth.sell_orders.keys()) if depth.sell_orders else None
    return bid, ask


def _compute_mid(depth: OrderDepth) -> float | None:
    """Midpoint of best bid/ask, or None if either side missing."""
    bid, ask = _best_bid_ask(depth)
    if bid is None or ask is None:
        return None
    return (bid + ask) / 2.0


def _ewm_zscore(
    value: float,
    state_block: dict[str, Any],
    prefix: str,
    alpha: float = EWM_ALPHA,
) -> float | None:
    """O(1) EWM z-score. Returns None when n < 50 (warmup guard).

    Update:  μ_t = (1-α)·μ_{t-1} + α·v
             S_t = (1-α)·S_{t-1} + α·(v - μ_{t-1})(v - μ_t)
             z   = (v - μ_t) / √S_t

    State keys under prefix: {mu, S, n}
    """
    key_mu = f"{prefix}.mu"
    key_s = f"{prefix}.S"
    key_n = f"{prefix}.n"

    n = state_block.get(key_n, 0)
    mu_prev = state_block.get(key_mu)

    if mu_prev is None:
        # First observation: seed
        state_block[key_mu] = value
        state_block[key_s] = 0.0
        state_block[key_n] = 1
        return None  # n=1, well below 50

    mu_t = (1 - alpha) * mu_prev + alpha * value
    s_t = (1 - alpha) * state_block[key_s] + alpha * (value - mu_prev) * (value - mu_t)

    state_block[key_mu] = mu_t
    state_block[key_s] = s_t
    state_block[key_n] = n + 1

    if n + 1 < 50:
        return None  # warmup guard

    if s_t <= 0:
        return 0.0  # degenerate — all values identical

    return (value - mu_t) / (s_t ** 0.5)


def _garch_update(
    epsilon: float,
    state_block: dict[str, Any],
    prefix: str,
    alpha_g: float,
    beta_g: float,
    sigma2_uncond: float,
) -> float:
    """GARCH(1,1) incremental update. Returns σ²_t.

    σ²_t = ω + α_g·ε²_{t-1} + β_g·σ²_{t-1}
    ω = σ²_uncond · (1 - α_g - β_g)

    Init: σ²_0 = σ²_uncond, ε_0 = 0.

    State keys under prefix: {var, eps}
    """
    key_var = f"{prefix}.var"
    key_eps = f"{prefix}.eps"

    var_prev = state_block.get(key_var)
    if var_prev is None:
        # First call: store ε_0, return σ²_0 = σ²_uncond as the initial condition
        state_block[key_var] = sigma2_uncond
        state_block[key_eps] = epsilon
        return sigma2_uncond

    eps_prev = state_block.get(key_eps, 0.0)
    omega = sigma2_uncond * (1.0 - alpha_g - beta_g)

    var_t = omega + alpha_g * (eps_prev ** 2) + beta_g * var_prev

    state_block[key_var] = var_t
    state_block[key_eps] = epsilon

    return var_t


# ---------------------------------------------------------------------------
# PEBBLES basket handler
# ---------------------------------------------------------------------------


def _trade_pebbles(
    *,
    depths: dict[str, OrderDepth],
    positions: dict[str, int],
    timestamp: int,
    state_block: dict[str, Any],
    mids_snapshot: dict[str, float | None],
) -> tuple[dict[str, list[Order]], dict[str, Any]]:
    """PEBBLES basket residual-reversion handler.

    If any mid is missing → abort all 5 legs (empty orders).
    EWM z-score warmup → hold (no entry/exit).
    Entry: |z| > ENTRY_Z → per-leg target = sign(z)·−1·max(MIN_SIZE, int(|z|·SCALE))
    Exit: |z| < EXIT_Z → target = 0
    Basket-wide circuit breaker: proportional scaling if any leg breaches limit−SAFETY_MARGIN.

    Returns (orders_dict, state_block).
    """
    state_block = _session_reset_if_needed(state_block, timestamp)

    # Build orders dict with empty lists for all legs
    orders: dict[str, list[Order]] = {p: [] for p in PEBBLES_PRODUCTS}

    # Read mids — abort all legs if any missing
    mids: list[float] = []
    for prod in PEBBLES_PRODUCTS:
        mid = mids_snapshot.get(prod)
        if mid is None:
            return orders, state_block
        mids.append(mid)

    # Compute residual and z-score
    residual = sum(mids) - BASKET_TARGET
    z = _ewm_zscore(residual, state_block, "pebbles", EWM_ALPHA)

    if z is None:
        # Warmup guard — hold
        return orders, state_block

    # Compute target per leg
    targets: dict[str, int] = {}
    abs_z = abs(z)
    sign_z = 1 if z > 0 else -1

    if abs_z > ENTRY_Z:
        raw_size = max(MIN_SIZE, int(abs_z * SCALE))
        # Negative sign: if basket overvalued (z > 0), we short the legs
        per_leg = sign_z * -1 * raw_size
        for prod in PEBBLES_PRODUCTS:
            limit = POSITION_LIMITS.get(prod, 80)
            per_leg_cap = limit // 5
            targets[prod] = max(-per_leg_cap, min(per_leg_cap, per_leg))
    elif abs_z < EXIT_Z:
        for prod in PEBBLES_PRODUCTS:
            targets[prod] = 0
    else:
        # Hold zone — keep current position
        for prod in PEBBLES_PRODUCTS:
            targets[prod] = positions.get(prod, 0)

    # Basket-wide circuit breaker
    max_abs_target = max(abs(t) for t in targets.values())
    if max_abs_target > 0:
        for prod in PEBBLES_PRODUCTS:
            limit = POSITION_LIMITS.get(prod, 80)
            if abs(targets[prod]) > limit - SAFETY_MARGIN:
                # Scale all targets proportionally
                scale = (limit - SAFETY_MARGIN) / max_abs_target
                for p2 in PEBBLES_PRODUCTS:
                    targets[p2] = int(targets[p2] * scale)
                break

    # Build orders: move from current position toward target
    # Post at spread edges (bid+1/ask-1) for better passive fill probability
    # On the real IMC exchange, these are top-of-book and get filled by takers
    for prod in PEBBLES_PRODUCTS:
        current = positions.get(prod, 0)
        target = targets[prod]
        delta = target - current
        if delta == 0:
            continue

        depth = depths[prod]
        bid, ask = _best_bid_ask(depth)
        if bid is None or ask is None:
            continue

        if delta > 0:
            # Buy: post at bid + 1 (top of book on bid side)
            price = bid + 1
            qty = delta
        else:
            # Sell: post at ask - 1 (top of book on ask side)
            price = ask - 1
            qty = delta

        if qty != 0:
            orders[prod].append(Order(prod, price, qty))

    return orders, state_block


# ---------------------------------------------------------------------------
# SNACKPACK pair handlers
# ---------------------------------------------------------------------------


def _trade_pair_cv(
    *,
    depths: dict[str, OrderDepth],
    positions: dict[str, int],
    timestamp: int,
    state_block: dict[str, Any],
    mids_snapshot: dict[str, float | None],
) -> tuple[dict[str, list[Order]], dict[str, Any]]:
    """CHOCOLATE/VANILLA pair handler.  HEDGE_RATIO = -1.041 (anti-correlated).

    spread = y_mid - HEDGE_RATIO * x_mid  (y=CHOCOLATE, x=VANILLA)
    EWM z-score with warmup guard (n<50 → hold).
    Entry |z|>ENTRY_Z, exit |z|<EXIT_Z, emergency |z|>EMERGENCY_EXIT_Z.
    z>2 → short CHOCOLATE, long VANILLA × 1.041.
    """
    HEDGE_RATIO = -1.041
    Y_PROD = "SNACKPACK_CHOCOLATE"
    X_PROD = "SNACKPACK_VANILLA"

    state_block = _session_reset_if_needed(state_block, timestamp)

    orders: dict[str, list[Order]] = {Y_PROD: [], X_PROD: []}

    # Read pair mids from snapshot; fallback to last-known mid
    y_mid = mids_snapshot.get(Y_PROD)
    x_mid = mids_snapshot.get(X_PROD)

    if y_mid is None:
        y_mid = state_block.get("pair_cv.last_mid_Y")
    else:
        state_block["pair_cv.last_mid_Y"] = y_mid

    if x_mid is None:
        x_mid = state_block.get("pair_cv.last_mid_X")
    else:
        state_block["pair_cv.last_mid_X"] = x_mid

    if y_mid is None or x_mid is None:
        # No mid at all — hold
        return orders, state_block

    # Compute spread and z-score
    spread = y_mid - HEDGE_RATIO * x_mid
    z = _ewm_zscore(spread, state_block, "pair_cv", EWM_ALPHA)

    if z is None:
        # Warmup guard — hold
        return orders, state_block

    y_pos = positions.get(Y_PROD, 0)
    x_pos = positions.get(X_PROD, 0)

    # Emergency exit: flatten both legs
    if abs(z) > EMERGENCY_EXIT_Z:
        targets = {Y_PROD: 0, X_PROD: 0}
    elif abs(z) > ENTRY_Z:
        sign_z = 1 if z > 0 else -1
        # z>2 → short CHOCOLATE (y), long VANILLA (x) × |hedge|
        # HEDGE_RATIO < 0 means anti-correlated: |HEDGE_RATIO| = 1.041
        y_target = sign_z * -1 * PAIR_MAX_POS  # short CHOCOLATE
        x_target = sign_z * 1 * int(round(abs(HEDGE_RATIO) * PAIR_MAX_POS))  # long VANILLA
        # Clamp to position limits
        y_limit = POSITION_LIMITS.get(Y_PROD, 80)
        x_limit = POSITION_LIMITS.get(X_PROD, 80)
        y_target = max(-y_limit, min(y_limit, y_target))
        x_target = max(-x_limit, min(x_limit, x_target))
        targets = {Y_PROD: y_target, X_PROD: x_target}
    elif abs(z) < EXIT_Z:
        targets = {Y_PROD: 0, X_PROD: 0}
    else:
        # Hold zone — keep current position
        targets = {Y_PROD: y_pos, X_PROD: x_pos}

    # Build orders: move from current position toward target
    # Post at spread edges (bid+1/ask-1) for passive fill probability
    for prod in (Y_PROD, X_PROD):
        current = positions.get(prod, 0)
        target = targets[prod]
        delta = target - current
        if delta == 0:
            continue

        depth = depths[prod]
        bid, ask = _best_bid_ask(depth)
        if bid is None or ask is None:
            continue

        if delta > 0:
            price = bid + 1
            qty = delta
        else:
            price = ask - 1
            qty = delta

        if qty != 0:
            orders[prod].append(Order(prod, price, qty))

    return orders, state_block


def _trade_pair_strawberry(
    *,
    depths: dict[str, OrderDepth],
    positions: dict[str, int],
    timestamp: int,
    state_block: dict[str, Any],
    mids_snapshot: dict[str, float | None],
) -> tuple[dict[str, list[Order]], dict[str, Any]]:
    """PISTACHIO/RASPBERRY/STRAWBERRY 3-product cluster handler.

    Two spreads:
      spread_ps = PISTACHIO_mid - PS_HEDGE * STRAWBERRY_mid  (PS_HEDGE = -0.228)
      spread_rs = RASPBERRY_mid - RS_HEDGE * STRAWBERRY_mid  (RS_HEDGE = -0.193)
    EWM z-score each; warmup guard (n<50 → hold).
    Entry/exit/emergency same thresholds as other handlers.
    STRAWBERRY net target = clamp(PS_contribution + RS_contribution, -PAIR_MAX_POS, +PAIR_MAX_POS).
    Emergency exit: any |z|>EMERGENCY_EXIT_Z → flatten all 3 legs.
    """
    PS_HEDGE = -0.228
    RS_HEDGE = -0.193
    P_PROD = "SNACKPACK_PISTACHIO"
    R_PROD = "SNACKPACK_RASPBERRY"
    S_PROD = "SNACKPACK_STRAWBERRY"

    state_block = _session_reset_if_needed(state_block, timestamp)

    orders: dict[str, list[Order]] = {P_PROD: [], R_PROD: [], S_PROD: []}

    # Read mids from snapshot; fallback to last-known
    p_mid = mids_snapshot.get(P_PROD)
    r_mid = mids_snapshot.get(R_PROD)
    s_mid = mids_snapshot.get(S_PROD)

    if p_mid is None:
        p_mid = state_block.get("pair_straw.last_mid_P")
    else:
        state_block["pair_straw.last_mid_P"] = p_mid

    if r_mid is None:
        r_mid = state_block.get("pair_straw.last_mid_R")
    else:
        state_block["pair_straw.last_mid_R"] = r_mid

    if s_mid is None:
        s_mid = state_block.get("pair_straw.last_mid_S")
    else:
        state_block["pair_straw.last_mid_S"] = s_mid

    if p_mid is None or r_mid is None or s_mid is None:
        return orders, state_block

    # Compute spreads and z-scores
    spread_ps = p_mid - PS_HEDGE * s_mid
    spread_rs = r_mid - RS_HEDGE * s_mid

    z_ps = _ewm_zscore(spread_ps, state_block, "pair_straw.ps", EWM_ALPHA)
    z_rs = _ewm_zscore(spread_rs, state_block, "pair_straw.rs", EWM_ALPHA)

    if z_ps is None or z_rs is None:
        # Warmup guard — hold
        return orders, state_block

    p_pos = positions.get(P_PROD, 0)
    r_pos = positions.get(R_PROD, 0)
    s_pos = positions.get(S_PROD, 0)

    # Emergency exit: any |z|>EMERGENCY_EXIT_Z → flatten all 3 legs
    if abs(z_ps) > EMERGENCY_EXIT_Z or abs(z_rs) > EMERGENCY_EXIT_Z:
        targets = {P_PROD: 0, R_PROD: 0, S_PROD: 0}
    else:
        # Compute individual leg targets
        # PS spread: z>2 → short PISTACHIO, long STRAWBERRY × |PS_HEDGE|
        p_target = p_pos
        s_contribution_ps = 0
        if abs(z_ps) > ENTRY_Z:
            sign_ps = 1 if z_ps > 0 else -1
            p_target = sign_ps * -1 * PAIR_MAX_POS  # short PISTACHIO
            s_contribution_ps = sign_ps * 1 * int(round(abs(PS_HEDGE) * PAIR_MAX_POS))  # long STRAWBERRY
        elif abs(z_ps) < EXIT_Z:
            p_target = 0
            s_contribution_ps = 0

        # RS spread: z>2 → short RASPBERRY, long STRAWBERRY × |RS_HEDGE|
        r_target = r_pos
        s_contribution_rs = 0
        if abs(z_rs) > ENTRY_Z:
            sign_rs = 1 if z_rs > 0 else -1
            r_target = sign_rs * -1 * PAIR_MAX_POS  # short RASPBERRY
            s_contribution_rs = sign_rs * 1 * int(round(abs(RS_HEDGE) * PAIR_MAX_POS))  # long STRAWBERRY
        elif abs(z_rs) < EXIT_Z:
            r_target = 0
            s_contribution_rs = 0

        # STRAWBERRY net target clamped to [-PAIR_MAX_POS, +PAIR_MAX_POS]
        s_target = max(-PAIR_MAX_POS, min(PAIR_MAX_POS, s_contribution_ps + s_contribution_rs))

        # Clamp individual legs to position limits
        p_limit = POSITION_LIMITS.get(P_PROD, 80)
        r_limit = POSITION_LIMITS.get(R_PROD, 80)
        s_limit = POSITION_LIMITS.get(S_PROD, 80)
        p_target = max(-p_limit, min(p_limit, p_target))
        r_target = max(-r_limit, min(r_limit, r_target))
        s_target = max(-s_limit, min(s_limit, s_target))

        targets = {P_PROD: p_target, R_PROD: r_target, S_PROD: s_target}

    # Build orders: move from current position toward target
    # Post at spread edges (bid+1/ask-1) for passive fill probability
    for prod in (P_PROD, R_PROD, S_PROD):
        current = positions.get(prod, 0)
        target = targets[prod]
        delta = target - current
        if delta == 0:
            continue

        depth = depths[prod]
        bid, ask = _best_bid_ask(depth)
        if bid is None or ask is None:
            continue

        if delta > 0:
            price = bid + 1
            qty = delta
        else:
            price = ask - 1
            qty = delta

        if qty != 0:
            orders[prod].append(Order(prod, price, qty))

    return orders, state_block


# ---------------------------------------------------------------------------
# Quote-skew MM (4 ACF+ARCH products)
# ---------------------------------------------------------------------------


def _trade_quote_skew_mm(
    *,
    depth: OrderDepth,
    position: int,
    timestamp: int,
    state_block: dict[str, Any],
    product_name: str,
) -> list[Order]:
    """Quote-skew market-maker for ACF+ARCH products.

    Bid-ask bounce filter: skew only if |ret| > 0.5*spread OR 2+ consecutive
    same-direction ticks.  GARCH(1,1)-informed base width with 50% widening
    when σ²_t > 1.44×σ²_uncond.  Skew = 1 tick in confirmed direction.
    Qty 1–2 lots, respecting position limit.
    """
    state_block = _session_reset_if_needed(state_block, timestamp)
    orders: list[Order] = []

    prefix = f"skew_{product_name}"
    limit = POSITION_LIMITS.get(product_name, 80)

    bid, ask = _best_bid_ask(depth)
    if bid is None or ask is None:
        return orders

    mid = (bid + ask) / 2.0
    spread = ask - bid

    # --- Raw return and bounce filter ---
    prev_mid = state_block.get(f"{prefix}.prev_mid")
    if prev_mid is None:
        # First tick: just record and exit with basic quotes
        state_block[f"{prefix}.prev_mid"] = mid
        state_block[f"{prefix}.prev_tick_dir"] = 0
        # Emit basic 2-lot quotes at bid+1 / ask-1
        if position < limit:
            orders.append(Order(product_name, bid + 1, min(2, limit - position)))
        if position > -limit:
            orders.append(Order(product_name, ask - 1, -min(2, limit + position)))
        return orders

    raw_return = mid - prev_mid
    state_block[f"{prefix}.prev_mid"] = mid

    # Tick direction: +1=up, -1=down, 0=flat
    tick_dir = 1 if raw_return > 0 else (-1 if raw_return < 0 else 0)
    prev_tick_dir = state_block.get(f"{prefix}.prev_tick_dir", 0)

    # Bounce filter: confirm if |ret| > 0.5*spread OR 2+ consecutive same dir
    confirmed = False
    if spread > 0 and abs(raw_return) > 0.5 * spread:
        confirmed = True
    if tick_dir != 0 and tick_dir == prev_tick_dir:
        confirmed = True

    state_block[f"{prefix}.prev_tick_dir"] = tick_dir

    # --- GARCH(1,1) width adjustment ---
    garch_p = GARCH_PARAMS[product_name]
    sigma2_t = _garch_update(
        raw_return, state_block, prefix,
        garch_p["alpha_g"], garch_p["beta_g"], garch_p["sigma2_uncond"],
    )

    base_width = max(2, int(spread * 0.4))
    if sigma2_t > 1.44 * garch_p["sigma2_uncond"]:
        base_width = int(base_width * 1.5)

    bid_price = int(mid) - base_width
    ask_price = int(mid) + base_width

    # --- Apply skew if confirmed ---
    if confirmed and tick_dir != 0:
        if tick_dir < 0:
            # Confirmed down-tick → bid more aggressively
            bid_price += 1
        else:
            # Confirmed up-tick → ask more aggressively
            ask_price -= 1

    # --- Emit orders ---
    buy_qty = min(2, limit - position)
    sell_qty = min(2, limit + position)

    if buy_qty > 0:
        orders.append(Order(product_name, bid_price, buy_qty))
    if sell_qty > 0:
        orders.append(Order(product_name, ask_price, -sell_qty))

    return orders


# ---------------------------------------------------------------------------
# Vol-adapted MM (6 ARCH-only products)
# ---------------------------------------------------------------------------


def _trade_vol_mm(
    *,
    depth: OrderDepth,
    position: int,
    timestamp: int,
    state_block: dict[str, Any],
    product_name: str,
    directional_target: int = 0,
) -> list[Order]:
    """Vol-adapted market-maker for ARCH-only products.

    GARCH(1,1) width adjustment (same logic as skew MM). No directional skew.
    Liquidity supplement: always quotes at mid +/- GARCH width.
    If directional_target > 0, only buy-side quotes (support execution).
    If directional_target < 0, only sell-side quotes.
    If directional_target == 0, both sides.
    Inventory management: when heavily positioned, flatten.
    """
    state_block = _session_reset_if_needed(state_block, timestamp)
    orders: list[Order] = []

    prefix = f"mm_{product_name}"
    limit = POSITION_LIMITS.get(product_name, 80)

    bid, ask = _best_bid_ask(depth)
    if bid is None or ask is None:
        return orders

    mid = (bid + ask) / 2.0
    spread = ask - bid

    # --- GARCH(1,1) width adjustment ---
    prev_mid = state_block.get(f"{prefix}.prev_mid")
    raw_return = 0.0
    if prev_mid is not None:
        raw_return = mid - prev_mid
    state_block[f"{prefix}.prev_mid"] = mid

    garch_p = GARCH_PARAMS[product_name]
    sigma2_t = _garch_update(
        raw_return, state_block, prefix,
        garch_p["alpha_g"], garch_p["beta_g"], garch_p["sigma2_uncond"],
    )

    base_width = max(2, int(spread * 0.4))
    if sigma2_t > 1.44 * garch_p["sigma2_uncond"]:
        base_width = int(base_width * 1.5)

    bid_price = int(mid) - base_width
    ask_price = int(mid) + base_width

    # --- Inventory management ---
    abs_pos = abs(position)

    if abs_pos > limit // 2:
        # Heavily positioned: only quote the side that reduces position
        if position > 0:
            sell_qty = min(2, limit + position)
            if sell_qty > 0:
                orders.append(Order(product_name, ask_price - 1, -sell_qty))
        else:
            buy_qty = min(2, limit - position)
            if buy_qty > 0:
                orders.append(Order(product_name, bid_price + 1, buy_qty))
        return orders
    elif abs_pos > limit // 3:
        # Moderately positioned: shift 2 ticks away, size 1
        if position > 0:
            bid_price += 2
            ask_price += 2
        else:
            bid_price -= 2
            ask_price -= 2
        size = 1
    elif abs_pos > limit // 6:
        # Lightly positioned: shift 1 tick away
        if position > 0:
            bid_price += 1
            ask_price += 1
        else:
            bid_price -= 1
            ask_price -= 1
        size = 2
    else:
        size = 2

    # --- Liquidity supplement: suppress opposite side per directional_target ---
    buy_qty = min(size, limit - position)
    sell_qty = min(size, limit + position)

    if directional_target > 0:
        if buy_qty > 0:
            orders.append(Order(product_name, bid_price, buy_qty))
    elif directional_target < 0:
        if sell_qty > 0:
            orders.append(Order(product_name, ask_price, -sell_qty))
    else:
        if buy_qty > 0:
            orders.append(Order(product_name, bid_price, buy_qty))
        if sell_qty > 0:
            orders.append(Order(product_name, ask_price, -sell_qty))

    return orders


# ---------------------------------------------------------------------------
# Pure MM (IID products)
# ---------------------------------------------------------------------------


def _trade_pure_mm(
    *,
    depth: OrderDepth,
    position: int,
    timestamp: int,
    state_block: dict[str, Any],
    product_name: str,
) -> list[Order]:
    """Pure market-maker for IID products. Spread-capture with inventory management.

    Always quotes at spread edges (bid+1 / ask-1) to minimize adverse selection.
    Inventory management:
    - |pos| > limit/6: shift 1 tick away from position
    - |pos| > limit/3: reduce size to 1 lot, shift 2 ticks
    - |pos| > limit/2: only quote the side that reduces position (flatten)
    """
    orders: list[Order] = []

    bid, ask = _best_bid_ask(depth)
    if bid is None or ask is None:
        return orders

    limit = POSITION_LIMITS.get(product_name, 80)
    spread = ask - bid
    mid = (bid + ask) / 2.0

    # Always quote at spread edges — never deep inside the spread
    my_bid = bid + 1
    my_ask = ask - 1

    # Inventory skew: shift quotes away from accumulated position
    abs_pos = abs(position)

    if abs_pos > limit // 2:
        # Heavily positioned: only quote the side that reduces position
        if position > 0:
            # Long: only sell to flatten
            sell_qty = min(2, limit + position)
            if sell_qty > 0:
                orders.append(Order(product_name, my_ask - 1, -sell_qty))
            state_block["pure_mm.last_timestamp"] = timestamp
            return orders
        else:
            # Short: only buy to flatten
            buy_qty = min(2, limit - position)
            if buy_qty > 0:
                orders.append(Order(product_name, my_bid + 1, buy_qty))
            state_block["pure_mm.last_timestamp"] = timestamp
            return orders
    elif abs_pos > limit // 3:
        # Moderately positioned: shift 2 ticks away, reduce size to 1
        if position > 0:
            my_bid += 2
            my_ask += 2
        else:
            my_bid -= 2
            my_ask -= 2
        size = 1
    elif abs_pos > limit // 6:
        # Lightly positioned: shift 1 tick away
        if position > 0:
            my_bid += 1
            my_ask += 1
        else:
            my_bid -= 1
            my_ask -= 1
        size = 2
    else:
        size = 2

    buy_qty = min(size, limit - position)
    sell_qty = min(size, limit + position)

    if buy_qty > 0:
        orders.append(Order(product_name, my_bid, buy_qty))
    if sell_qty > 0:
        orders.append(Order(product_name, my_ask, -sell_qty))

    state_block["pure_mm.last_timestamp"] = timestamp
    return orders


# ---------------------------------------------------------------------------
# Product handler dispatch map
# ---------------------------------------------------------------------------

# All explicitly-assigned products. Products NOT in this dict at runtime
# are dispatched to pure_mm.
DIRECTIONAL_PRODUCTS: set[str] = set(PEBBLES_PRODUCTS) | set(SNACKPACK_CV_PRODUCTS) | set(SNACKPACK_STRAWBERRY_PRODUCTS)

VOL_MM_SET: set[str] = set(VOL_MM_PRODUCTS)
SKEW_SET: set[str] = set(SKEW_PRODUCTS)


def _handler_for(product: str) -> str:
    """Determine which handler a product gets at runtime.

    Priority: directional > vol_mm > quote_skew_mm > pure_mm.
    """
    if product in DIRECTIONAL_PRODUCTS:
        return "directional"
    if product in VOL_MM_SET:
        return "vol_mm"
    if product in SKEW_SET:
        return "quote_skew_mm"
    return "pure_mm"


PRODUCT_HANDLERS: dict[str, str] = {
    # Directional products — dispatched via their dedicated multi-product handlers
    **{p: "directional" for p in PEBBLES_PRODUCTS},
    **{p: "directional" for p in SNACKPACK_CV_PRODUCTS},
    **{p: "directional" for p in SNACKPACK_STRAWBERRY_PRODUCTS},
    # Quote-skew MM products
    **{p: "quote_skew_mm" for p in SKEW_PRODUCTS},
    # Vol-MM products (6 products; note 5 PEBBLES + SNACKPACK_STRAWBERRY are dual-handler)
    **{p: "vol_mm" for p in VOL_MM_PRODUCTS},
    # Remaining products dispatched to pure_mm at runtime via _handler_for()
}


class Trader:
    """R5 Tier 1 trading strategy.

    run() dispatches to namespace-isolated handlers, runs cross-handler
    pre-flight, and returns (orders_dict, 0, traderData).
    """

    def run(self, state: TradingState) -> tuple[dict[str, list[Order]], int, str]:
        # --- 1. Load state from traderData ---
        if state.traderData:
            try:
                model: dict[str, Any] = json.loads(state.traderData)
                if not isinstance(model, dict):
                    model = {}
            except (ValueError, TypeError):
                model = {}
        else:
            model = {}

        # --- 2. Pre-pass: compute SnapshotEntry for every product ---
        mids_snapshot: dict[str, float | None] = {}
        for symbol, depth in state.order_depths.items():
            bb, ba = _best_bid_ask(depth)
            if bb is not None and ba is not None:
                mids_snapshot[symbol] = (bb + ba) / 2.0
            else:
                mids_snapshot[symbol] = None
        model["_snapshot"] = {
            sym: ("actual" if mid is not None else "missing", mid,
                  *_best_bid_ask(state.order_depths[sym]))
            for sym, mid in mids_snapshot.items()
        }

        # Directional target deltas per product (populated by directional handlers)
        directional_deltas: dict[str, int] = {}
        # Final orders accumulator
        all_orders: dict[str, list[Order]] = {}

        # --- 3. Directional handler pass ---
        # PEBBLES basket
        try:
            pebbles_depths = {p: state.order_depths.get(p, OrderDepth()) for p in PEBBLES_PRODUCTS}
            pebbles_positions = {p: int(state.position.get(p, 0)) for p in PEBBLES_PRODUCTS}
            pebbles_state = dict(model.get("pebbles", {}))
            pebbles_orders, pebbles_state = _trade_pebbles(
                depths=pebbles_depths,
                positions=pebbles_positions,
                timestamp=state.timestamp,
                state_block=pebbles_state,
                mids_snapshot=mids_snapshot,
            )
            model["pebbles"] = pebbles_state
            for p in PEBBLES_PRODUCTS:
                all_orders[p] = pebbles_orders.get(p, [])
                current_pos = int(state.position.get(p, 0))
                target_pos = sum(o.quantity for o in all_orders[p]) + current_pos
                directional_deltas[p] = target_pos - current_pos
        except Exception:  # noqa: BLE001
            for p in PEBBLES_PRODUCTS:
                all_orders[p] = []
                directional_deltas[p] = 0

        # SNACKPACK CHOCOLATE/VANILLA pair
        try:
            cv_depths = {p: state.order_depths.get(p, OrderDepth()) for p in SNACKPACK_CV_PRODUCTS}
            cv_positions = {p: int(state.position.get(p, 0)) for p in SNACKPACK_CV_PRODUCTS}
            cv_state = dict(model.get("pair_cv", {}))
            cv_orders, cv_state = _trade_pair_cv(
                depths=cv_depths,
                positions=cv_positions,
                timestamp=state.timestamp,
                state_block=cv_state,
                mids_snapshot=mids_snapshot,
            )
            model["pair_cv"] = cv_state
            for p in SNACKPACK_CV_PRODUCTS:
                all_orders[p] = cv_orders.get(p, [])
                current_pos = int(state.position.get(p, 0))
                target_pos = sum(o.quantity for o in all_orders[p]) + current_pos
                directional_deltas[p] = target_pos - current_pos
        except Exception:  # noqa: BLE001
            for p in SNACKPACK_CV_PRODUCTS:
                all_orders[p] = []
                directional_deltas[p] = 0

        # SNACKPACK PISTACHIO/RASPBERRY/STRAWBERRY cluster
        try:
            straw_depths = {p: state.order_depths.get(p, OrderDepth()) for p in SNACKPACK_STRAWBERRY_PRODUCTS}
            straw_positions = {p: int(state.position.get(p, 0)) for p in SNACKPACK_STRAWBERRY_PRODUCTS}
            straw_state = dict(model.get("pair_straw", {}))
            straw_orders, straw_state = _trade_pair_strawberry(
                depths=straw_depths,
                positions=straw_positions,
                timestamp=state.timestamp,
                state_block=straw_state,
                mids_snapshot=mids_snapshot,
            )
            model["pair_straw"] = straw_state
            for p in SNACKPACK_STRAWBERRY_PRODUCTS:
                all_orders[p] = straw_orders.get(p, [])
                current_pos = int(state.position.get(p, 0))
                target_pos = sum(o.quantity for o in all_orders[p]) + current_pos
                directional_deltas[p] = target_pos - current_pos
        except Exception:  # noqa: BLE001
            for p in SNACKPACK_STRAWBERRY_PRODUCTS:
                all_orders[p] = []
                directional_deltas[p] = 0

        # --- 4. Cross-handler position limit pre-flight ---
        # Find the worst projected position; if any product breaches limit-SAFETY_MARGIN,
        # scale ALL directional deltas proportionally so the worst becomes exactly limit-SAFETY_MARGIN.
        worst_ratio = 0.0
        for product, delta in directional_deltas.items():
            current_pos = int(state.position.get(product, 0))
            limit = POSITION_LIMITS.get(product, 80)
            max_allowed = limit - SAFETY_MARGIN
            projected = abs(current_pos + delta)
            if max_allowed > 0 and projected > max_allowed:
                ratio = projected / max_allowed
                if ratio > worst_ratio:
                    worst_ratio = ratio

        if worst_ratio > 1.0:
            # Scale ALL deltas by 1/worst_ratio so the worst becomes exactly max_allowed
            scale = 1.0 / worst_ratio
            for product in list(directional_deltas.keys()):
                directional_deltas[product] = int(directional_deltas[product] * scale)

        # --- 5. Quote-skew handler pass ---
        for product in SKEW_PRODUCTS:
            depth = state.order_depths.get(product)
            if depth is None:
                all_orders[product] = []
                continue
            try:
                state_key = f"skew_{product}"
                skew_state = dict(model.get(state_key, {}))
                skew_orders = _trade_quote_skew_mm(
                    depth=depth,
                    position=int(state.position.get(product, 0)),
                    timestamp=state.timestamp,
                    state_block=skew_state,
                    product_name=product,
                )
                model[state_key] = skew_state
                all_orders[product] = skew_orders
            except Exception:  # noqa: BLE001
                all_orders[product] = []

        # --- 6. Vol-MM handler pass (receives post-pre-flight directional targets) ---
        for product in VOL_MM_PRODUCTS:
            depth = state.order_depths.get(product)
            if depth is None:
                all_orders.setdefault(product, [])
                continue
            try:
                state_key = f"mm_{product}"
                vol_state = dict(model.get(state_key, {}))
                # directional_target from pre-flight results (0 if no directional handler)
                dir_target = directional_deltas.get(product, 0)
                vol_orders = _trade_vol_mm(
                    depth=depth,
                    position=int(state.position.get(product, 0)),
                    timestamp=state.timestamp,
                    state_block=vol_state,
                    product_name=product,
                    directional_target=dir_target,
                )
                model[state_key] = vol_state
                # Vol-MM contributes zero target deltas — only quotes
                # Merge with any existing directional orders
                if product in all_orders:
                    all_orders[product] = all_orders[product] + vol_orders
                else:
                    all_orders[product] = vol_orders
            except Exception:  # noqa: BLE001
                all_orders.setdefault(product, [])

        # --- 7. Pure MM handler pass ---
        for symbol in state.order_depths:
            handler = _handler_for(symbol)
            if handler != "pure_mm":
                continue  # already handled above
            depth = state.order_depths[symbol]
            try:
                state_key = f"pure_{symbol}"
                pure_state = dict(model.get(state_key, {}))
                pure_orders = _trade_pure_mm(
                    depth=depth,
                    position=int(state.position.get(symbol, 0)),
                    timestamp=state.timestamp,
                    state_block=pure_state,
                    product_name=symbol,
                )
                model[state_key] = pure_state
                all_orders[symbol] = pure_orders
            except Exception:  # noqa: BLE001
                all_orders[symbol] = []

        # --- 8. Build final orders dict ---
        # (already accumulated in all_orders)

        # --- 9. Fail-safe position limit guards per product ---
        for product, orders_list in all_orders.items():
            limit = POSITION_LIMITS.get(product, 80)
            current_pos = int(state.position.get(product, 0))
            net_qty = sum(o.quantity for o in orders_list)
            projected_pos = current_pos + net_qty
            if abs(projected_pos) > limit:
                # Clamp: scale down all order quantities proportionally
                if abs(net_qty) > 0:
                    max_net = limit - abs(current_pos) if net_qty > 0 else -(limit - abs(current_pos))
                    # Ensure we don't exceed limit in the net direction
                    if current_pos >= 0 and projected_pos > limit:
                        max_net = limit - current_pos
                    elif current_pos <= 0 and projected_pos < -limit:
                        max_net = -limit - current_pos
                    else:
                        max_net = net_qty
                    # Scale all orders
                    if net_qty != 0 and max_net != net_qty:
                        scale = max_net / net_qty if net_qty != 0 else 1.0
                        all_orders[product] = [
                            Order(o.symbol, o.price, int(o.quantity * scale))
                            for o in orders_list if int(o.quantity * scale) != 0
                        ]

        # --- 10. Persist namespace-isolated state to traderData ---
        # Strip _snapshot from persisted state (too large, not needed across ticks)
        persist = {k: v for k, v in model.items() if k != "_snapshot"}
        trader_data = json.dumps(persist, separators=(",", ":"))

        # --- 11. Return (orders_dict, 0, traderData) ---
        return all_orders, 0, trader_data


