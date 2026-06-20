"""Sample strategy: options IV-scalping scaffold (R3-ready).

A minimal but complete options trading strategy that:
  1. Builds an option chain snapshot every tick
  2. Fits a quadratic smile to IV vs moneyness
  3. Computes residuals (actual IV - fitted IV)
  4. Opens positions when |residual| > threshold (mean-reversion bet)
  5. Closes when residual reverts below a tighter threshold

This is intentionally simple — no delta hedging, no greeks-based position
sizing, no term-structure awareness.  Those layers are added by the
full pipeline in ``options-todolist.md``.  Use this as the starting
point for option-strategy development.

Usage:
    suite run src/strategy/samples/options_scaffold.py 3 0

Prerequisites:
    - R3 data must contain option symbols and an underlying symbol.
    - OPTION_SYMBOLS and OPTION_UNDERLYING must be populated after the drop.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.core.models import Order, TradingState
from src.strategy.base import (
    BaseTrader,
    best_bid_ask,
    load_state,
    save_state,
    session_reset_if_needed,
)

# ---------------------------------------------------------------------------
# Configuration — populate after R3 data drop
# ---------------------------------------------------------------------------

OPTION_SYMBOLS: tuple[str, ...] = (
    "VEV_4000",
    "VEV_4500",
    "VEV_5000",
    "VEV_5100",
    "VEV_5200",
    "VEV_5300",
    "VEV_5400",
    "VEV_5500",
    "VEV_6000",
    "VEV_6500",
)
OPTION_UNDERLYING = "VELVETFRUIT_EXTRACT"
OPTION_POSITION_LIMIT = 300

# Scalping thresholds
IV_OPEN_THRESHOLD = 3.0      # |z-score| to open
IV_CLOSE_THRESHOLD = 1.0     # |z-score| to close

# Smile fit
SMILE_POLY_DEGREE = 2        # quadratic fit
SMILE_MIN_R2 = 0.5           # degrade to no-trade if fit quality is poor
DEV_EMA_WINDOW = 200         # ticks for EMA of residual std-dev
DEV_WARMUP_TICKS = 500       # no trades before this tick count
MIN_ABS_DEV_FLOOR = 0.5      # prevents division-by-zero in z-score

DAYS_PER_YEAR = 250
OPTION_EXPIRY_DAY = 5
DAY_LENGTH_TS = 1_000_000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_option_symbol(symbol: str) -> tuple[str, int, str] | None:
    """Parse ``UNDERLYING_STRIKE_SIDE`` into (underlying, strike, side).

    Expected generic format: ``ASH_10000_CALL`` or ``ASH_10000_PUT``.
    R3 VEV products use ``VEV_<strike>`` and are call vouchers on
    ``VELVETFRUIT_EXTRACT``.
    Returns None if the symbol does not match the pattern.
    """
    if symbol.startswith("VEV_"):
        try:
            return OPTION_UNDERLYING, int(symbol.split("_")[-1]), "CALL"
        except ValueError:
            return None

    parts = symbol.split("_")
    if len(parts) < 3:
        return None
    side = parts[-1].upper()
    if side not in ("CALL", "PUT"):
        return None
    try:
        strike = int(parts[-2])
    except ValueError:
        return None
    underlying = "_".join(parts[:-2])
    return underlying, strike, side


def _moneyness(strike: int, underlying_mid: float) -> float:
    """Log-moneyness: ln(K / S)."""
    if underlying_mid <= 0:
        return 0.0
    return math.log(strike / underlying_mid)


def _fit_smile(
    moneyness: list[float],
    ivs: list[float],
    degree: int = 2,
) -> tuple[np.ndarray, float]:
    """Fit a polynomial to IV vs moneyness.

    Returns ``(coefficients, r_squared)``.  If there are too few points
    or the fit is singular, returns ``(zeros, 0.0)``.
    """
    if len(moneyness) < degree + 1:
        return np.zeros(degree + 1), 0.0

    x = np.array(moneyness)
    y = np.array(ivs)

    # Filter NaNs
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    if len(x) < degree + 1:
        return np.zeros(degree + 1), 0.0

    coeffs = np.polyfit(x, y, degree)
    pred = np.polyval(coeffs, x)
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return coeffs, float(r2)


def _black_scholes_iv(
    price: float,
    S: float,
    K: int,
    T: float,
    r: float = 0.0,
    side: str = "CALL",
) -> float:
    """Bisection-method implied vol from mid price.

    This is a naive reference implementation.  For production, use a
    faster root-finder (Newton-Raphson with Vega) or pre-computed tables.
    """
    if T <= 0 or price <= 0 or S <= 0:
        return 0.0

    lo, hi = 0.001, 2.0
    for _ in range(50):
        mid = (lo + hi) / 2.0
        th = _bs_price(S, K, T, r, mid, side)
        if th > price:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-6:
            break
    return (lo + hi) / 2.0


def _bs_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    side: str,
) -> float:
    """Black-Scholes price (naive, for IV inversion only)."""
    if T <= 0 or sigma <= 0:
        return max(0.0, S - K) if side == "CALL" else max(0.0, K - S)

    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)

    nd1 = 0.5 * (1.0 + math.erf(d1 / math.sqrt(2.0)))
    nd2 = 0.5 * (1.0 + math.erf(d2 / math.sqrt(2.0)))

    if side == "CALL":
        return S * nd1 - K * math.exp(-r * T) * nd2
    else:
        return K * math.exp(-r * T) * (1.0 - nd2) - S * (1.0 - nd1)


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------

class Trader(BaseTrader):
    """Options IV-scalping scaffold.

    Steps per tick:
      1. Snapshot the option chain (parse symbols, compute mids, invert IV).
      2. Fit a quadratic smile to IV vs moneyness.
      3. Compute residuals = actual IV - fitted IV.
      4. Maintain an EMA of residual standard deviation (z-score denominator).
      5. Open when |z| > ``IV_OPEN_THRESHOLD``.
      6. Close when |z| < ``IV_CLOSE_THRESHOLD``.

    State persisted in ``traderData``:
      - ``residual_ema_var`` — EMA of squared residuals
      - ``tick_count`` — ticks since warmup
      - ``positions`` — map of symbol -> qty
    """

    def run(self, state: TradingState) -> dict[str, list[Order]]:
        state_dict = load_state(state.traderData)
        state_dict = session_reset_if_needed(state_dict, state.timestamp)

        tick_count = state_dict.get("tick_count", 0) + 1
        state_dict["tick_count"] = tick_count

        # -------------------------------------------------------------------
        # 1. Identify option symbols in the current state
        # -------------------------------------------------------------------
        option_symbols = [
            sym for sym in state.order_depths.keys()
            if _parse_option_symbol(sym) is not None
        ]
        if not option_symbols:
            state_dict["last_timestamp"] = state.timestamp
            state.traderData = save_state(state_dict)
            return {}

        # -------------------------------------------------------------------
        # 2. Find underlying mid
        # -------------------------------------------------------------------
        underlying_mid: float | None = None
        if OPTION_UNDERLYING and OPTION_UNDERLYING in state.order_depths:
            bid, ask = best_bid_ask(state.order_depths[OPTION_UNDERLYING])
            if bid is not None and ask is not None:
                underlying_mid = (bid + ask) / 2.0

        if underlying_mid is None:
            # Fallback: use the first option's mid as a proxy (degraded)
            first = option_symbols[0]
            bid, ask = best_bid_ask(state.order_depths[first])
            if bid is not None and ask is not None:
                # Rough proxy — not accurate but prevents total failure
                underlying_mid = (bid + ask) / 2.0
            else:
                state_dict["last_timestamp"] = state.timestamp
                state.traderData = save_state(state_dict)
                return {}

        # -------------------------------------------------------------------
        # 3. Build chain snapshot: IV per strike
        # -------------------------------------------------------------------
        moneyness_list: list[float] = []
        iv_list: list[float] = []
        symbol_meta: dict[str, dict[str, Any]] = {}

        day = state.timestamp // DAY_LENGTH_TS
        tte = max(OPTION_EXPIRY_DAY - day, 0) / DAYS_PER_YEAR

        for sym in option_symbols:
            parsed = _parse_option_symbol(sym)
            if parsed is None:
                continue
            _underlying, strike, side = parsed

            depth = state.order_depths[sym]
            bid, ask = best_bid_ask(depth)
            if bid is None or ask is None:
                continue

            mid = (bid + ask) / 2.0
            iv = _black_scholes_iv(mid, underlying_mid, strike, tte, side=side)
            mn = _moneyness(strike, underlying_mid)

            moneyness_list.append(mn)
            iv_list.append(iv)
            symbol_meta[sym] = {
                "strike": strike,
                "side": side,
                "mid": mid,
                "bid": bid,
                "ask": ask,
                "iv": iv,
                "moneyness": mn,
            }

        if len(moneyness_list) < SMILE_POLY_DEGREE + 1:
            state_dict["last_timestamp"] = state.timestamp
            state.traderData = save_state(state_dict)
            return {}

        # -------------------------------------------------------------------
        # 4. Fit smile and compute residuals
        # -------------------------------------------------------------------
        coeffs, r2 = _fit_smile(moneyness_list, iv_list, degree=SMILE_POLY_DEGREE)

        if r2 < SMILE_MIN_R2:
            # Degrade to no-trade when the smile is broken
            state_dict["last_timestamp"] = state.timestamp
            state.traderData = save_state(state_dict)
            return {}

        residuals: dict[str, float] = {}
        for sym, meta in symbol_meta.items():
            fitted_iv = float(np.polyval(coeffs, meta["moneyness"]))
            residuals[sym] = meta["iv"] - fitted_iv

        # -------------------------------------------------------------------
        # 5. Update EMA of residual variance
        # -------------------------------------------------------------------
        if residuals:
            sq_mean = sum(r ** 2 for r in residuals.values()) / len(residuals)
            prev_var = state_dict.get("residual_ema_var", sq_mean)
            alpha = 2.0 / (DEV_EMA_WINDOW + 1)
            ema_var = alpha * sq_mean + (1.0 - alpha) * prev_var
            state_dict["residual_ema_var"] = ema_var
        else:
            ema_var = state_dict.get("residual_ema_var", MIN_ABS_DEV_FLOOR ** 2)

        std_dev = math.sqrt(ema_var) if ema_var > 0 else MIN_ABS_DEV_FLOOR
        std_dev = max(std_dev, MIN_ABS_DEV_FLOOR)

        # -------------------------------------------------------------------
        # 6. Trading logic
        # -------------------------------------------------------------------
        orders: dict[str, list[Order]] = {}
        if tick_count < DEV_WARMUP_TICKS:
            state_dict["last_timestamp"] = state.timestamp
            state.traderData = save_state(state_dict)
            return {}

        for sym, meta in symbol_meta.items():
            res = residuals[sym]
            z = res / std_dev
            pos = state.position.get(sym, 0)

            sym_orders: list[Order] = []

            # Open: residual is large → bet on reversion
            if abs(z) > IV_OPEN_THRESHOLD and pos == 0:
                if z > 0:
                    # IV too high → sell (bet it comes down)
                    qty = min(10, OPTION_POSITION_LIMIT)
                    if qty > 0:
                        sym_orders.append(Order(sym, meta["bid"], -qty))
                else:
                    # IV too low → buy (bet it goes up)
                    qty = min(10, OPTION_POSITION_LIMIT)
                    if qty > 0:
                        sym_orders.append(Order(sym, meta["ask"], qty))

            # Close: residual reverted → take profit
            elif abs(z) < IV_CLOSE_THRESHOLD and pos != 0:
                if pos > 0:
                    qty = min(pos, 10)
                    sym_orders.append(Order(sym, meta["bid"], -qty))
                elif pos < 0:
                    qty = min(-pos, 10)
                    sym_orders.append(Order(sym, meta["ask"], qty))

            if sym_orders:
                orders[sym] = sym_orders

        state_dict["last_timestamp"] = state.timestamp
        state.traderData = save_state(state_dict)
        return orders
