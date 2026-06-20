"""Multi-method fair value estimation from orderbook depth.

Methods:
    simple_mid       — best bid/ask midpoint
    max_volume_wall  — max-volume level per side
    advanced_depth   — slide + gap-filtered VWAP + depth scaling + crossed guard
    volume_spike     — z-score wall detection
"""

from __future__ import annotations

import math

from src.core.models import OrderDepth, TradingState
from src.core.models_ext import FairValue, FVMethod


def _sorted_bids(od: OrderDepth) -> list[tuple[int, int]]:
    """Return bid levels sorted descending by price: [(price, vol), ...]."""
    return sorted(od.buy_orders.items(), key=lambda x: -x[0])


def _sorted_asks(od: OrderDepth) -> list[tuple[int, int]]:
    """Return ask levels sorted ascending by price: [(price, abs_vol), ...]."""
    return sorted(
        ((p, abs(v)) for p, v in od.sell_orders.items()),
        key=lambda x: x[0],
    )


def _make_fv(
    bid: float | None,
    ask: float | None,
    confidence: float,
    method: FVMethod,
) -> FairValue:
    mid = (bid + ask) / 2 if bid is not None and ask is not None else None
    return FairValue(bid=bid, ask=ask, mid=mid, confidence=confidence, method=method)


# ---------------------------------------------------------------------------
# Method 1: Simple Mid
# ---------------------------------------------------------------------------

def simple_mid(order_depth: OrderDepth) -> FairValue:
    """Best bid/ask midpoint. Simplest possible fair value."""
    bids = _sorted_bids(order_depth)
    asks = _sorted_asks(order_depth)

    if not bids or not asks:
        return _make_fv(None, None, 0.0, FVMethod.SIMPLE_MID)

    best_bid = float(bids[0][0])
    best_ask = float(asks[0][0])
    return _make_fv(best_bid, best_ask, 1.0, FVMethod.SIMPLE_MID)


# ---------------------------------------------------------------------------
# Method 2: Max-Volume Wall
# ---------------------------------------------------------------------------

def max_volume_wall(order_depth: OrderDepth) -> FairValue:
    """Identify bid/ask walls as the max-volume level on each side."""
    bids = _sorted_bids(order_depth)
    asks = _sorted_asks(order_depth)

    if not bids or not asks:
        return _make_fv(None, None, 0.0, FVMethod.MAX_VOLUME_WALL)

    bid_wall = float(max(bids, key=lambda x: x[1])[0])
    ask_wall = float(max(asks, key=lambda x: x[1])[0])
    return _make_fv(bid_wall, ask_wall, 1.0, FVMethod.MAX_VOLUME_WALL)


# ---------------------------------------------------------------------------
# Method 3: Advanced Depth (from docs/reference/misc-advanced-depth-algo.md)
# ---------------------------------------------------------------------------

def _adaptive_slide(
    levels: list[tuple[float, float]],
    base_slide: int,
    min_level_volume: float,
) -> int:
    """Compute effective slide s* per eq (9).

    Advance past base_slide, then keep going while volume < min_level_volume.
    """
    s_star = base_slide
    while s_star < len(levels):
        if levels[s_star][1] >= min_level_volume:
            break
        s_star += 1
    return s_star


def _gap_filtered_vwap(
    levels: list[tuple[float, float]],
    start: int,
    num_levels: int,
    depth_volume: float,
    gap_threshold: float,
    is_bid: bool,
) -> tuple[float, float, float]:
    """Compute gap-filtered VWAP over a window of levels.

    Returns (vwap, fill_ratio, actual_quantity).
    """
    if start >= len(levels):
        return 0.0, 0.0, 0.0

    anchor_price = levels[start][0]
    end = min(start + num_levels, len(levels))

    total_qty = 0.0
    weighted_sum = 0.0
    remaining = depth_volume

    for i in range(start, end):
        price, vol = levels[i]

        # Gap filter (eq 7-8)
        if anchor_price != 0:
            if is_bid:
                deviation = (anchor_price - price) / anchor_price
            else:
                deviation = (price - anchor_price) / anchor_price
            if deviation > gap_threshold:
                continue

        consume = min(remaining, vol)
        if consume <= 0:
            break

        weighted_sum += price * consume
        total_qty += consume
        remaining -= consume

    if total_qty == 0:
        return 0.0, 0.0, 0.0

    vwap = weighted_sum / total_qty
    fill_ratio = total_qty / depth_volume
    return vwap, fill_ratio, total_qty


def advanced_depth(
    order_depth: OrderDepth,
    num_levels: int = 4,
    slide_levels: int = 1,
    depth_volume: int = 300,
    price_improvement: float = 0.06,
    gap_threshold: float = 0.01,
    min_level_volume: int = 75,
) -> FairValue:
    """Advanced Depth VWAP with four improvements.

    Implements the full algorithm from docs/reference/misc-advanced-depth-algo.md:
    1. Adaptive slide (eq 9)
    2. Gap-filtered VWAP (eq 1 + 8)
    3. Depth-sufficiency scaling (eq 11-12)
    4. Crossed valuation guard (eq 4-6)
    """
    # Convert to float levels for precision
    bid_levels = [(float(p), float(v)) for p, v in _sorted_bids(order_depth)]
    ask_levels = [(float(p), float(v)) for p, v in _sorted_asks(order_depth)]

    if not bid_levels or not ask_levels:
        return _make_fv(None, None, 0.0, FVMethod.ADVANCED_DEPTH)

    # Step 1: Adaptive slide (Improvement 3, eq 9)
    s_bid = _adaptive_slide(bid_levels, slide_levels, min_level_volume)
    s_ask = _adaptive_slide(ask_levels, slide_levels, min_level_volume)

    # Step 2: Gap-filtered VWAP (Improvements 2 + base, eq 1 + 7-8)
    bid_vwap, f_bid, _ = _gap_filtered_vwap(
        bid_levels, s_bid, num_levels, depth_volume, gap_threshold, is_bid=True
    )
    ask_vwap, f_ask, _ = _gap_filtered_vwap(
        ask_levels, s_ask, num_levels, depth_volume, gap_threshold, is_bid=False
    )

    # Handle case where one or both sides have no usable levels
    if f_bid == 0 and f_ask == 0:
        return _make_fv(None, None, 0.0, FVMethod.ADVANCED_DEPTH)
    if f_bid == 0:
        return _make_fv(None, ask_vwap - price_improvement * f_ask, 0.0, FVMethod.ADVANCED_DEPTH)
    if f_ask == 0:
        return _make_fv(bid_vwap + price_improvement * f_bid, None, 0.0, FVMethod.ADVANCED_DEPTH)

    # Step 3: Depth-scaled improvement (Improvement 4, eq 11-12)
    p_bid_ad = bid_vwap + price_improvement * f_bid
    p_ask_ad = ask_vwap - price_improvement * f_ask

    # Step 4: Crossed valuation guard (Improvement 1, eq 4-6)
    if p_bid_ad >= p_ask_ad:
        # Fallback: fill-weighted mid + symmetric scaled improvement
        p_mid = (f_bid * bid_vwap + f_ask * ask_vwap) / (f_bid + f_ask)
        p_imp = price_improvement * (f_bid + f_ask) / 2
        p_bid_ad = p_mid - p_imp
        p_ask_ad = p_mid + p_imp

    confidence = min(f_bid, f_ask)
    return _make_fv(p_bid_ad, p_ask_ad, confidence, FVMethod.ADVANCED_DEPTH)


# ---------------------------------------------------------------------------
# Method 4: Volume Spike Detection
# ---------------------------------------------------------------------------

def volume_spike(order_depth: OrderDepth) -> FairValue:
    """Detect walls via z-score of level volumes.

    Flags levels with z > 2.0 as walls. Falls back to best bid/ask
    with confidence=0.0 if fewer than 3 levels on a side.
    """
    bids = _sorted_bids(order_depth)
    asks = _sorted_asks(order_depth)

    if not bids or not asks:
        return _make_fv(None, None, 0.0, FVMethod.VOLUME_SPIKE)

    def _find_spike(levels: list[tuple[int, int]]) -> tuple[float, float]:
        """Returns (spike_price, confidence)."""
        if len(levels) < 3:
            return float(levels[0][0]), 0.0

        vols = [v for _, v in levels]
        n = len(vols)
        mean = sum(vols) / n
        # Use median absolute deviation (MAD) for robustness — a single
        # outlier cannot inflate the scale estimate the way it does with std.
        median = sorted(vols)[n // 2]
        mad = sorted(abs(v - median) for v in vols)[n // 2]
        # Scale MAD to be comparable to std for normal distributions
        std = mad * 1.4826 if mad > 0 else 0.0

        if std == 0:
            return float(levels[0][0]), 0.0

        # Find level with highest z-score
        best_z = 0.0
        best_price = float(levels[0][0])
        for price, vol in levels:
            z = (vol - mean) / std
            if z > best_z:
                best_z = z
                best_price = float(price)

        if best_z > 2.0:
            confidence = min(best_z / 4.0, 1.0)  # scale z to [0, 1]
            return best_price, confidence
        else:
            return float(levels[0][0]), 0.0

    bid_price, bid_conf = _find_spike(bids)
    ask_price, ask_conf = _find_spike(asks)
    confidence = min(bid_conf, ask_conf)

    return _make_fv(bid_price, ask_price, confidence, FVMethod.VOLUME_SPIKE)


# ---------------------------------------------------------------------------
# Dispatcher + utilities
# ---------------------------------------------------------------------------

_DISPATCH: dict[FVMethod, callable] = {
    FVMethod.SIMPLE_MID: simple_mid,
    FVMethod.MAX_VOLUME_WALL: max_volume_wall,
    FVMethod.ADVANCED_DEPTH: advanced_depth,
    FVMethod.VOLUME_SPIKE: volume_spike,
}


def estimate_fair_value(
    order_depth: OrderDepth,
    method: FVMethod = FVMethod.MAX_VOLUME_WALL,
    **params,
) -> FairValue:
    """Dispatch to the selected fair value method."""
    fn = _DISPATCH[method]
    if params and method in (FVMethod.ADVANCED_DEPTH,):
        return fn(order_depth, **params)
    return fn(order_depth)


def true_price_estimate(fair_value: FairValue) -> float | None:
    """Extract the mid as the best available true price estimate."""
    return fair_value.mid


def wall_mid(order_depth: OrderDepth, min_qty: int = 10) -> float | None:
    """Scalar wall-mid with a qty≥`min_qty` volume filter.

    Wall-mid = mean of the highest-volume bid and ask price levels
    whose resting size ≥ `min_qty`. Returns None when either side
    lacks a qualifying level. Established as the preferred FV
    reference per `feedback_wall_mid_is_the_right_fv_reference.md`
    memory.
    """
    bids = [(p, v) for p, v in _sorted_bids(order_depth) if v >= min_qty]
    asks = [(p, v) for p, v in _sorted_asks(order_depth) if v >= min_qty]
    if not bids or not asks:
        return None
    bid_wall = max(bids, key=lambda x: x[1])[0]
    ask_wall = max(asks, key=lambda x: x[1])[0]
    return (bid_wall + ask_wall) / 2.0


def compute_fair_values(
    state: TradingState,
    method: FVMethod = FVMethod.MAX_VOLUME_WALL,
    **params,
) -> dict[str, FairValue]:
    """Compute fair values for all products in a TradingState."""
    return {
        product: estimate_fair_value(od, method, **params)
        for product, od in state.order_depths.items()
    }
