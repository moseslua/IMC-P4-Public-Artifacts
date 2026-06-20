"""Inflate an OrderDepth by factor f = α·thicken + (1−α)·new-inside-tick.

Implements the wiki §12.2 semantics: winners of the MAF auction see
+25% extra quotes whose "volumes and prices fit perfectly into the
distribution of the already-available quotes". The example in the wiki
shows a new inside-spread price tick appearing between two existing
levels, not just thicker best-of-book.

Two-knob model:
  α ∈ [0, 1]: share of the extra volume that goes to THICKENING existing
             levels (in proportion to their current volume).
  (1−α)    : share that goes to NEW price ticks sampled from integer
             prices strictly between existing levels on the same side,
             weighted by the inverse gap to the nearest existing tick.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.core.models import OrderDepth


@dataclass(frozen=True)
class ResamplerConfig:
    """Resampler knobs. Seed drives all random draws deterministically."""
    f: float = 0.25        # inflation factor: output volume = (1+f) * input
    alpha: float = 0.5     # thicken share of extra volume (rest → new ticks)
    seed: int = 0


def _side_to_levels(side_dict: dict[int, int], is_ask: bool) -> list[tuple[int, int]]:
    """Convert OrderDepth side to (price, positive_volume) list."""
    if is_ask:
        return [(int(p), int(abs(v))) for p, v in side_dict.items() if v != 0]
    return [(int(p), int(v)) for p, v in side_dict.items() if v > 0]


def _distribute_to_levels(
    total: int, levels: list[tuple[int, int]], rng: np.random.Generator
) -> dict[int, int]:
    """Split `total` integer lots across existing levels proportional to weight.

    Residual from rounding is assigned to the largest-weight level; ties
    broken by the RNG so different seeds differ.
    """
    if not levels or total <= 0:
        return {}
    weights = np.array([max(1, v) for _, v in levels], dtype=float)
    weights /= weights.sum()

    floats = weights * total
    ints = np.floor(floats).astype(int)
    residual = total - int(ints.sum())

    if residual > 0:
        fractional = floats - ints
        # RNG tiebreaker so equal fractions don't always resolve to the
        # same index across seeds
        order = np.argsort(-(fractional + rng.uniform(0, 1e-9, size=len(levels))))
        for i in range(residual):
            ints[order[i % len(order)]] += 1

    return {int(levels[i][0]): int(ints[i]) for i in range(len(levels))}


def _candidate_inside_ticks(
    levels: list[tuple[int, int]], is_ask: bool
) -> list[int]:
    """Integer prices strictly between existing adjacent levels on this side.

    Best (inside-spread-most) level is levels[0] after the loader's sort,
    but we re-sort here for robustness.
    """
    if len(levels) < 2:
        return []
    prices = sorted({p for p, _ in levels}, reverse=not is_ask)
    # For ask, ascending order. For bid, descending.
    if is_ask:
        prices = sorted(prices)
    else:
        prices = sorted(prices, reverse=True)

    cands: list[int] = []
    for i in range(len(prices) - 1):
        lo, hi = sorted([prices[i], prices[i + 1]])
        for p in range(lo + 1, hi):
            cands.append(p)
    return cands


def _sample_new_tick_volumes(
    total: int,
    candidate_prices: list[int],
    levels: list[tuple[int, int]],
    rng: np.random.Generator,
) -> dict[int, int]:
    """Allocate `total` lots across `candidate_prices`, weighted by
    the interpolated empirical depth profile.

    Heuristic weight at price p: mean of the volumes at the two enclosing
    existing levels (piecewise-linear interpolation of depth vs price).
    """
    if not candidate_prices or total <= 0:
        return {}

    level_map = {p: v for p, v in levels}
    sorted_prices = sorted(level_map.keys())

    weights = []
    for p in candidate_prices:
        # find enclosing existing levels (assumed to exist since
        # candidate came from between them)
        lo_candidates = [lp for lp in sorted_prices if lp <= p]
        hi_candidates = [lp for lp in sorted_prices if lp >= p]
        lo = max(lo_candidates) if lo_candidates else sorted_prices[0]
        hi = min(hi_candidates) if hi_candidates else sorted_prices[-1]
        if lo == hi:
            w = level_map[lo]
        else:
            frac = (p - lo) / max(1, (hi - lo))
            w = (1 - frac) * level_map[lo] + frac * level_map[hi]
        weights.append(max(1.0, w))

    weights_arr = np.array(weights, dtype=float)
    weights_arr /= weights_arr.sum()

    floats = weights_arr * total
    ints = np.floor(floats).astype(int)
    residual = total - int(ints.sum())

    if residual > 0:
        fractional = floats - ints
        order = np.argsort(-(fractional + rng.uniform(0, 1e-9, size=len(candidate_prices))))
        for i in range(residual):
            ints[order[i % len(order)]] += 1

    result: dict[int, int] = {}
    for i, p in enumerate(candidate_prices):
        if ints[i] > 0:
            result[int(p)] = int(ints[i])
    return result


def _inflate_side(
    levels: list[tuple[int, int]],
    f: float,
    alpha: float,
    is_ask: bool,
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    """Return inflated side as (price, positive_volume) list."""
    if not levels or f <= 0.0:
        return list(levels)

    total_input = sum(v for _, v in levels)
    if total_input <= 0:
        return list(levels)

    extra_total = int(round(f * total_input))
    thicken_total = int(round(alpha * extra_total))
    new_tick_total = extra_total - thicken_total

    # Start with existing levels
    out = {p: v for p, v in levels}

    # Thicken existing levels
    if thicken_total > 0:
        thicken = _distribute_to_levels(thicken_total, levels, rng)
        for p, add in thicken.items():
            out[p] = out.get(p, 0) + add

    # Insert new inside ticks
    if new_tick_total > 0:
        cands = _candidate_inside_ticks(levels, is_ask)
        if cands:
            new_ticks = _sample_new_tick_volumes(new_tick_total, cands, levels, rng)
            for p, v in new_ticks.items():
                out[p] = out.get(p, 0) + v
        else:
            # No inside gaps (adjacent integer levels). Fall back to adding
            # the new-tick volume to existing levels proportionally.
            fallback = _distribute_to_levels(new_tick_total, levels, rng)
            for p, add in fallback.items():
                out[p] = out.get(p, 0) + add

    return [(p, v) for p, v in out.items() if v > 0]


def resample_book(
    book: OrderDepth, config: ResamplerConfig
) -> OrderDepth:
    """Return a resampled OrderDepth whose per-side volume ≈ (1+f)·input.

    Raises:
        ValueError: if config.f < 0.
    """
    if config.f < 0:
        raise ValueError(f"Inflation factor f must be >= 0, got {config.f}")

    # Identity fast-path so f=0 produces byte-equal output
    if config.f == 0.0:
        return OrderDepth(
            buy_orders=dict(book.buy_orders),
            sell_orders=dict(book.sell_orders),
        )

    rng = np.random.default_rng(config.seed)

    bid_levels = _side_to_levels(book.buy_orders, is_ask=False)
    ask_levels = _side_to_levels(book.sell_orders, is_ask=True)

    new_bids = _inflate_side(bid_levels, config.f, config.alpha, is_ask=False, rng=rng)
    new_asks = _inflate_side(ask_levels, config.f, config.alpha, is_ask=True, rng=rng)

    return OrderDepth(
        buy_orders={int(p): int(v) for p, v in new_bids},
        sell_orders={int(p): -int(v) for p, v in new_asks},
    )
