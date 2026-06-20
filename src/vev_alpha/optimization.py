"""No-arbitrage cleaning and small convex optimizers for VEV ladders."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True, slots=True)
class CleanSurface:
    strikes: np.ndarray
    clean_calls: np.ndarray
    raw_probabilities: np.ndarray
    clean_probabilities: np.ndarray
    residuals: np.ndarray
    curvature: np.ndarray


def isotonic_decreasing(
    values: Iterable[float],
    weights: Iterable[float] | None = None,
    *,
    lower: float = 0.0,
    upper: float = 1.0,
) -> np.ndarray:
    """Weighted projection onto ``upper >= x1 >= x2 >= ... >= lower``."""
    y = np.asarray(list(values), dtype=float)
    if y.size == 0:
        return y
    w = np.ones_like(y) if weights is None else np.asarray(list(weights), dtype=float)
    finite = np.isfinite(y) & np.isfinite(w) & (w > 0)
    if not finite.any():
        return np.zeros_like(y)
    fill = float(np.nanmean(y[finite]))
    clean_input = np.where(np.isfinite(y), y, fill)
    clean_weight = np.where(np.isfinite(w) & (w > 0), w, 1.0)
    projected = -_isotonic_increasing(-clean_input, clean_weight)
    return np.clip(projected, lower, upper)


def clean_probability_ladder(
    raw_probabilities: Iterable[float],
    weights: Iterable[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return monotone probabilities, residuals, and discrete curvature."""
    raw = np.asarray(list(raw_probabilities), dtype=float)
    clean = isotonic_decreasing(raw, weights, lower=0.0, upper=1.0)
    residuals = raw - clean
    curvature = np.full(clean.shape, np.nan)
    if clean.size >= 3:
        curvature[1:-1] = clean[:-2] - 2.0 * clean[1:-1] + clean[2:]
    return clean, residuals, curvature


def fit_noarb_surface(
    strikes: Iterable[float],
    raw_calls: Iterable[float],
    weights: Iterable[float] | None = None,
) -> CleanSurface:
    """Fit a fast monotone-convex call surface through call-spread cleaning.

    Adjacent call-spread ratios are projected onto a decreasing probability
    ladder and then integrated back into call prices from the right tail.  This
    enforces non-negative prices, monotone calls, and non-negative equal-spacing
    butterflies without an expensive per-tick quadratic solver.
    """
    k = np.asarray(list(strikes), dtype=float)
    c = np.asarray(list(raw_calls), dtype=float)
    order = np.argsort(k)
    k = k[order]
    c = c[order]
    valid = np.isfinite(k) & np.isfinite(c)
    k = k[valid]
    c = c[valid]
    if k.size == 0:
        empty = np.array([], dtype=float)
        return CleanSurface(empty, empty, empty, empty, empty, empty)
    if k.size == 1:
        clean = np.maximum(c, 0.0)
        return CleanSurface(
            k,
            clean,
            np.array([], dtype=float),
            np.array([], dtype=float),
            c - clean,
            np.array([math.nan]),
        )

    widths = np.diff(k)
    raw_probs = np.diff(c * -1.0) / widths
    raw_probs = (c[:-1] - c[1:]) / widths
    prob_weights = None
    if weights is not None:
        w = np.asarray(list(weights), dtype=float)[order][valid]
        prob_weights = np.minimum(w[:-1], w[1:])
    clean_probs, _prob_residuals, _prob_curvature = clean_probability_ladder(
        raw_probs,
        prob_weights,
    )
    clean = np.zeros_like(c)
    clean[-1] = max(0.0, float(c[-1]))
    for idx in range(clean.size - 2, -1, -1):
        clean[idx] = clean[idx + 1] + clean_probs[idx] * widths[idx]
    clean = np.maximum(clean, 0.0)
    curvature = np.full_like(clean, np.nan)
    if clean.size >= 3:
        slopes = np.diff(clean) / widths
        curvature[1:-1] = np.diff(slopes)
    return CleanSurface(
        strikes=k,
        clean_calls=clean,
        raw_probabilities=raw_probs,
        clean_probabilities=clean_probs,
        residuals=c - clean,
        curvature=curvature,
    )


def optimize_butterfly_weights(
    covariance: np.ndarray,
    *,
    beta_spot: np.ndarray | None = None,
    beta_surface: np.ndarray | None = None,
    curvature: np.ndarray | None = None,
    leverage_limit: float = 6.0,
) -> np.ndarray:
    """Find minimum-variance spot/surface-neutral curvature weights.

    Falls back to the classic centered butterfly when the constrained solve is
    infeasible or SciPy is unavailable.
    """
    cov = np.asarray(covariance, dtype=float)
    n = int(cov.shape[0])
    fallback = _classic_weights(n)
    if cov.shape != (n, n) or n < 3:
        return fallback
    beta_spot = np.zeros(n) if beta_spot is None else np.asarray(beta_spot, dtype=float)
    beta_surface = np.zeros(n) if beta_surface is None else np.asarray(beta_surface, dtype=float)
    curvature = fallback if curvature is None else np.asarray(curvature, dtype=float)
    try:
        from scipy.optimize import minimize
    except Exception:
        return fallback

    cov = cov + np.eye(n) * 1e-9
    constraints = [
        {"type": "eq", "fun": lambda w: float(np.sum(w))},
        {"type": "eq", "fun": lambda w: float(np.dot(w, beta_spot))},
        {"type": "eq", "fun": lambda w: float(np.dot(w, beta_surface))},
        {"type": "eq", "fun": lambda w: float(np.dot(w, curvature) - 1.0)},
        {"type": "ineq", "fun": lambda w: float(leverage_limit - np.sum(np.abs(w)))},
    ]
    result = minimize(
        lambda w: float(w @ cov @ w),
        fallback,
        method="SLSQP",
        constraints=constraints,
        options={"maxiter": 200, "ftol": 1e-10, "disp": False},
    )
    if not result.success or not np.isfinite(result.x).all():
        return fallback
    return result.x


def minimum_variance_curvature_weights(
    covariance: np.ndarray,
    *,
    beta_spot: np.ndarray | None = None,
    beta_surface: np.ndarray | None = None,
    curvature: np.ndarray | None = None,
    leverage_limit: float = 6.0,
    ridge: float = 1e-6,
) -> np.ndarray:
    """Closed-form minimum-variance curvature portfolio.

    The returned weights are scaled to one unit of curvature exposure.  For the
    five-strike primary ladder this means the classic fallback is
    ``[0, 1, -2, 1, 0] / 6`` because its dot product with the curvature vector is
    six.  Signal sizing can then choose how many classic-fly units to deploy.
    """
    cov = np.asarray(covariance, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or cov.shape[0] < 3:
        fallback_size = max(3, int(cov.shape[0]) if cov.ndim else 3)
        return _curvature_normalized_fallback(fallback_size, curvature)
    n = int(cov.shape[0])
    curvature_vec = (
        _classic_weights(n) if curvature is None else np.asarray(curvature, dtype=float)
    )
    fallback = _curvature_normalized_fallback(n, curvature_vec)
    if curvature_vec.shape != (n,) or not np.isfinite(curvature_vec).all():
        return fallback
    clean_cov = np.where(np.isfinite(cov), cov, np.nan)
    if not np.isfinite(clean_cov).all():
        return fallback
    clean_cov = (clean_cov + clean_cov.T) / 2.0
    clean_cov = clean_cov + np.eye(n) * float(ridge)

    constraints: list[np.ndarray] = []
    targets: list[float] = []

    def add_constraint(vector: np.ndarray, target: float) -> None:
        vector = np.asarray(vector, dtype=float)
        if vector.shape != (n,) or not np.isfinite(vector).all():
            return
        if float(np.linalg.norm(vector)) <= 1e-12:
            return
        constraints.append(vector)
        targets.append(float(target))

    add_constraint(np.ones(n), 0.0)
    if beta_spot is not None:
        add_constraint(np.asarray(beta_spot, dtype=float), 0.0)
    if beta_surface is not None:
        add_constraint(np.asarray(beta_surface, dtype=float), 0.0)
    add_constraint(curvature_vec, 1.0)
    if len(constraints) < 2:
        return fallback

    a_mat = np.vstack(constraints)
    b_vec = np.asarray(targets, dtype=float)
    kkt = np.block(
        [
            [2.0 * clean_cov, a_mat.T],
            [a_mat, np.zeros((a_mat.shape[0], a_mat.shape[0]))],
        ]
    )
    rhs = np.concatenate([np.zeros(n), b_vec])
    try:
        solution, *_ = np.linalg.lstsq(kkt, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return fallback
    weights = solution[:n]
    if not np.isfinite(weights).all():
        return fallback
    constraint_error = np.max(np.abs(a_mat @ weights - b_vec))
    if not np.isfinite(constraint_error) or constraint_error > 1e-5:
        return fallback
    gross = float(np.sum(np.abs(weights)))
    if not np.isfinite(gross) or gross <= 0.0:
        return fallback
    if gross > leverage_limit:
        return fallback
    return weights


def optimize_position_sizing(
    alpha: np.ndarray,
    covariance: np.ndarray,
    costs: np.ndarray,
    current: np.ndarray,
    limits: np.ndarray,
    *,
    gross_limit: float,
    net_limit: float,
    risk_aversion: float = 0.05,
) -> np.ndarray:
    """Continuous quadratic sizing layer with transaction costs and limits."""
    alpha = np.asarray(alpha, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    costs = np.asarray(costs, dtype=float)
    current = np.asarray(current, dtype=float)
    limits = np.asarray(limits, dtype=float)
    n = alpha.size
    if not (cov.shape == (n, n) and costs.size == current.size == limits.size == n):
        raise ValueError("alpha, covariance, costs, current, and limits dimensions must agree")
    try:
        from scipy.optimize import minimize
    except Exception:
        return np.clip(current + np.sign(alpha), -limits, limits)

    cov = cov + np.eye(n) * 1e-9

    def objective(x: np.ndarray) -> float:
        turnover = np.abs(x - current)
        return float(-alpha @ x + risk_aversion * (x @ cov @ x) + costs @ turnover)

    constraints = [
        {"type": "ineq", "fun": lambda x: float(gross_limit - np.sum(np.abs(x)))},
        {"type": "ineq", "fun": lambda x: float(net_limit - abs(np.sum(x)))},
    ]
    bounds = [(-float(limit), float(limit)) for limit in limits]
    result = minimize(
        objective,
        np.clip(current, -limits, limits),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 200, "ftol": 1e-8, "disp": False},
    )
    if not result.success or not np.isfinite(result.x).all():
        return np.clip(current + np.sign(alpha), -limits, limits)
    return result.x


def _isotonic_increasing(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    levels: list[float] = []
    level_weights: list[float] = []
    counts: list[int] = []
    for value, weight in zip(values, weights):
        levels.append(float(value))
        level_weights.append(float(weight))
        counts.append(1)
        while len(levels) >= 2 and levels[-2] > levels[-1]:
            merged_weight = level_weights[-2] + level_weights[-1]
            merged_level = (
                levels[-2] * level_weights[-2] + levels[-1] * level_weights[-1]
            ) / merged_weight
            merged_count = counts[-2] + counts[-1]
            levels[-2:] = [merged_level]
            level_weights[-2:] = [merged_weight]
            counts[-2:] = [merged_count]
    out = np.empty(values.size, dtype=float)
    cursor = 0
    for level, count in zip(levels, counts):
        out[cursor : cursor + count] = level
        cursor += count
    return out


def _classic_weights(n: int) -> np.ndarray:
    weights = np.zeros(max(n, 3), dtype=float)
    mid = len(weights) // 2
    weights[mid - 1] = 1.0
    weights[mid] = -2.0
    weights[mid + 1] = 1.0
    return weights[:n]


def _curvature_normalized_fallback(
    n: int,
    curvature: np.ndarray | None = None,
) -> np.ndarray:
    fallback = _classic_weights(n)
    curvature_vec = fallback if curvature is None else np.asarray(curvature, dtype=float)
    if curvature_vec.shape != fallback.shape or not np.isfinite(curvature_vec).all():
        curvature_vec = fallback
    exposure = float(fallback @ curvature_vec)
    if not math.isfinite(exposure) or abs(exposure) <= 1e-12:
        return fallback
    return fallback / exposure
