"""Pure-function Black-Scholes pricer + IV inversion + parabolic smile.

No imports from `strategies/` or `src/backtester/` — safe to use both
offline (parameter derivation, analysis) and embedded in a portal-submit
Trader (stdlib + numpy only, no scipy dependency).

See `openspec/changes/round-3-onboarding/specs/options-pricer/spec.md`
for the contract.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

SQRT_2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)


@dataclass(frozen=True, slots=True)
class ImpliedVolResult:
    """Detailed implied-vol solver result for research pipelines."""

    sigma: float | None
    status: str
    iterations: int
    low_vega: bool
    boundary: bool
    price_error: float | None


@dataclass(frozen=True, slots=True)
class GBSResult:
    """Generalized Black-Scholes value and greeks."""

    price: float
    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float


def _norm_cdf(x: float) -> float:
    """Standard normal CDF via math.erf — portal-safe (no scipy)."""
    return 0.5 * (1.0 + math.erf(x / SQRT_2))


def _norm_pdf(x: float) -> float:
    """Standard normal PDF."""
    return math.exp(-0.5 * x * x) / SQRT_2PI


def _gbs(
    option_type: str,
    S: float,
    K: float,
    T: float,
    sigma: float,
    r: float = 0.0,
    carry: float | None = None,
) -> GBSResult:
    """Generalized Black-Scholes with explicit cost-of-carry.

    ``carry`` is the standard GBS ``b`` parameter. If omitted, ``carry = r`` so
    the result matches the plain Black-Scholes stock option convention.
    """
    side = option_type.strip().upper()
    if side in {"CALL", "C"}:
        is_call = True
    elif side in {"PUT", "P"}:
        is_call = False
    else:
        raise ValueError(f"invalid option_type: {option_type!r}")

    b = r if carry is None else carry
    if S <= 0 or K <= 0:
        return GBSResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    if T <= 0:
        if is_call:
            price = max(S - K, 0.0)
            delta = 1.0 if S > K else 0.0
        else:
            price = max(K - S, 0.0)
            delta = -1.0 if S < K else 0.0
        return GBSResult(price, delta, 0.0, 0.0, 0.0, 0.0)

    carry_discount = math.exp((b - r) * T)
    discount = math.exp(-r * T)

    if sigma <= 0:
        forward_intrinsic = S * math.exp(b * T) - K
        if is_call:
            price = discount * max(forward_intrinsic, 0.0)
            delta = carry_discount if forward_intrinsic > 0.0 else 0.0
        else:
            price = discount * max(-forward_intrinsic, 0.0)
            delta = -carry_discount if forward_intrinsic < 0.0 else 0.0
        return GBSResult(price, delta, 0.0, 0.0, 0.0, 0.0)

    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (b + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    pdf_d1 = _norm_pdf(d1)

    gamma = carry_discount * pdf_d1 / (S * sigma * sqrt_T)
    vega = carry_discount * S * sqrt_T * pdf_d1

    if is_call:
        nd1 = _norm_cdf(d1)
        nd2 = _norm_cdf(d2)
        price = S * carry_discount * nd1 - K * discount * nd2
        delta = carry_discount * nd1
        theta = (
            -(S * sigma * carry_discount * pdf_d1) / (2.0 * sqrt_T)
            - (b - r) * S * carry_discount * nd1
            - r * K * discount * nd2
        )
        rho = K * T * discount * nd2
    else:
        nnd1 = _norm_cdf(-d1)
        nnd2 = _norm_cdf(-d2)
        price = K * discount * nnd2 - S * carry_discount * nnd1
        delta = -carry_discount * nnd1
        theta = (
            -(S * sigma * carry_discount * pdf_d1) / (2.0 * sqrt_T)
            + (b - r) * S * carry_discount * nnd1
            + r * K * discount * nnd2
        )
        rho = -K * T * discount * nnd2

    return GBSResult(price, delta, gamma, theta, vega, rho)


def gbs_call(
    S: float,
    K: float,
    T: float,
    sigma: float,
    r: float = 0.0,
    carry: float | None = None,
) -> GBSResult:
    """Return generalized Black-Scholes call value/greeks.

    Use ``carry=0`` for Black-76/futures-style pricing and ``carry=r-q`` for a
    continuous dividend-yield model.
    """
    return _gbs("C", S, K, T, sigma, r, carry)


def gbs_put(
    S: float,
    K: float,
    T: float,
    sigma: float,
    r: float = 0.0,
    carry: float | None = None,
) -> GBSResult:
    """Return generalized Black-Scholes put value/greeks."""
    return _gbs("P", S, K, T, sigma, r, carry)


def bs_call(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> tuple[float, float]:
    """Black-Scholes call price and delta.

    Returns (price, delta). Handles T=0 (returns intrinsic) and sigma=0
    (returns intrinsic) deterministically — never raises on boundary inputs.

    At expiry, delta is 1.0 for ITM, 0.0 for ATM and OTM.
    """
    if T <= 0 or sigma <= 0:
        intrinsic = max(S - K, 0.0)
        delta = 1.0 if S > K else 0.0
        return intrinsic, delta
    if S <= 0 or K <= 0:
        return 0.0, 0.0
    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    price = S * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)
    delta = _norm_cdf(d1)
    return price, delta


def bs_put(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> tuple[float, float]:
    """Black-Scholes put price and delta.

    Returns (price, delta). Handles T=0 (returns intrinsic) and sigma=0
    (returns intrinsic) deterministically — never raises on boundary inputs.

    At expiry, delta is -1.0 for ITM, 0.0 for ATM and OTM.
    """
    if T <= 0 or sigma <= 0:
        intrinsic = max(K - S, 0.0)
        delta = -1.0 if S < K else 0.0
        return intrinsic, delta
    if S <= 0 or K <= 0:
        return 0.0, 0.0
    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    price = K * math.exp(-r * T) * _norm_cdf(-d2) - S * _norm_cdf(-d1)
    delta = _norm_cdf(d1) - 1.0
    return price, delta


def bs_gamma(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
    """Black-Scholes gamma (second derivative of price w.r.t. S).

    Gamma is identical for calls and puts and is always non-negative.
    """
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0
    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
    return _norm_pdf(d1) / (S * sigma * sqrt_T)


def bs_theta(S: float, K: float, T: float, sigma: float, r: float = 0.0, side: str = "C") -> float:
    """Black-Scholes theta (partial derivative of price w.r.t. time).

    Theta is typically negative for long options, representing time decay.
    """
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0
    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    common = -S * _norm_pdf(d1) * sigma / (2.0 * sqrt_T)
    if side == "C":
        return common - r * K * math.exp(-r * T) * _norm_cdf(d2)
    else:
        return common + r * K * math.exp(-r * T) * _norm_cdf(-d2)


def bs_vanna(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
    """Black-Scholes vanna (partial derivative of delta w.r.t. sigma).

    Vanna = ∂²V / ∂S∂σ  and is identical for calls and puts.
    """
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0
    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    return -_norm_pdf(d1) * d2 / sigma


def bs_charm(S: float, K: float, T: float, sigma: float, r: float = 0.0, side: str = "C") -> float:
    """Black-Scholes charm (partial derivative of delta w.r.t. time).

    Charm measures how delta changes as time passes.
    """
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0
    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    nd1 = _norm_pdf(d1)
    common = nd1 * (2.0 * r * T - d2 * sigma * sqrt_T) / (2.0 * T * sigma * sqrt_T)
    if side == "C":
        return common
    else:
        return common + r * math.exp(-r * T) * _norm_cdf(-d2)



def bs_vega(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
    """Black-Scholes vega (partial derivative w.r.t. sigma)."""
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0
    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
    return S * _norm_pdf(d1) * sqrt_T


def _bs_vomma(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
    """Black-Scholes vomma (second derivative w.r.t. sigma)."""
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0
    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    vega = bs_vega(S, K, T, sigma, r)
    return vega * d1 * d2 / sigma


def _robust_iv_result(
    S: float,
    K: float,
    T: float,
    r: float,
    market_price: float,
    price_fn: Callable[[float], float],
    vega_fn: Callable[[float], float],
    vomma_fn: Callable[[float], float],
    lower_bound: float,
    upper_bound: float,
    sigma0: float = 0.2,
    tol: float = 1e-6,
    max_iter: int = 30,
) -> ImpliedVolResult:
    """Safeguarded Halley/Newton/bisection implied-vol solver.

    The public `implied_vol` API still returns only `sigma`; this richer result
    is consumed by research features that need low-vega and boundary flags.
    """
    if (
        T <= 0
        or S <= 0
        or K <= 0
        or not math.isfinite(S)
        or not math.isfinite(K)
        or not math.isfinite(T)
        or not math.isfinite(market_price)
    ):
        return ImpliedVolResult(None, "invalid_input", 0, False, False, None)
    intrinsic = lower_bound
    if market_price < intrinsic - tol or market_price > upper_bound + tol:
        return ImpliedVolResult(None, "no_arb_violation", 0, False, False, None)
    if abs(market_price - intrinsic) <= max(tol, 1e-8 * max(1.0, abs(intrinsic))):
        return ImpliedVolResult(0.0, "intrinsic_boundary", 0, True, True, 0.0)
    if abs(market_price - upper_bound) <= max(tol, 1e-8 * max(1.0, abs(upper_bound))):
        return ImpliedVolResult(None, "upper_boundary", 0, True, True, None)

    lo = 1e-8
    hi = max(1.0, sigma0 * 4.0)
    price_hi = price_fn(hi)
    expand_count = 0
    while price_hi < market_price and hi < 10.0:
        hi *= 2.0
        price_hi = price_fn(hi)
        expand_count += 1
    if price_hi < market_price:
        return ImpliedVolResult(
            None,
            "bracket_failed",
            expand_count,
            False,
            False,
            price_hi - market_price,
        )

    sigma = min(max(sigma0, lo), hi)
    low_vega_seen = False
    status = "failed"
    last_error: float | None = None
    for i in range(1, max_iter + 1):
        price = price_fn(sigma)
        error = price - market_price
        last_error = error
        if abs(error) < tol:
            return ImpliedVolResult(float(sigma), "converged", i, low_vega_seen, False, error)
        if error > 0:
            hi = sigma
        else:
            lo = sigma
        vega = vega_fn(sigma)
        if vega <= 1e-10 or not math.isfinite(vega):
            low_vega_seen = True
            sigma_new = 0.5 * (lo + hi)
            status = "bisection"
        else:
            vomma = vomma_fn(sigma)
            denom = 2.0 * vega * vega - error * vomma
            if abs(denom) > 1e-14 and abs(vega) > 1e-8:
                step = 2.0 * error * vega / denom
                step = max(-0.5 * sigma, min(0.5 * sigma, step))
                sigma_new = sigma - step
                status = "halley"
            else:
                low_vega_seen = low_vega_seen or abs(vega) <= 1e-8
                denom_log = max(abs(sigma * vega), 1e-14)
                log_step = error / denom_log
                log_step = max(-0.5, min(0.5, log_step))
                sigma_new = sigma * math.exp(-log_step)
                status = "log_newton"
            if not math.isfinite(sigma_new) or sigma_new <= lo or sigma_new >= hi:
                sigma_new = 0.5 * (lo + hi)
                status = "bisection"
        if abs(sigma_new - sigma) < tol:
            sigma = sigma_new
            price = price_fn(sigma)
            error = price - market_price
            return ImpliedVolResult(float(sigma), status, i, low_vega_seen, False, error)
        sigma = sigma_new

    return ImpliedVolResult(None, "failed", max_iter, low_vega_seen, False, last_error)


def _newton_iv(
    S: float,
    K: float,
    T: float,
    r: float,
    market_price: float,
    price_fn: Callable[[float], float],
    vega_fn: Callable[[float], float],
    lower_bound: float,
    upper_bound: float,
    sigma0: float = 0.2,
    tol: float = 1e-6,
    max_iter: int = 30,
) -> float | None:
    """Backward-compatible IV helper returning only volatility."""
    result = _robust_iv_result(
        S,
        K,
        T,
        r,
        market_price,
        price_fn=price_fn,
        vega_fn=vega_fn,
        vomma_fn=lambda sigma: _bs_vomma(S, K, T, sigma, r),
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        sigma0=sigma0,
        tol=tol,
        max_iter=max_iter,
    )
    return result.sigma


def implied_vol_result(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float = 0.0,
    sigma0: float = 0.2,
    tol: float = 1e-6,
    max_iter: int = 30,
) -> ImpliedVolResult:
    """Return detailed robust call implied-vol inversion result."""
    intrinsic = max(S - K * math.exp(-r * T), 0.0) if T > 0 and S > 0 and K > 0 else 0.0
    return _robust_iv_result(
        S,
        K,
        T,
        r,
        market_price,
        price_fn=lambda sigma: bs_call(S, K, T, sigma, r)[0],
        vega_fn=lambda sigma: bs_vega(S, K, T, sigma, r),
        vomma_fn=lambda sigma: _bs_vomma(S, K, T, sigma, r),
        lower_bound=intrinsic,
        upper_bound=S,
        sigma0=sigma0,
        tol=tol,
        max_iter=max_iter,
    )


def implied_vol_put_result(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float = 0.0,
    sigma0: float = 0.2,
    tol: float = 1e-6,
    max_iter: int = 30,
) -> ImpliedVolResult:
    """Return detailed robust put implied-vol inversion result."""
    intrinsic = max(K * math.exp(-r * T) - S, 0.0) if T > 0 and S > 0 and K > 0 else 0.0
    return _robust_iv_result(
        S,
        K,
        T,
        r,
        market_price,
        price_fn=lambda sigma: bs_put(S, K, T, sigma, r)[0],
        vega_fn=lambda sigma: bs_vega(S, K, T, sigma, r),
        vomma_fn=lambda sigma: _bs_vomma(S, K, T, sigma, r),
        lower_bound=intrinsic,
        upper_bound=K * math.exp(-r * T),
        sigma0=sigma0,
        tol=tol,
        max_iter=max_iter,
    )


def implied_vol(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float = 0.0,
    sigma0: float = 0.2,
    tol: float = 1e-6,
    max_iter: int = 30,
) -> float | None:
    """Invert bs_call via Newton's method to recover IV.

    Returns the implied vol solving bs_call(S, K, T, sigma) == market_price,
    or None if: (a) market_price below intrinsic, (b) market_price above S,
    (c) Newton non-convergent within max_iter.
    """
    intrinsic = max(S - K * math.exp(-r * T), 0.0)
    return _newton_iv(
        S, K, T, r, market_price,
        price_fn=lambda sigma: bs_call(S, K, T, sigma, r)[0],
        vega_fn=lambda sigma: bs_vega(S, K, T, sigma, r),
        lower_bound=intrinsic,
        upper_bound=S,
        sigma0=sigma0,
        tol=tol,
        max_iter=max_iter,
    )


def implied_vol_put(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float = 0.0,
    sigma0: float = 0.2,
    tol: float = 1e-6,
    max_iter: int = 30,
) -> float | None:
    """Invert bs_put via Newton's method to recover IV.

    Returns the implied vol solving bs_put(S, K, T, sigma) == market_price,
    or None if: (a) market_price below intrinsic, (b) market_price above K·exp(−rT),
    (c) Newton non-convergent within max_iter.
    """
    intrinsic = max(K * math.exp(-r * T) - S, 0.0)
    return _newton_iv(
        S, K, T, r, market_price,
        price_fn=lambda sigma: bs_put(S, K, T, sigma, r)[0],
        vega_fn=lambda sigma: bs_vega(S, K, T, sigma, r),
        lower_bound=intrinsic,
        upper_bound=K * math.exp(-r * T),
        sigma0=sigma0,
        tol=tol,
        max_iter=max_iter,
    )



def fit_smile(moneyness: Iterable[float], ivs: Iterable[float]) -> tuple[float, float, float]:
    """Fit IV(m) = a·m² + b·m + c via numpy polyfit.

    Returns (a, b, c). Raises ValueError if fewer than 3 points.
    """
    m_arr = np.asarray(list(moneyness), dtype=float)
    iv_arr = np.asarray(list(ivs), dtype=float)
    if len(m_arr) < 3:
        raise ValueError(f"fit_smile requires ≥ 3 points; got {len(m_arr)}")
    if len(m_arr) != len(iv_arr):
        raise ValueError("moneyness and ivs must have equal length")
    coeffs = np.polyfit(m_arr, iv_arr, 2)  # highest power first: a, b, c
    return float(coeffs[0]), float(coeffs[1]), float(coeffs[2])


def smile_iv(moneyness: float, coeffs: tuple[float, float, float]) -> float:
    """Evaluate IV(m) = a·m² + b·m + c."""
    a, b, c = coeffs
    return a * moneyness * moneyness + b * moneyness + c


def smile_r2(
    moneyness: Iterable[float],
    ivs: Iterable[float],
    coeffs: tuple[float, float, float],
) -> float:
    """Coefficient of determination for a fitted smile. 1.0 = perfect fit."""
    m_arr = np.asarray(list(moneyness), dtype=float)
    iv_arr = np.asarray(list(ivs), dtype=float)
    pred = np.array([smile_iv(m, coeffs) for m in m_arr])
    ss_res = float(np.sum((iv_arr - pred) ** 2))
    ss_tot = float(np.sum((iv_arr - iv_arr.mean()) ** 2))
    if ss_tot < 1e-12:
        return 1.0 if ss_res < 1e-12 else 0.0
    return 1.0 - ss_res / ss_tot


def compute_moneyness(K: float, S: float, T: float) -> float:
    """Standard 'log-moneyness / sqrt(T)' scaling used by the reference.

    This choice (vs plain ln(K/S) or K/S−1) matches Frankfurt Hedgehogs'
    P3 smile fit and keeps the parabolic fit well-conditioned across TTEs.
    """
    if S <= 0 or T <= 0:
        return 0.0
    return math.log(K / S) / math.sqrt(T)
