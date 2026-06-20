"""GARCH(1,1) volatility forecaster for ARCH-affected R5 products.

Products with significant ARCH effects (volatility clustering) have
predictable variance but unpredictable direction. This module fits
GARCH(1,1) models to those products and produces one-step-ahead
volatility forecasts that can be used to:
  - Widen quotes when predicted vol is high (avoid getting run over)
  - Tighten quotes when predicted vol is low (capture more flow)
  - Size positions inversely to predicted vol

The 10 ARCH-affected products are:
  ACF+ARCH: ROBOT_DISHES, ROBOT_IRONING, OXYGEN_SHAKE_CHOCOLATE,
            OXYGEN_SHAKE_EVENING_BREATH, PEBBLES_XS
  ARCH-only: PEBBLES_S, PEBBLES_M, PEBBLES_L, PEBBLES_XL,
             SNACKPACK_STRAWBERRY
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .families import ALL_PRODUCTS, PRODUCT_TO_FAMILY
from .white_noise import WhiteNoiseReport, classify_all


# ── Constants ──────────────────────────────────────────────────────────────

GARCH_P_THRESHOLD = 0.01  # ARCH-LM p-value threshold for GARCH fitting
DEFAULT_OMEGA = 1e-6
DEFAULT_ALPHA = 0.1
DEFAULT_BETA = 0.85
FORECAST_HORIZON = 1  # one-step-ahead


# ── Data classes ────────────────────────────────────────────────────────────

@dataclass
class GARCHResult:
    """GARCH(1,1) fit result for a single product."""
    product: str
    family: str
    fitted: bool = False
    omega: float = 0.0
    alpha: float = 0.0  # ARCH coefficient (recent shock weight)
    beta: float = 0.0   # GARCH coefficient (persistent vol weight)
    persistence: float = 0.0  # alpha + beta (should be < 1 for stationarity)
    unconditional_var: float = 0.0
    last_conditional_var: float = 0.0
    forecast_var: float = 0.0  # one-step-ahead
    forecast_vol: float = 0.0  # sqrt of forecast_var
    n_obs: int = 0
    log_likelihood: float = 0.0
    convergence_achieved: bool = False
    error: str = ""


@dataclass
class GARCHReport:
    """GARCH results for all ARCH-affected products."""
    results: dict[str, GARCHResult] = field(default_factory=dict)
    arch_affected_products: list[str] = field(default_factory=list)

    @property
    def fitted_products(self) -> list[GARCHResult]:
        return [r for r in self.results.values() if r.fitted]

    @property
    def vol_adapted_quoting_params(self) -> dict[str, dict[str, float]]:
        """For each fitted product, compute quoting width multipliers.

        Base logic: when forecast_vol > unconditional_vol → widen quotes.
        Multiplier = forecast_vol / unconditional_vol (capped at 2.0).
        """
        params = {}
        for r in self.fitted_products:
            if r.unconditional_var <= 0:
                continue
            uncond_vol = np.sqrt(r.unconditional_var)
            ratio = r.forecast_vol / uncond_vol if uncond_vol > 0 else 1.0
            ratio = min(ratio, 2.0)  # cap at 2x widening
            params[r.product] = {
                "base_width_multiplier": ratio,
                "forecast_vol": r.forecast_vol,
                "unconditional_vol": uncond_vol,
                "action": "widen" if ratio > 1.2 else ("tighten" if ratio < 0.8 else "hold"),
            }
        return params


# ── GARCH(1,1) fitting ─────────────────────────────────────────────────────

def _fit_garch_ols_init(returns: np.ndarray) -> tuple[float, float, float]:
    """Initialize GARCH parameters via OLS on squared returns.

    regresses r_t^2 on r_{t-1}^2 and a constant to get initial
    estimates of alpha and omega.
    """
    r2 = returns ** 2
    n = len(r2)
    if n < 10:
        return DEFAULT_OMEGA, DEFAULT_ALPHA, DEFAULT_BETA

    # Simple OLS: r2[t] = omega + alpha * r2[t-1] + noise
    y = r2[1:]
    x = r2[:-1]
    x_mean = x.mean()
    y_mean = y.mean()

    ss_xy = np.sum((x - x_mean) * (y - y_mean))
    ss_xx = np.sum((x - x_mean) ** 2)

    if ss_xx <= 0:
        return DEFAULT_OMEGA, DEFAULT_ALPHA, DEFAULT_BETA

    alpha_init = ss_xy / ss_xx
    omega_init = y_mean - alpha_init * x_mean

    # Ensure reasonable bounds
    alpha_init = max(0.01, min(alpha_init, 0.5))
    omega_init = max(1e-8, omega_init)
    beta_init = max(0.5, 1.0 - alpha_init - 0.01)

    return omega_init, alpha_init, beta_init


def fit_garch11(
    returns: np.ndarray,
    product: str = "",
    max_iter: int = 500,
    tol: float = 1e-8,
) -> GARCHResult:
    """Fit GARCH(1,1) model via maximum likelihood.

    Model: sigma_t^2 = omega + alpha * r_{t-1}^2 + beta * sigma_{t-1}^2

    Uses analytical gradient-free MLE with bounded optimization.
    """
    from scipy.optimize import minimize

    family = PRODUCT_TO_FAMILY.get(product, "")
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    n = len(r)

    if n < 200:
        return GARCHResult(product=product, family=family, error="insufficient data", n_obs=n)

    # Initialize
    omega0, alpha0, beta0 = _fit_garch_ols_init(r)

    def neg_log_likelihood(params: np.ndarray) -> float:
        omega, alpha, beta = params
        if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1:
            return 1e12

        sigma2 = np.empty(n)
        sigma2[0] = omega / (1.0 - alpha - beta) if alpha + beta < 1 else r.var()

        for t in range(1, n):
            sigma2[t] = omega + alpha * r[t - 1] ** 2 + beta * sigma2[t - 1]
            if sigma2[t] <= 0:
                sigma2[t] = 1e-10

        ll = -0.5 * np.sum(np.log(2 * np.pi) + np.log(sigma2) + r ** 2 / sigma2)
        return -ll

    # Bounded optimization
    bounds = [(1e-10, None), (1e-4, 0.5), (0.5, 0.999)]
    x0 = np.array([omega0, alpha0, beta0])

    try:
        opt = minimize(
            neg_log_likelihood,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": max_iter, "ftol": tol},
        )
        omega, alpha, beta = opt.x
        converged = opt.success
        ll = -opt.fun
    except Exception as e:
        return GARCHResult(
            product=product, family=family, n_obs=n,
            error=f"optimization failed: {e}",
        )

    persistence = alpha + beta
    unconditional_var = omega / (1.0 - persistence) if persistence < 1 else float("inf")

    # One-step-ahead forecast
    last_sigma2 = omega + alpha * r[-1] ** 2 + beta * (omega / (1 - persistence) if persistence < 1 else r.var())
    forecast_var = omega + alpha * r[-1] ** 2 + beta * last_sigma2

    result = GARCHResult(
        product=product,
        family=family,
        fitted=True,
        omega=float(omega),
        alpha=float(alpha),
        beta=float(beta),
        persistence=float(persistence),
        unconditional_var=float(unconditional_var),
        last_conditional_var=float(last_sigma2),
        forecast_var=float(forecast_var),
        forecast_vol=float(np.sqrt(max(forecast_var, 0))),
        n_obs=n,
        log_likelihood=float(ll),
        convergence_achieved=converged,
    )
    return result


# ── Full pipeline ──────────────────────────────────────────────────────────

def run_garch_analysis(
    log_returns: pd.DataFrame,
    wn_report: WhiteNoiseReport | None = None,
) -> GARCHReport:
    """Fit GARCH(1,1) to all ARCH-affected products.

    If wn_report is None, runs white noise classification first.
    """
    if wn_report is None:
        wn_report = classify_all(log_returns)

    # Identify ARCH-affected products
    arch_products = [
        p for p, r in wn_report.results.items()
        if r.has_arch
    ]

    report = GARCHReport(arch_affected_products=arch_products)

    for product in arch_products:
        col = f"{product}_logret"
        if col not in log_returns.columns:
            continue
        s = log_returns[col].dropna().values
        report.results[product] = fit_garch11(s, product=product)

    return report


# ── Quoting strategy ───────────────────────────────────────────────────────

def vol_adapted_quotes(
    garch_report: GARCHReport,
    spreads: pd.DataFrame,
    base_half_width: float = 1.0,  # multiplier on half-spread
) -> dict[str, dict[str, Any]]:
    """Generate vol-adapted quoting parameters for ARCH-affected products.

    Logic:
      - When forecast_vol > 1.2 * unconditional_vol → widen by ratio
      - When forecast_vol < 0.8 * unconditional_vol → tighten by ratio
      - Otherwise → hold at base width
    """
    quoting = {}
    vol_params = garch_report.vol_adapted_quoting_params

    for product, params in vol_params.items():
        spread_col = f"{product}_spread"
        avg_spread = float(spreads[spread_col].dropna().mean()) if spread_col in spreads.columns else 10.0

        multiplier = params["base_width_multiplier"]
        half_spread = avg_spread / 2.0

        quoting[product] = {
            "family": PRODUCT_TO_FAMILY.get(product, ""),
            "bid_offset": -half_spread * multiplier * base_half_width,
            "ask_offset": half_spread * multiplier * base_half_width,
            "vol_multiplier": multiplier,
            "action": params["action"],
            "avg_spread": avg_spread,
        }

    return quoting
