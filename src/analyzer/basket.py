"""Basket-arbitrage helpers for multi-component products.

Prosperity Round 2 (per lesson doc §Round 2) introduces baskets:
    Picnic Basket 1 = 6 Croissants + 3 Jams + 1 Djembe
    Picnic Basket 2 = 4 Croissants + 2 Jams

The canonical alpha: trade the PREMIUM between basket and components.
    premium(t) = basket_mid(t) − Σ weights · component_mid(t)

If premium has mean-reversion (ADF p < 0.05, or |AC(1)| large), a simple
z-score strategy harvests the oscillation. This module provides the math
helpers for that pipeline — composition registry, premium series computation,
rolling z-score, half-life estimation. The strategy layer wires them in.

No Prosperity-4 product names are hardcoded here — R1 products (OSMIUM,
PEPPER) aren't baskets, and R2 products are unknown until data drops. The
caller passes a `Basket` spec.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np


@dataclass(frozen=True)
class Basket:
    """A basket's composition.

    Attributes:
        name: Display symbol for the basket (e.g. "PICNIC_BASKET_1").
        components: Mapping component_symbol → integer weight per 1 basket.

    Example:
        Basket(name="PICNIC_BASKET_1",
               components={"CROISSANTS": 6, "JAMS": 3, "DJEMBE": 1})
    """
    name: str
    components: dict[str, int] = field(default_factory=dict)

    def theoretical_price(self, component_mids: dict[str, float]) -> float | None:
        """Return Σ weights · component_mid, or None if any component is missing."""
        total = 0.0
        for comp, w in self.components.items():
            m = component_mids.get(comp)
            if m is None:
                return None
            total += w * m
        return total

    def premium(
        self, basket_mid: float, component_mids: dict[str, float]
    ) -> float | None:
        """Return basket_mid − theoretical_price, or None if incomplete."""
        theo = self.theoretical_price(component_mids)
        if theo is None:
            return None
        return basket_mid - theo


def rolling_zscore(
    series: list[float], window: int
) -> float | None:
    """Z-score of the last element vs a rolling window ending at that element.

    Returns None if fewer than `window` samples are available or window std=0.
    Use this at runtime — O(window) per call; for backtests, prefer the
    numpy version below.
    """
    if len(series) < window:
        return None
    tail = series[-window:]
    mean = sum(tail) / window
    sq = sum((x - mean) ** 2 for x in tail) / window
    std = math.sqrt(sq)
    if std <= 0:
        return None
    return (tail[-1] - mean) / std


def rolling_zscore_np(series: np.ndarray, window: int) -> np.ndarray:
    """Vectorised rolling z-score of entire series.

    Returns an array of the same length as `series`; entries before window-1
    are NaN. Suitable for backtests/analysis, not for runtime strategies.
    """
    s = np.asarray(series, dtype=float)
    n = len(s)
    out = np.full(n, np.nan)
    if n < window:
        return out
    # rolling mean + std via cumulative sums (O(n) vs O(n·window))
    cs = np.concatenate(([0.0], np.cumsum(s)))
    cs2 = np.concatenate(([0.0], np.cumsum(s * s)))
    window_sum = cs[window:] - cs[:-window]
    window_sum2 = cs2[window:] - cs2[:-window]
    mean = window_sum / window
    var = window_sum2 / window - mean * mean
    std = np.sqrt(np.maximum(var, 0.0))
    z = np.where(std > 0, (s[window - 1:] - mean) / std, np.nan)
    out[window - 1 :] = z
    return out


def half_life_ar1(series: np.ndarray) -> float:
    """Estimate AR(1) mean-reversion half-life.

    Fits x_{t+1} − μ = φ (x_t − μ) + ε by OLS; returns −log(2)/log(|φ|).
    Useful for: picking the z-score window (half-life × 3–5 is usually good).

    Returns +inf if φ is not in (0, 1) (i.e., not a decaying AR(1)).
    """
    s = np.asarray(series, dtype=float)
    s = s[~np.isnan(s)]
    if len(s) < 20:
        return float("inf")
    mu = s.mean()
    x = s[:-1] - mu
    y = s[1:] - mu
    denom = (x * x).sum()
    if denom <= 0:
        return float("inf")
    phi = float((x * y).sum() / denom)
    if phi <= 0 or phi >= 1:
        return float("inf")
    return float(-math.log(2) / math.log(phi))


def adf_like_pvalue(series: np.ndarray, max_lag: int = 0) -> float:
    """Crude Dickey-Fuller test without statsmodels.

    Runs the regression Δx_t = α + β·x_{t-1} + ε and computes the t-statistic
    on β. Returns a *rough* one-sided p-value using the standard normal
    approximation (NOT the proper DF distribution — for that use statsmodels).

    Treat output as directional: p < 0.05 = "likely mean-reverting";
    p > 0.1 = "not obviously mean-reverting". Do NOT publish these
    as stats-rigorous p-values.
    """
    from scipy import stats

    s = np.asarray(series, dtype=float)
    s = s[~np.isnan(s)]
    if len(s) < 30:
        return 1.0
    y = np.diff(s)
    x = s[:-1]
    # Regression: y = α + β·x + ε
    X = np.column_stack([np.ones_like(x), x])
    # OLS
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ beta
    resid = y - y_hat
    dof = len(y) - 2
    sigma2 = float((resid * resid).sum() / dof) if dof > 0 else 0.0
    if sigma2 <= 0:
        return 1.0
    xtx_inv = np.linalg.inv(X.T @ X)
    se_beta = float(np.sqrt(sigma2 * xtx_inv[1, 1]))
    if se_beta <= 0:
        return 1.0
    t_stat = float(beta[1] / se_beta)
    # Under H0 (unit root), β ≈ 0. Negative t-stat → reversion.
    # Approximate p-value using normal (NOT DF); conservative.
    p = float(stats.norm.cdf(t_stat))
    return p


def premium_series(
    basket: Basket,
    basket_mids: list[float],
    component_mids: dict[str, list[float]],
) -> np.ndarray:
    """Compute premium_t for every aligned timestep.

    Inputs are parallel lists: `basket_mids[t]` and `component_mids[comp][t]`.
    Missing values (None / NaN) propagate — entries where ANY input is missing
    become NaN in the output.
    """
    n = len(basket_mids)
    for comp, series in component_mids.items():
        if len(series) != n:
            raise ValueError(
                f"length mismatch: basket has {n} samples, "
                f"component {comp} has {len(series)}"
            )
    out = np.full(n, np.nan)
    for t in range(n):
        b = basket_mids[t]
        if b is None or (isinstance(b, float) and math.isnan(b)):
            continue
        comp_mids = {}
        complete = True
        for comp, series in component_mids.items():
            v = series[t]
            if v is None or (isinstance(v, float) and math.isnan(v)):
                complete = False
                break
            comp_mids[comp] = float(v)
        if not complete:
            continue
        theo = basket.theoretical_price(comp_mids)
        if theo is None:
            continue
        out[t] = float(b) - theo
    return out


# ---------------------------------------------------------------------------
# Basket registry (populated once R2 products land in data)
# ---------------------------------------------------------------------------
#
# NOTE: these are PLACEHOLDERS based on Prosperity-3 historical baskets.
# Round 2 of P4 might have different names and compositions. Update this
# registry as soon as R2 data arrives in data/raw/round-2/.

PROSPERITY_3_BASKETS: dict[str, Basket] = {
    "PICNIC_BASKET_1": Basket(
        name="PICNIC_BASKET_1",
        components={"CROISSANTS": 6, "JAMS": 3, "DJEMBE": 1},
    ),
    "PICNIC_BASKET_2": Basket(
        name="PICNIC_BASKET_2",
        components={"CROISSANTS": 4, "JAMS": 2},
    ),
}
