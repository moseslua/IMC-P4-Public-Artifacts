"""Contrarian / quote-skewing strategy module for mean-reverting R5 products.

Products with significant negative ACF1 exhibit mean-reversion:
  if r_{t} > 0, then E[r_{t+1}] < 0 (and vice versa).

KEY INSIGHT: Active contrarian trading (buy after dip, sell after rise)
is NOT profitable after transaction costs for any R5 product, even
ROBOT_DISHES (ACF1=-0.22). The spread consumes the theoretical edge.

The correct exploitation of negative ACF1 is **quote-skewing**:
  - After a down-tick: skew buy quote closer to mid (eager to buy)
  - After an up-tick: skew sell quote closer to mid (eager to sell)
  - This is the opposite of naive inventory management

This is essentially market-making with an asymmetric order book:
  the mean-reverting drift makes certain fills more valuable.

Key products (ranked by ACF1 magnitude):
  ROBOT_DISHES:         ACF1 = -0.222 (strongest signal in dataset)
  OXYGEN_SHAKE_EB:     ACF1 = -0.118
  ROBOT_IRONING:       ACF1 = -0.121
  OXYGEN_SHAKE_CHOC:   ACF1 = -0.082
  SNACKPACK_CHOCOLATE: ACF1 = -0.031
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .families import PRODUCT_TO_FAMILY
from .white_noise import WhiteNoiseReport, classify_all


# ── Constants ──────────────────────────────────────────────────────────────

MIN_ACF1_FOR_SKEW = -0.05  # below this, quote-skewing is worthwhile
MIN_ACF1_FOR_LISTING = -0.03  # below this, list as "mild mean-reverting"


# ── Data classes ────────────────────────────────────────────────────────────

@dataclass
class ContrarianResult:
    """Contrarian / quote-skewing analysis for a single product."""
    product: str
    family: str
    acf1: float = 0.0
    vol_per_tick: float = 0.0
    avg_spread: float = 0.0
    contrarian_edge_theoretical: float = 0.0  # |ACF1|*vol*mid (no tx cost)
    mm_edge: float = 0.0  # spread/2 per fill
    signal_mm_ratio: float = 0.0  # theoretical (misleading for active trading)
    backtest_sharpe_no_tx: float = 0.0
    backtest_sharpe_with_tx: float = 0.0
    backtest_pnl_no_tx: float = 0.0
    backtest_pnl_with_tx: float = 0.0
    kurtosis: float = 0.0
    arch_p: float = 1.0
    is_skew_candidate: bool = False  # ACF1 < MIN_ACF1_FOR_SKEW
    is_mild_reverting: bool = False  # ACF1 < MIN_ACF1_FOR_LISTING
    skew_direction: str = ""  # "contrarian" for negative ACF1
    recommended_strategy: str = "market_making"


@dataclass
class ContrarianReport:
    """Contrarian analysis for all mean-reverting products."""
    results: dict[str, ContrarianResult] = field(default_factory=dict)

    @property
    def skew_candidates(self) -> list[ContrarianResult]:
        """Products where quote-skewing is recommended."""
        return sorted(
            [r for r in self.results.values() if r.is_skew_candidate],
            key=lambda r: r.acf1,
        )

    @property
    def mild_reverters(self) -> list[ContrarianResult]:
        """Products with mild mean-reversion (not worth skewing)."""
        return sorted(
            [r for r in self.results.values()
             if r.is_mild_reverting and not r.is_skew_candidate],
            key=lambda r: r.acf1,
        )


# ── Contrarian backtest ────────────────────────────────────────────────────

def _contrarian_backtest(
    returns: np.ndarray,
    spread: float,
    threshold_sigma: float = 1.0,
) -> dict[str, float]:
    """Contrarian backtest: both with and without transaction costs.

    Active contrarian: buy after down-tick exceeding threshold,
    sell after up-tick exceeding threshold.

    Returns both with-tx and without-tx Sharpe to show that
    the signal exists but is consumed by the spread.
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    n = len(r)

    if n < 100:
        return {
            "sharpe_no_tx": 0.0, "sharpe_with_tx": 0.0,
            "pnl_no_tx": 0.0, "pnl_with_tx": 0.0,
        }

    vol = float(np.std(r))
    threshold = threshold_sigma * vol

    # Positions: +1 long, -1 short, 0 flat
    positions = np.zeros(n)
    for t in range(1, n):
        if r[t - 1] < -threshold:
            positions[t] = 1
        elif r[t - 1] > threshold:
            positions[t] = -1

    pnl = positions[:-1] * r[1:]
    pos_changes = np.abs(np.diff(positions))
    tx_cost = pos_changes * (spread / 2.0) / 10000.0

    net_pnl = pnl - tx_cost
    n_trades = int(np.sum(pos_changes > 0))

    sharpe_no_tx = float(
        np.mean(pnl) / (np.std(pnl) + 1e-10) * np.sqrt(10000)
    )
    sharpe_with_tx = float(
        np.mean(net_pnl) / (np.std(net_pnl) + 1e-10) * np.sqrt(10000)
    )

    return {
        "sharpe_no_tx": sharpe_no_tx,
        "sharpe_with_tx": sharpe_with_tx,
        "pnl_no_tx": float(np.sum(pnl)),
        "pnl_with_tx": float(np.sum(net_pnl)),
        "trades": n_trades,
    }


# ── Per-product analysis ────────────────────────────────────────────────────

def analyze_contrarian(
    product: str,
    log_returns: pd.DataFrame,
    spreads: pd.DataFrame,
    wn_result: Any | None = None,
) -> ContrarianResult:
    """Run contrarian analysis for a single product."""
    col = f"{product}_logret"
    spread_col = f"{product}_spread"

    family = PRODUCT_TO_FAMILY.get(product, "")

    if col not in log_returns.columns:
        return ContrarianResult(product=product, family=family)

    s = log_returns[col].dropna().values
    vol = float(np.std(s))

    avg_spread = (
        float(spreads[spread_col].dropna().mean())
        if spread_col in spreads.columns
        else 0.0
    )
    mm_edge = avg_spread / 2.0

    acf1 = 0.0
    kurt = 0.0
    arch_p = 1.0
    if wn_result is not None:
        acf1 = wn_result.acf1
        kurt = wn_result.excess_kurtosis
        arch_p = wn_result.arch_lm_p
    else:
        acf1 = float(np.corrcoef(s[1:], s[:-1])[0, 1])
        from scipy.stats import kurtosis as _kurt
        kurt = float(_kurt(s))

    # Theoretical contrarian edge (ignoring tx costs)
    theoretical_edge = abs(acf1) * vol * 10000.0 if acf1 < 0 else 0.0
    signal_mm_ratio = (
        theoretical_edge / mm_edge if mm_edge > 0 else 0.0
    )

    # Run backtest at best threshold
    best_no_tx = 0.0
    best_with_tx = 0.0
    best_pnl_no_tx = 0.0
    best_pnl_with_tx = 0.0
    for sigma_mult in [1.0, 1.5, 2.0]:
        bt = _contrarian_backtest(s, avg_spread, threshold_sigma=sigma_mult)
        if bt["sharpe_no_tx"] > best_no_tx:
            best_no_tx = bt["sharpe_no_tx"]
            best_with_tx = bt["sharpe_with_tx"]
            best_pnl_no_tx = bt["pnl_no_tx"]
            best_pnl_with_tx = bt["pnl_with_tx"]

    is_skew = acf1 < MIN_ACF1_FOR_SKEW
    is_mild = acf1 < MIN_ACF1_FOR_LISTING and not is_skew

    # Strategy recommendation
    if is_skew:
        strategy = "mm_with_quote_skewing"
    elif wn_result is not None and wn_result.has_arch:
        strategy = "mm_vol_adapted"
    elif wn_result is not None and wn_result.is_iid:
        strategy = "pure_market_making"
    else:
        strategy = "market_making"

    return ContrarianResult(
        product=product,
        family=family,
        acf1=acf1,
        vol_per_tick=vol,
        avg_spread=avg_spread,
        contrarian_edge_theoretical=theoretical_edge,
        mm_edge=mm_edge,
        signal_mm_ratio=signal_mm_ratio,
        backtest_sharpe_no_tx=best_no_tx,
        backtest_sharpe_with_tx=best_with_tx,
        backtest_pnl_no_tx=best_pnl_no_tx,
        backtest_pnl_with_tx=best_pnl_with_tx,
        kurtosis=kurt,
        arch_p=arch_p,
        is_skew_candidate=is_skew,
        is_mild_reverting=is_mild,
        skew_direction="contrarian" if acf1 < 0 else "",
        recommended_strategy=strategy,
    )


# ── Full pipeline ──────────────────────────────────────────────────────────

def run_contrarian_analysis(
    log_returns: pd.DataFrame,
    spreads: pd.DataFrame,
    wn_report: WhiteNoiseReport | None = None,
) -> ContrarianReport:
    """Run contrarian analysis on all products."""
    if wn_report is None:
        wn_report = classify_all(log_returns)

    report = ContrarianReport()

    for product, wn_result in wn_report.results.items():
        # Analyze all products that have any non-zero ACF1
        # or that the white noise report flagged as non-IID
        if wn_result.acf1 < MIN_ACF1_FOR_LISTING or not wn_result.is_iid:
            report.results[product] = analyze_contrarian(
                product, log_returns, spreads, wn_result=wn_result,
            )

    return report


# ── Strategy assignment ────────────────────────────────────────────────────

def assign_strategies(
    wn_report: WhiteNoiseReport,
    contrarian_report: ContrarianReport,
    garch_report: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Assign optimal strategy to each product.

    Hierarchy:
      1. mm_with_quote_skewing — ACF1 < -0.05 (strong mean-reversion)
      2. mm_vol_adapted — ARCH effects, no strong ACF
      3. pure_market_making — IID Gaussian, no adverse selection
      4. market_making — default for everything else
    """
    strategies = {}

    for product, wn in wn_report.results.items():
        contrarian = contrarian_report.results.get(product)

        if contrarian and contrarian.is_skew_candidate:
            strategies[product] = {
                "strategy": "mm_with_quote_skewing",
                "params": {
                    "acf1": contrarian.acf1,
                    "skew_direction": "contrarian",
                    "skew_magnitude": abs(contrarian.acf1),
                    "vol_per_tick": contrarian.vol_per_tick,
                    "bt_sharpe_no_tx": contrarian.backtest_sharpe_no_tx,
                    "bt_sharpe_with_tx": contrarian.backtest_sharpe_with_tx,
                },
                "evidence": (
                    f"ACF1={contrarian.acf1:+.4f}, "
                    f"signal(no-tx)={contrarian.backtest_sharpe_no_tx:.2f}, "
                    f"signal(with-tx)={contrarian.backtest_sharpe_with_tx:.2f}"
                ),
            }
        elif wn.has_arch and garch_report and product in garch_report.results:
            gr = garch_report.results[product]
            if gr.fitted:
                strategies[product] = {
                    "strategy": "mm_vol_adapted",
                    "params": {
                        "garch_alpha": gr.alpha,
                        "garch_beta": gr.beta,
                        "persistence": gr.persistence,
                    },
                    "evidence": (
                        f"ARCH p={wn.arch_lm_p:.2e}, "
                        f"GARCH({gr.alpha:.3f},{gr.beta:.3f})"
                    ),
                }
        elif wn.is_iid:
            strategies[product] = {
                "strategy": "pure_market_making",
                "params": {},
                "evidence": (
                    f"IID {wn.classification}, "
                    f"no adverse selection"
                ),
            }
        else:
            strategies[product] = {
                "strategy": "market_making",
                "params": {},
                "evidence": f"classification={wn.classification}",
            }

    return strategies
