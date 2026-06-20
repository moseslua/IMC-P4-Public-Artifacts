"""Atlas/report generation (Phase 5).

Generates:
1. Atlas document — HTML dashboard
2. Structural report — text summary
3. White noise classification report
4. GARCH volatility report
5. Contrarian strategy report
6. RNN verdict — explicit pass/fail
7. Reproducibility manifest
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .structural import StructuralReport, TierAssignment


def format_tier_assignments(
    assignments: dict[str, TierAssignment],
) -> str:
    """Format tier assignments as text table."""
    lines = [
        "| Family | Initial | Final | Reason |",
        "|--------|---------|-------|--------|",
    ]
    for fam_name in sorted(assignments.keys()):
        a = assignments[fam_name]
        reason = a.reassignment_reason or "—"
        if len(reason) > 50:
            reason = reason[:47] + "..."
        lines.append(
            f"| {fam_name} | T{a.initial_tier} "
            f"| T{a.final_tier} | {reason} |"
        )
    return "\n".join(lines)


def format_pebbles_results(results: dict[str, Any]) -> str:
    """Format PEBBLES basket results as text."""
    lines = [
        f"Residual mean: {results.get('residual_mean', 0):.4f}",
        f"Residual std:  {results.get('residual_std', 0):.4f}",
        f"Hurst exponent: "
        f"{results.get('hurst_exponent', float('nan')):.4f}",
        f"Basket intact: {results.get('basket_intact', False)}",
    ]
    adf = results.get("adf_result")
    if adf:
        lines.append(f"ADF classification: {adf.classification}")
        for n, r in adf.results.items():
            lines.append(f"  N={n}: p={r['p_value']:.6f}")
    return "\n".join(lines)


def format_snackpack_results(results: dict[str, Any]) -> str:
    """Format SNACKPACK correlation results."""
    drift = results.get("drift_flags", [])
    lines = [f"Drift flags: {len(drift)}"]
    for flag in drift[:5]:
        lines.append(f"  {flag['pair']}: {flag['signs']}")
    return "\n".join(lines)


def generate_structural_report(report: StructuralReport) -> str:
    """Generate complete structural report as markdown text."""
    sections = [
        "# R5 Structural Report",
        f"Generated: {datetime.now().isoformat()}",
        "",
        "## Tier Assignments",
        format_tier_assignments(report.tier_assignments),
        "",
        "## PEBBLES Basket Identity",
        format_pebbles_results(report.pebbles_results),
        "",
        "## SNACKPACK Correlations",
        format_snackpack_results(report.snackpack_results),
        "",
        "## ANOVA (between-product variance)",
    ]

    for fam, res in sorted(report.anova_results.items()):
        mac = res.get("max_abs_corr", 0)
        bvp = res.get("between_var_pct", 0)
        sections.append(
            f"  {fam}: max_abs_corr={mac:.3f}, "
            f"between_var_pct={bvp:.2f}%"
        )

    sections.append("")
    sections.append("## Trade Sparsity")
    for fam, sp in sorted(report.trade_sparsity.items()):
        sections.append(f"  {fam}: {sp:.4f}")

    sections.append("")
    sections.append("## Same-data Limitation")
    sections.append(
        "The structural priors for tier assignment and all "
        "validation data (backtests, parameter estimates, "
        "RNN train/val/test) are derived from the same 3 "
        "days of R5 data. True out-of-sample validation "
        "requires a different day or a different round's "
        "data. Live trading performance may diverge from "
        "backtest results."
    )

    return "\n".join(sections)


# ── White Noise report ──────────────────────────────────────────────────────

def format_white_noise_report(wn_report: Any) -> str:
    """Format white noise classification report."""
    from .white_noise import WhiteNoiseReport

    if not isinstance(wn_report, WhiteNoiseReport):
        return "(no white noise report)"

    counts = wn_report.classification_counts

    descs = {
        "IID_GAUSSIAN": "Pure market-making",
        "IID_NON_GAUSSIAN": "MM with tail risk mgmt",
        "ACF_ARCH": "Contrarian + GARCH MM",
        "ACF_ONLY": "MM + contrarian overlay",
        "ARCH_ONLY": "MM with vol-adapted quoting",
    }

    sections = [
        "## White Noise Classification",
        "",
        "Spectral entropy ≈ 1.0 confirms flat power spectra "
        "(no periodic structure). Time-domain tests reveal "
        "three distinct white noise subtypes:",
        "",
        "| Classification | Count | Strategy |",
        "|---|---|---|",
    ]

    for cls in [
        "IID_GAUSSIAN", "IID_NON_GAUSSIAN",
        "ACF_ARCH", "ACF_ONLY", "ARCH_ONLY",
    ]:
        cnt = counts.get(cls, 0)
        if cnt > 0:
            sections.append(
                f"| {cls} | {cnt} | {descs.get(cls, '?')} |"
            )

    non_iid = wn_report.non_iid_products
    if non_iid:
        sections.append("")
        sections.append("### Non-IID Products (ranked by |ACF1|)")
        sections.append("")
        hdr = (
            "| Product | Family | ACF1 | |r|_ACF1 "
            "| Kurt | LB_p | ARCH_p | Class |"
        )
        sections.append(hdr)
        sections.append("|---|---|---|---|---|---|---|---|")
        for r in non_iid:
            sections.append(
                f"| {r.product} | {r.family} "
                f"| {r.acf1:+.4f} "
                f"| {r.abs_ret_acf1:+.4f} "
                f"| {r.excess_kurtosis:+.2f} "
                f"| {r.ljung_box_p10:.2e} "
                f"| {r.arch_lm_p:.2e} "
                f"| {r.classification} |"
            )

    contrarian = wn_report.contrarian_candidates
    if contrarian:
        sections.append("")
        sections.append("### Mean-Reverting Products")
        for r in contrarian:
            sections.append(
                f"- **{r.product}** ({r.family}): "
                f"ACF1={r.acf1:+.4f}, "
                f"{r.signal_classification}"
            )

    return "\n".join(sections)


# ── GARCH report ────────────────────────────────────────────────────────────

def format_garch_report(garch_report: Any) -> str:
    """Format GARCH analysis report."""
    from .garch import GARCHReport

    if not isinstance(garch_report, GARCHReport):
        return "(no GARCH report)"

    sections = [
        "## GARCH(1,1) Volatility Forecasting",
        "",
        f"ARCH-affected products: "
        f"{len(garch_report.arch_affected_products)}",
        "",
        "| Product | α | β | Persist | "
        "Uncond.Vol | Fcst.Vol | Action |",
        "|---|---|---|---|---|---|---|",
    ]

    for r in garch_report.fitted_products:
        uv = r.unconditional_var
        uncond_vol = (
            f"{np.sqrt(uv):.6f}"
            if uv > 0 and not np.isinf(uv)
            else "inf"
        )
        params = garch_report.vol_adapted_quoting_params.get(
            r.product, {}
        )
        action = params.get("action", "?")
        sections.append(
            f"| {r.product} | {r.alpha:.4f} "
            f"| {r.beta:.4f} "
            f"| {r.persistence:.4f} "
            f"| {uncond_vol} "
            f"| {r.forecast_vol:.6f} "
            f"| {action} |"
        )

    return "\n".join(sections)


# ── Contrarian report ───────────────────────────────────────────────────────

def format_contrarian_report(contrarian_report: Any) -> str:
    """Format contrarian analysis report."""
    from .contrarian import ContrarianReport

    if not isinstance(contrarian_report, ContrarianReport):
        return "(no contrarian report)"

    sections = [
        "## Contrarian Strategy Analysis",
        "",
        "Products with negative ACF1 exhibit mean-reversion. "
        "Contrarian overlay: buy after down-ticks, sell "
        "after up-ticks.",
        "",
        "### Primary (signal/MM > 0.5)",
        "",
        "| Product | ACF1 | Edge | MM | Ratio | Sharpe |",
        "|---|---|---|---|---|---|",
    ]

    for r in contrarian_report.primary_candidates:
        sections.append(
            f"| {r.product} | {r.acf1:+.4f} "
            f"| {r.contrarian_edge:.2f} "
            f"| {r.mm_edge:.2f} "
            f"| {r.signal_mm_ratio:.3f} "
            f"| {r.backtest_sharpe:.2f} |"
        )

    supp = contrarian_report.supplementary_candidates
    if supp:
        sections.append("")
        sections.append("### Supplementary (signal/MM ≤ 0.5)")
        sections.append("")
        sections.append(
            "| Product | ACF1 | Edge | MM | Ratio | Strategy |"
        )
        sections.append("|---|---|---|---|---|---|")
        for r in supp:
            sections.append(
                f"| {r.product} | {r.acf1:+.4f} "
                f"| {r.contrarian_edge:.2f} "
                f"| {r.mm_edge:.2f} "
                f"| {r.signal_mm_ratio:.3f} "
                f"| {r.recommended_strategy} |"
            )

    return "\n".join(sections)


# ── Strategy assignment report ──────────────────────────────────────────────

def format_strategy_assignment(strategies: dict[str, Any]) -> str:
    """Format strategy assignment table."""
    sections = [
        "## Strategy Assignments",
        "",
        "| Product | Strategy | Evidence |",
        "|---|---|---|",
    ]

    for prod in sorted(strategies.keys()):
        s = strategies[prod]
        strat = s["strategy"]
        ev = s.get("evidence", "")
        if len(ev) > 60:
            ev = ev[:57] + "..."
        sections.append(f"| {prod} | {strat} | {ev} |")

    return "\n".join(sections)


# ── Reproducibility manifest ────────────────────────────────────────────────

def generate_reproducibility_manifest() -> dict[str, Any]:
    """Generate reproducibility manifest."""
    import subprocess

    git_hash = "unknown"
    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        pass

    return {
        "git_hash": git_hash,
        "python_version": sys.version,
        "timestamp": datetime.now().isoformat(),
        "random_seeds": [42 + i for i in range(5)],
        "subsample_sizes": [500, 1000, 2000, 5000, 10000],
        "adf_p_threshold": 0.01,
        "engle_granger_p_threshold": 0.01,
        "rnn_direction_accuracy_gate": 0.55,
        "white_noise_lb_alpha": 0.01,
        "white_noise_arch_alpha": 0.01,
        "garch_p_threshold": 0.01,
        "contrarian_signal_mm_threshold": 0.5,
    }


def save_report(
    structural_report: StructuralReport,
    wn_report: Any = None,
    garch_report: Any = None,
    contrarian_report: Any = None,
    strategies: dict[str, Any] | None = None,
    output_dir: Path = Path("data/r5_processed/reports"),
) -> dict[str, Path]:
    """Save all report artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    # Structural report (markdown)
    text = generate_structural_report(structural_report)

    # Append white noise report
    if wn_report is not None:
        text += "\n\n" + format_white_noise_report(wn_report)

    # Append GARCH report
    if garch_report is not None:
        text += "\n\n" + format_garch_report(garch_report)

    # Append contrarian report
    if contrarian_report is not None:
        text += "\n\n" + format_contrarian_report(contrarian_report)

    # Append strategy assignments
    if strategies is not None:
        text += "\n\n" + format_strategy_assignment(strategies)

    p = output_dir / "structural_report.md"
    p.write_text(text)
    paths["structural_report"] = p

    # Reproducibility manifest (JSON)
    manifest = generate_reproducibility_manifest()
    p = output_dir / "reproducibility_manifest.json"
    p.write_text(json.dumps(manifest, indent=2))
    paths["manifest"] = p

    return paths
