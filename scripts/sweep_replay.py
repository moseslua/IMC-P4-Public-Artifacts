"""Portal-replay sweep harness — new-strategy A/B across portal logs.

Drives `BacktestEngine` against extracted portal activities logs with
own-trade filtering, producing a PnL matrix plus paired-A/B statistics.

Usage::

    # Single-log smoke test (delta should be $0)
    python scripts/sweep_replay.py \
        --variants strategies.generated.combined_r2_lift \
        --baseline strategies.generated.combined_r2_lift \
        --logs 287517

    # Real sweep across the R2 portal log ensemble
    python scripts/sweep_replay.py \
        --variants strategies.generated.combined_tilt_DE strategies.generated.combined_tilt_LS \
        --baseline strategies.generated.combined_r2_lift \
        --logs 286350 286788 287517 287540 287746 287860 288040 288091 \
        --invariant-products INTARIAN_PEPPER_ROOT
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.backtester.reconcile.portal_replay import (  # noqa: E402
    PairedStats,
    StrategyReplayResult,
    compute_paired_stats,
    replay_variant,
    verdict,
)
from scripts._variant_lib import write_paired_deltas, write_pnl_matrix  # noqa: E402


PERFORMANCE_ROOT = _REPO_ROOT / "performance"
SWEEP_ROOT = _REPO_ROOT / "backtests" / "derived" / "sweep-replay"


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_REPO_ROOT, text=True,
        ).strip()
    except Exception:
        return "unknown"


def _run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _variant_short(name: str) -> str:
    """Strip module prefix for display purposes."""
    return name.split(".")[-1]


def _write_summary(
    out_dir: Path,
    baseline_name: str,
    baseline_results: dict[str, StrategyReplayResult],
    variant_results: dict[str, dict[str, StrategyReplayResult]],
    products: list[str],
    invariance_violations: list[str],
    ship_t: float,
    ship_min_loss: float,
) -> None:
    path = out_dir / "summary.md"
    lines: list[str] = []
    lines.append(f"# Portal-replay sweep — {out_dir.name}")
    lines.append("")
    lines.append(f"Baseline: `{baseline_name}`  ·  logs: {len(baseline_results)}  "
                 f"·  variants: {len(variant_results)}  "
                 f"·  ship gate: t>{ship_t}, min_delta>-{ship_min_loss:.0f}")
    lines.append("")

    if invariance_violations:
        lines.append("## ERRORS — product-invariance violations")
        lines.append("")
        for v in invariance_violations:
            lines.append(f"- {v}")
        lines.append("")

    # Baseline context
    base_totals = [r.total_pnl for r in baseline_results.values()]
    if base_totals:
        mean_base = sum(base_totals) / len(base_totals)
        lines.append(f"## Baseline ensemble")
        lines.append("")
        lines.append(f"Mean total PnL across {len(base_totals)} logs: **{mean_base:+.1f}**  "
                     f"·  min: {min(base_totals):+.1f}  "
                     f"·  max: {max(base_totals):+.1f}")
        lines.append("")

    # Per-variant ranking
    ranked: list[tuple[str, PairedStats, str, str]] = []
    for vname, per_log in variant_results.items():
        pairs = sorted(set(baseline_results.keys()) & set(per_log.keys()))
        variant_pnls = [per_log[lid].total_pnl for lid in pairs]
        baseline_pnls = [baseline_results[lid].total_pnl for lid in pairs]
        stats = compute_paired_stats(variant_pnls, baseline_pnls)
        v, reason = verdict(stats, ship_t=ship_t, ship_min_loss=ship_min_loss)
        ranked.append((vname, stats, v, reason))
    ranked.sort(key=lambda x: (-x[1].mean_delta if x[1].mean_delta == x[1].mean_delta else 0))

    lines.append("## Variant ranking")
    lines.append("")
    lines.append("| variant | n | mean Δ | SE | t | min Δ | max Δ | verdict | reason |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|---|")
    for vname, stats, v, reason in ranked:
        lines.append(
            f"| `{_variant_short(vname)}` | {stats.n} | "
            f"{stats.mean_delta:+.1f} | {stats.paired_SE:.1f} | "
            f"{stats.t:.2f} | {stats.min_delta:+.1f} | {stats.max_delta:+.1f} | "
            f"**{v}** | {reason} |"
        )
    lines.append("")

    # Per-product per-variant breakdown
    lines.append("## Per-product paired deltas")
    lines.append("")
    for p in products:
        lines.append(f"### {p}")
        lines.append("| variant | mean Δ | SE | t |")
        lines.append("|---|---:|---:|---:|")
        for vname, per_log in variant_results.items():
            pairs = sorted(set(baseline_results.keys()) & set(per_log.keys()))
            v_pnls = [per_log[lid].product_pnls.get(p, 0.0) for lid in pairs]
            b_pnls = [baseline_results[lid].product_pnls.get(p, 0.0) for lid in pairs]
            s = compute_paired_stats(v_pnls, b_pnls)
            lines.append(
                f"| `{_variant_short(vname)}` | {s.mean_delta:+.1f} | {s.paired_SE:.1f} | {s.t:.2f} |"
            )
        lines.append("")

    path.write_text("\n".join(lines))


def _check_invariance(
    baseline_results: dict[str, StrategyReplayResult],
    variant_results: dict[str, dict[str, StrategyReplayResult]],
    products: list[str],
    tolerance: float,
) -> list[str]:
    violations: list[str] = []
    for vname, per_log in variant_results.items():
        for log_id, res in per_log.items():
            base = baseline_results[log_id]
            for p in products:
                diff = res.product_pnls.get(p, 0.0) - base.product_pnls.get(p, 0.0)
                if abs(diff) > tolerance:
                    violations.append(
                        f"variant `{_variant_short(vname)}` on log `{log_id}`: "
                        f"{p} Δ = {diff:+.2f} exceeds ±{tolerance}"
                    )
    return violations


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variants", nargs="+", required=True,
                   help="strategy module names (dotted), e.g. strategies.generated.combined_tilt_DE")
    p.add_argument("--baseline", required=True,
                   help="baseline module name for paired A/B")
    p.add_argument("--logs", nargs="+", required=True,
                   help="portal log IDs (resolved from backtests/portal/<round>/<id>/<id>.log)")
    p.add_argument("--out-dir", type=str, default=None,
                   help="output directory (default: backtests/derived/sweep-replay/<auto-run-id>)")
    p.add_argument("--invariant-products", nargs="*", default=[],
                   help="products asserted to be invariant vs baseline")
    p.add_argument("--invariance-tolerance", type=float, default=1.0)
    p.add_argument("--ship-t", type=float, default=3.0)
    p.add_argument("--ship-min-loss", type=float, default=300.0)
    p.add_argument("--allow-ragged", action="store_true",
                   help="permit logs with different day counts")
    args = p.parse_args(argv)

    # Ensure baseline is in variants list for bookkeeping consistency.
    variants_to_run = list(args.variants)
    if args.baseline not in variants_to_run:
        variants_to_run.insert(0, args.baseline)

    out_dir = Path(args.out_dir) if args.out_dir else (SWEEP_ROOT / _run_id())
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.info("writing outputs to %s", out_dir)

    # --- Phase 1: replay every (variant, log) pair ---
    matrix_rows: list[dict] = []
    results: dict[str, dict[str, StrategyReplayResult]] = {v: {} for v in variants_to_run}
    all_products: set[str] = set()
    day_counts: dict[str, int] = {}

    for log_id in args.logs:
        for vname in variants_to_run:
            logging.info("replay %s × log=%s", _variant_short(vname), log_id)
            try:
                res = replay_variant(vname, log_id, performance_root=PERFORMANCE_ROOT)
            except Exception as exc:
                logging.error("failed %s × %s: %s", vname, log_id, exc)
                continue
            results[vname][log_id] = res
            day_counts[log_id] = len(res.day_breakdown)
            all_products.update(res.product_pnls.keys())
            matrix_rows.append({
                "variant": _variant_short(vname),
                "log_id": log_id,
                "day_count": len(res.day_breakdown),
                "wall_seconds": res.wall_time_seconds,
                "product_pnls": res.product_pnls,
                "total_pnl": res.total_pnl,
            })
            logging.info(
                "  %s on %s: total=%+.1f  (%s)",
                _variant_short(vname), log_id, res.total_pnl,
                ", ".join(f"{k}={v:+.0f}" for k, v in res.product_pnls.items()),
            )

    products = sorted(all_products)

    # --- Ragged-log check ---
    distinct_day_counts = set(day_counts.values())
    if len(distinct_day_counts) > 1 and not args.allow_ragged:
        logging.error("logs have differing day counts: %s — pass --allow-ragged to override",
                      day_counts)
        return 2

    baseline_results = results[args.baseline]
    variant_results = {v: r for v, r in results.items() if v != args.baseline}

    # --- Invariance check ---
    violations = _check_invariance(
        baseline_results, variant_results,
        args.invariant_products, args.invariance_tolerance,
    )
    if violations:
        for v in violations:
            logging.error("INVARIANCE VIOLATION: %s", v)

    # --- Write outputs ---
    write_pnl_matrix(out_dir, matrix_rows, products)
    write_paired_deltas(out_dir, baseline_results, variant_results, products)
    _write_summary(
        out_dir, args.baseline, baseline_results, variant_results,
        products, violations, args.ship_t, args.ship_min_loss,
    )

    config = {
        "cli_args": vars(args),
        "variants": variants_to_run,
        "logs": args.logs,
        "baseline": args.baseline,
        "ship_gate_thresholds": {
            "ship_t": args.ship_t,
            "ship_min_loss": args.ship_min_loss,
        },
        "start_ts": matrix_rows[0].get("wall_seconds") if matrix_rows else None,
        "end_ts": time.time(),
        "git_commit": _git_commit(),
    }
    (out_dir / "run-config.json").write_text(json.dumps(config, indent=2, default=str))

    # --- Stdout summary ---
    print()
    for vname, per_log in variant_results.items():
        pairs = sorted(set(baseline_results.keys()) & set(per_log.keys()))
        v_pnls = [per_log[lid].total_pnl for lid in pairs]
        b_pnls = [baseline_results[lid].total_pnl for lid in pairs]
        stats = compute_paired_stats(v_pnls, b_pnls)
        v, reason = verdict(stats, ship_t=args.ship_t, ship_min_loss=args.ship_min_loss)
        print(f"  {_variant_short(vname):<35} mean_Δ={stats.mean_delta:+7.1f}  "
              f"SE={stats.paired_SE:5.1f}  t={stats.t:+5.2f}  [{v}] {reason}")

    if violations:
        logging.error("sweep has %d invariance violations — exit 2", len(violations))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
