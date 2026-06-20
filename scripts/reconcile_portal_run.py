#!/usr/bin/env python3
"""Forced-replay reconciliation CLI.

Replay a portal download through our fill model(s), write per-run reports,
and optionally produce a cross-run scorecard.

Usage:
    # Smoke a single log
    python scripts/reconcile_portal_run.py performance/287517/287517.log

    # A/B both fill models
    python scripts/reconcile_portal_run.py performance/287517/287517.log --all-models

    # Full validation set (287517, 282720, 288091) with all combinations
    python scripts/reconcile_portal_run.py --validation-set --all-models --both-limit-rules
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from src.backtester.reconcile import (
    parse_portal_log,
    replay_portal_run,
    write_run_report,
    write_report,
)
from src.backtester.reconcile.rust_bridge import replay_portal_run_rust


VALIDATION_SET = ["287517", "282720", "288091"]
MODELS = ["accel", "intercept"]
RULES = ["keep_one_side", "cancel_all"]


def _resolve_portal_log(sid: str) -> Path:
    """Locate <sid>.log under backtests/portal/<round>/<sid>/.

    Falls back to the legacy `performance/<sid>/<sid>.log` path for
    pre-migration compatibility.
    """
    for cand in Path("backtests/portal").glob(f"*/{sid}/{sid}.log"):
        return cand
    legacy = Path(f"performance/{sid}/{sid}.log")
    if legacy.is_file():
        return legacy
    raise FileNotFoundError(
        f"No log for submission {sid} under backtests/portal/ or performance/."
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Forced-replay reconciliation of a Prosperity portal download.",
    )
    p.add_argument(
        "log_path", nargs="?", type=Path,
        help="Path to backtests/portal/<round>/<id>/<id>.log "
             "(required unless --validation-set).",
    )
    p.add_argument(
        "--model", choices=MODELS, default="intercept",
        help="Fill model to use (default: intercept).",
    )
    p.add_argument(
        "--all-models", action="store_true",
        help="Run with both AcceleratedFill and InterceptFill.",
    )
    p.add_argument(
        "--limit-rule", choices=RULES, default="keep_one_side",
        help="Position-limit rule (default: keep_one_side).",
    )
    p.add_argument(
        "--both-limit-rules", action="store_true",
        help="Run with both position-limit rules.",
    )
    p.add_argument(
        "--out-dir", type=Path, default=None,
        help="Per-run output dir (default: backtests/derived/verification/<submission_id>/).",
    )
    p.add_argument(
        "--validation-set", action="store_true",
        help=f"Run against the fixed validation set {VALIDATION_SET}.",
    )
    p.add_argument(
        "--state-mode", choices=["oracle", "accumulate"], default="oracle",
        help="oracle: reset position to GT each tick (diagnostic). "
             "accumulate: carry our fills forward (end-to-end drift test).",
    )
    p.add_argument(
        "--engine", choices=["python", "rust"], default="python",
        help="Matcher engine. python: run our fill model (default). "
             "rust: invoke vendored Rust backtester + parse its fills.",
    )
    p.add_argument(
        "--scorecard-path", type=Path,
        default=Path("backtests/derived/verification/backtest-engine-report.md"),
        help="Cross-run scorecard output path.",
    )
    p.add_argument(
        "--engine-parity", action="store_true",
        help="Run Python intercept + Rust on each log and emit "
             "backtests/derived/verification/engine-parity-report.md.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Determine log paths
    if args.validation_set:
        log_paths = [_resolve_portal_log(sid) for sid in VALIDATION_SET]
    else:
        if args.log_path is None:
            print("error: either provide a log_path or --validation-set",
                  file=sys.stderr)
            return 2
        log_paths = [args.log_path]

    for lp in log_paths:
        if not lp.is_file():
            print(f"error: log not found: {lp}", file=sys.stderr)
            return 2

    models = MODELS if args.all_models else [args.model]
    rules = RULES if args.both_limit_rules else [args.limit_rule]

    print(f"plan: {len(log_paths)} log(s) × {len(models)} model(s) × {len(rules)} rule(s) "
          f"= {len(log_paths) * len(models) * len(rules)} run(s)", file=sys.stderr)

    all_results = []
    t_start = time.perf_counter()
    for lp in log_paths:
        print(f"parsing {lp} ...", file=sys.stderr)
        run = parse_portal_log(lp)
        print(f"  {run.submission_id}: {len(run.ticks)} ticks, products={run.products}",
              file=sys.stderr)

        if args.engine == "rust":
            label = f"{run.submission_id}/rust"
            print(f"replaying {label} via Rust binary ...", file=sys.stderr)
            result = replay_portal_run_rust(run, lp)
            out_dir = args.out_dir or Path(
                f"backtests/derived/verification/{run.submission_id}"
            )
            # Rust goes under its own subdir to coexist with Python results
            out_dir = out_dir / "rust__cancel_all"
            paths = write_run_report(result, out_dir)
            print(f"  wrote {paths['summary']} "
                  f"(wall {result.meta.wall_seconds:.2f}s)", file=sys.stderr)
            all_results.append(result)
            continue

        for model in models:
            for rule in rules:
                label = f"{run.submission_id}/{model}/{rule}"
                print(f"replaying {label} ...", file=sys.stderr)
                result = replay_portal_run(
                    run, fill_model_name=model, position_limit_rule=rule,
                    state_mode=args.state_mode,
                )
                # Each (model, rule) gets its own subdir to avoid clobbering
                out_dir = args.out_dir or Path(
                    f"backtests/derived/verification/{run.submission_id}"
                )
                if args.all_models or args.both_limit_rules:
                    # Disambiguate artifacts in multi-config mode
                    out_dir = out_dir / f"{model}__{rule}"
                paths = write_run_report(result, out_dir)
                print(f"  wrote {paths['summary']} "
                      f"(wall {result.meta.wall_seconds:.2f}s)", file=sys.stderr)
                all_results.append(result)

    # Engine-parity orchestration: run Python intercept + Rust, write parity scorecard
    if args.engine_parity:
        parity_py_results = []
        parity_rust_results = []
        for lp in log_paths:
            run = parse_portal_log(lp)
            print(f"parity/python intercept on {run.submission_id} ...", file=sys.stderr)
            parity_py_results.append(
                replay_portal_run(run, fill_model_name="intercept",
                                  position_limit_rule="keep_one_side",
                                  state_mode="oracle")
            )
            print(f"parity/rust on {run.submission_id} ...", file=sys.stderr)
            parity_rust_results.append(replay_portal_run_rust(run, lp))
        parity_path = Path("backtests/derived/verification/engine-parity-report.md")
        print(f"writing parity scorecard to {parity_path} ...", file=sys.stderr)
        write_report(
            "parity",
            parity_path,
            python_results=parity_py_results,
            rust_results=parity_rust_results,
        )

    if len(all_results) > 1:
        print(f"writing scorecard to {args.scorecard_path} ...", file=sys.stderr)
        write_report("per_run", args.scorecard_path, results=all_results)

    dt = time.perf_counter() - t_start
    print(f"done in {dt:.2f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
