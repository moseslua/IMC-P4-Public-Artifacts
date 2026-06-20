#!/usr/bin/env python3
"""Distill Round 3 candidate specs into handoff artifacts, not live code."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Directory containing candidate JSON specs")
    parser.add_argument("--out", default="backtests/derived/r3-research/distilled-rules")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    src = Path(args.input)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    specs = []
    for path in sorted(src.glob("r3cand_*.json")):
        specs.append(json.loads(path.read_text()))
    lines = [
        "# R3 Distilled Rule Handoff",
        "",
        "This artifact is a manual strategy handoff. It intentionally does not generate live Trader code.",
        "Each candidate below has already passed the event-study promotion filters recorded in its JSON spec; it still needs a human strategy implementation and an InterceptFill backtest before submission.",
        "",
    ]
    execution_queue: list[dict[str, object]] = []
    for spec in specs:
        candidate_id = spec["candidate_id"]
        metrics = spec.get("metrics", {})
        products = list(spec.get("products", []))
        products_text = ", ".join(products)
        execution_queue.append(
            {
                "candidate_id": candidate_id,
                "products": products,
                "entry_predicate": spec.get("entry_predicate", {}),
                "exit_predicate": spec.get("exit_predicate", {}),
                "risk_caps": spec.get("risk_caps", {}),
                "required_review": [
                    "translate JSON predicate into a strategies/r3_* Trader by hand",
                    "run unit smoke for Trader.run(state)",
                    "run InterceptFill backtest on all R3 days",
                    "compare against no-trade and current best R3 baseline",
                    "reject if leave-one-day-out or per-product PnL regresses",
                ],
                "suggested_commands": [
                    "pytest tests/analyzer/r3 -q",
                    "python scripts/variant_compare.py <manual_strategy_stem>",
                ],
            }
        )
        lines.extend(
            [
                f"## {candidate_id}",
                "",
                f"- family: `{spec['candidate_family']}`",
                f"- products: `{products_text}`",
                f"- execution: `{spec['execution_style']}`",
                f"- evaluator: `{spec['evaluator']}`",
                f"- metrics: `{json.dumps(spec['metrics'], sort_keys=True)}`",
                f"- entry: `{json.dumps(spec['entry_predicate'], sort_keys=True)}`",
                f"- exit: `{json.dumps(spec['exit_predicate'], sort_keys=True)}`",
                f"- risk caps: `{json.dumps(spec['risk_caps'], sort_keys=True)}`",
                f"- live features: `{', '.join(spec.get('features_used', []))}`",
                f"- parent event ids: `{len(spec.get('parent_event_ids', []))}`",
                f"- parent study ids: `{len(spec.get('parent_study_ids', []))}`",
                f"- leave-one-day-out: `{metrics.get('passed_leave_one_day_out')}` min_day_mean=`{metrics.get('min_leave_one_day_mean_markout')}`",
                "",
                "Implementation checklist:",
                "",
                "1. Hand-code the predicate into a bounded `Trader` variant; do not paste or execute generated code.",
                "2. Keep max order size and max absolute position at or below the spec risk caps.",
                "3. Backtest with `InterceptFill` and compare against baseline plus no-trade controls.",
                "4. Reject the idea if any R3 day loses the positive markout pattern.",
                "",
            ]
        )
    (out / "distilled_rule_handoff.md").write_text("\n".join(lines) + "\n")
    (out / "backtest_handoff.json").write_text(json.dumps({"queue": execution_queue}, indent=2, sort_keys=True) + "\n")
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "candidate_count": len(specs),
                "candidate_ids": [spec["candidate_id"] for spec in specs],
                "artifacts": ["distilled_rule_handoff.md", "backtest_handoff.json"],
            },
            sort_keys=True,
        )
        + "\n"
    )
    print(f"wrote handoff for {len(specs)} candidates to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
