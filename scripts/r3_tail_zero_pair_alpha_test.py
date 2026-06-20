#!/usr/bin/env python3
"""Test tail-zero paired with parity/smile fair-value filters."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analyzer.r3.alpha import evaluate_tail_zero_paired_alpha
from src.analyzer.r3.events import detect_tail_zero_flow_events
from src.analyzer.r3.loaders import load_market_tape, load_option_chain_view, load_trades

DEFAULT_OUT_JSON = ROOT / "reports" / "round-3" / "tail-zero-pair-alpha-test.json"
DEFAULT_OUT_MD = ROOT / "reports" / "round-3" / "tail-zero-pair-alpha-test.md"


def _clean(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def _fmt(value: Any, digits: int = 3) -> str:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return ""
    return f"{out:.{digits}f}" if math.isfinite(out) else ""


def _top(results: pd.DataFrame, metric: str, *, family: str | None = None, n: int = 10) -> list[dict[str, Any]]:
    if results.empty:
        return []
    work = results if family is None else results[results["rule_family"].eq(family)]
    if work.empty or metric not in work.columns:
        return []
    return [_clean(row) for row in work.sort_values(metric, ascending=False).head(n).to_dict("records")]


def _write_markdown(payload: dict[str, Any], path: Path) -> None:
    results = pd.DataFrame(payload["results"])
    long_passes = int(results.get("passed_tradeable_passive_long", pd.Series(dtype=bool)).sum())
    guard_passes = int(results.get("passed_short_guard", pd.Series(dtype=bool)).sum())
    lines = [
        "# Round 3 Tail-Zero Pair Alpha Test",
        "",
        f"Events: `{payload['event_count']}`",
        f"By day: `{payload['events_by_day']}`",
        "",
        "## Verdict",
        "",
        f"Tradeable passive-long fair-value pair passes: `{long_passes}`.",
        f"Fair-value short-guard pair passes: `{guard_passes}`.",
        "",
        "## Passing Long Pairs",
        "",
    ]
    if payload["passing_long_pairs"]:
        lines.extend(
            [
                "| Rule | Product | Horizon | N | Passive bid-exit | Min day | Alpha |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in payload["passing_long_pairs"]:
            lines.append(
                f"| `{row['rule_name']}` | `{row['target_product']}` | {row['horizon']} | "
                f"{row['signal_count']} | {_fmt(row['event_passive_bid1_exit_bid'])} | "
                f"{_fmt(row['min_day_passive_bid1_exit_bid'])} | "
                f"{_fmt(row['passive_bid1_exit_bid_alpha'])} |"
            )
    else:
        lines.append("None.")
    lines.extend(
        [
            "",
            "## Passing Short Guards",
            "",
        ]
    )
    if payload["passing_short_guards"]:
        lines.extend(
            [
                "| Rule | Product | Horizon | N | Avoided mid loss | Max day short markout | Smile resid |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in payload["passing_short_guards"]:
            lines.append(
                f"| `{row['rule_name']}` | `{row['target_product']}` | {row['horizon']} | "
                f"{row['signal_count']} | {_fmt(row['short_guard_avoided_mid_loss'])} | "
                f"{_fmt(row['max_day_short_ask1_exit_mid'])} | "
                f"{_fmt(row['event_smile_residual'], 5)} |"
            )
    else:
        lines.append("None.")
    lines.extend(
        [
            "",
            "## Top Diagnostic Long Pairs",
            "",
            "| Rule | Product | Horizon | N | Passive bid-exit | Min day | Alpha | Fair edge | Smile resid |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in payload["top_long_pairs"]:
        lines.append(
            f"| `{row['rule_name']}` | `{row['target_product']}` | {row['horizon']} | "
            f"{row['signal_count']} | {_fmt(row['event_passive_bid1_exit_bid'])} | "
            f"{_fmt(row['min_day_passive_bid1_exit_bid'])} | "
            f"{_fmt(row['passive_bid1_exit_bid_alpha'])} | "
            f"{_fmt(row['event_passive_intrinsic_edge'])} | "
            f"{_fmt(row['event_smile_residual'], 5)} |"
        )
    lines.extend(
        [
            "",
            "## Top Diagnostic Short Guards",
            "",
            "| Rule | Product | Horizon | N | Avoided mid loss | Max day short markout | Fair edge | Smile resid |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in payload["top_short_guards"]:
        lines.append(
            f"| `{row['rule_name']}` | `{row['target_product']}` | {row['horizon']} | "
            f"{row['signal_count']} | {_fmt(row['short_guard_avoided_mid_loss'])} | "
            f"{_fmt(row['max_day_short_ask1_exit_mid'])} | "
            f"{_fmt(row['event_passive_intrinsic_edge'])} | "
            f"{_fmt(row['event_smile_residual'], 5)} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Parity pair rules apply to `VEV_4000/4500`: tail-zero plus passive bid at or below intrinsic.",
            "- Smile pair rules apply to `VEV_5000/5100/5200`: tail-zero plus fitted-smile cheap/rich IV residual.",
            "- Long-pair passes still require all three days and positive future-bid exit after passive entry.",
            "- Short-guard passes mean the paired condition is a veto against shorting, not an automatic long.",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="ROUND_3")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    parser.add_argument("--min-samples", type=int, default=20)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tape = load_market_tape(args.data_dir)
    trades = load_trades(args.data_dir)
    chain = load_option_chain_view(args.data_dir, market_tape=tape, trades=trades)
    events = detect_tail_zero_flow_events(trades)
    results = evaluate_tail_zero_paired_alpha(
        tape,
        events,
        chain,
        min_samples=args.min_samples,
    )
    payload = {
        "event_count": int(len(events)),
        "events_by_day": {str(k): int(v) for k, v in events.groupby("day").size().to_dict().items()},
        "min_samples": int(args.min_samples),
        "result_count": int(len(results)),
        "passed_tradeable_passive_long_count": int(results["passed_tradeable_passive_long"].sum()) if not results.empty else 0,
        "passed_short_guard_count": int(results["passed_short_guard"].sum()) if not results.empty else 0,
        "passing_long_pairs": [
            _clean(row)
            for row in results[results["passed_tradeable_passive_long"]].to_dict("records")
        ]
        if not results.empty
        else [],
        "passing_short_guards": [
            _clean(row)
            for row in results[results["passed_short_guard"]].to_dict("records")
        ]
        if not results.empty
        else [],
        "top_long_pairs": _top(results, "event_passive_bid1_exit_bid", family="long_filter"),
        "top_short_guards": _top(results, "short_guard_avoided_mid_loss", family="short_guard"),
        "results": [_clean(row) for row in results.to_dict("records")],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    _write_markdown(payload, args.out_md)
    print(f"events={payload['event_count']} by_day={payload['events_by_day']}")
    print(
        "passes "
        f"long_pairs={payload['passed_tradeable_passive_long_count']} "
        f"short_guards={payload['passed_short_guard_count']}"
    )
    print(f"wrote={args.out_json}")
    print(f"wrote={args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
