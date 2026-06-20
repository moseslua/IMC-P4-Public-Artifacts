#!/usr/bin/env python3
"""Test whether the Round 3 tail-zero event has tradeable alpha."""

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

from src.analyzer.r3.alpha import evaluate_tail_zero_alpha
from src.analyzer.r3.events import detect_tail_zero_flow_events
from src.analyzer.r3.loaders import load_market_tape, load_trades

DEFAULT_OUT_JSON = ROOT / "reports" / "round-3" / "tail-zero-alpha-test.json"
DEFAULT_OUT_MD = ROOT / "reports" / "round-3" / "tail-zero-alpha-test.md"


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
    if not math.isfinite(out):
        return ""
    return f"{out:.{digits}f}"


def _top_rows(results: pd.DataFrame, metric: str, *, n: int = 10) -> list[dict[str, Any]]:
    if results.empty or metric not in results:
        return []
    return [
        _clean(row)
        for row in results.sort_values(metric, ascending=False).head(n).to_dict("records")
    ]


def _write_markdown(payload: dict[str, Any], path: Path) -> None:
    results = pd.DataFrame(payload["results"])
    lines = [
        "# Round 3 Tail-Zero Alpha Test",
        "",
        f"Events: `{payload['event_count']}`",
        f"By day: `{payload['events_by_day']}`",
        "",
        "## Verdict",
        "",
    ]
    passive_passes = int(results.get("passed_tradeable_passive_long", pd.Series(dtype=bool)).sum())
    aggressive_passes = int(results.get("passed_aggressive_long", pd.Series(dtype=bool)).sum())
    short_guard_passes = int(results.get("passed_short_guard", pd.Series(dtype=bool)).sum())
    predictive_passes = int(results.get("passed_predictive_mid", pd.Series(dtype=bool)).sum())
    if passive_passes == 0 and aggressive_passes == 0:
        lines.append("No robust long-entry alpha passed the execution-aware day-split gate.")
    else:
        lines.append(
            f"Long-entry candidates passed: passive `{passive_passes}`, aggressive `{aggressive_passes}`."
        )
    if short_guard_passes:
        lines.append(
            f"Short-guard alpha passed on `{short_guard_passes}` product/horizon/threshold groups."
        )
    if predictive_passes:
        lines.append(
            f"Predictive mid-return signal passed on `{predictive_passes}` groups, but this is not sufficient by itself."
        )
    lines.extend(
        [
            "",
            "## Best Passive Long Rows",
            "",
            "| min linked | product | horizon | n | feasible | event bid-exit | min day bid-exit | alpha | hit | mid return |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in payload["top_passive_bid_exit"]:
        lines.append(
            f"| {row['min_linked_count']} | `{row['target_product']}` | {row['horizon']} | "
            f"{row['event_count']} | {row['passive_bid1_feasible_count']} | "
            f"{_fmt(row['event_passive_bid1_exit_bid'])} | "
            f"{_fmt(row['min_day_passive_bid1_exit_bid'])} | "
            f"{_fmt(row['passive_bid1_exit_bid_alpha'])} | "
            f"{_fmt(row['passive_bid1_exit_bid_hit_rate'])} | "
            f"{_fmt(row['event_future_mid_return'])} |"
        )
    lines.extend(
        [
            "",
            "## Best Short-Guard Rows",
            "",
            "| min linked | product | horizon | n | avoided mid loss | max day short markout | event short markout | mid return |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in payload["top_short_guard"]:
        lines.append(
            f"| {row['min_linked_count']} | `{row['target_product']}` | {row['horizon']} | "
            f"{row['event_count']} | {_fmt(row['short_guard_avoided_mid_loss'])} | "
            f"{_fmt(row['max_day_short_ask1_exit_mid'])} | "
            f"{_fmt(row['event_short_ask1_exit_mid'])} | "
            f"{_fmt(row['event_future_mid_return'])} |"
        )
    lines.extend(
        [
            "",
            "## Gate Definitions",
            "",
            "- `passed_tradeable_passive_long`: feasible passive samples >= min samples, all three days present, mean passive bid+1 entry to future bid > 0, and minimum day mean > 0.",
            "- `passed_aggressive_long`: same, but buy current ask and exit future bid.",
            "- `passed_short_guard`: shorting inside the ask loses money on average and on every day, so the event is useful as a no-short filter.",
            "- Mid-return alpha is diagnostic only; it is not a promoted trading edge without executable fill and exit proof.",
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
    events = detect_tail_zero_flow_events(trades)
    results = evaluate_tail_zero_alpha(tape, events, min_samples=args.min_samples)
    payload = {
        "event_count": int(len(events)),
        "events_by_day": {str(k): int(v) for k, v in events.groupby("day").size().to_dict().items()},
        "min_samples": int(args.min_samples),
        "result_count": int(len(results)),
        "passed_tradeable_passive_long_count": int(results["passed_tradeable_passive_long"].sum()) if not results.empty else 0,
        "passed_aggressive_long_count": int(results["passed_aggressive_long"].sum()) if not results.empty else 0,
        "passed_short_guard_count": int(results["passed_short_guard"].sum()) if not results.empty else 0,
        "passed_predictive_mid_count": int(results["passed_predictive_mid"].sum()) if not results.empty else 0,
        "top_passive_bid_exit": _top_rows(results, "event_passive_bid1_exit_bid"),
        "top_short_guard": _top_rows(results, "short_guard_avoided_mid_loss"),
        "results": [_clean(row) for row in results.to_dict("records")],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    _write_markdown(payload, args.out_md)
    print(f"events={payload['event_count']} by_day={payload['events_by_day']}")
    print(
        "passes "
        f"passive_long={payload['passed_tradeable_passive_long_count']} "
        f"aggressive_long={payload['passed_aggressive_long_count']} "
        f"short_guard={payload['passed_short_guard_count']} "
        f"predictive_mid={payload['passed_predictive_mid_count']}"
    )
    print(f"wrote={args.out_json}")
    print(f"wrote={args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
