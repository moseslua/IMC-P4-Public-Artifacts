#!/usr/bin/env python3
"""Backtest the distilled R3 research candidate with InterceptFill."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backtester.engine import BacktestEngine
from src.backtester.event_log import BacktestConfig, EventLog
from src.options.r3 import R3_POSITION_LIMITS


DEFAULT_STRATEGY = ROOT / "strategies" / "r3_research_hydrogel_extreme.py"
DEFAULT_OUT = ROOT / "backtests" / "derived" / "r3-research" / "execution"
STRATEGY_DIR = ROOT / "strategies"


class NoTradeTrader:
    def run(self, state: Any) -> tuple[dict[str, list[Any]], int, str]:
        return {}, 0, ""


def _load_trader(path: Path) -> Any:
    module_name = f"r3_distilled_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.Trader()


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _validate_strategy_path(path: Path, *, allow_strategy_exec: bool) -> Path:
    if not allow_strategy_exec:
        raise SystemExit(
            "Refusing to import strategy code without --allow-strategy-exec. "
            "This script executes the selected Trader class locally."
        )
    resolved = path.expanduser().resolve()
    strategy_dir = STRATEGY_DIR.resolve()
    if resolved.suffix != ".py" or not _is_relative_to(resolved, strategy_dir):
        raise SystemExit(f"Refusing to import strategy outside {strategy_dir}: {resolved}")
    return resolved


def _final_pnl(log: EventLog) -> tuple[float, dict[str, float], int]:
    if not log.events:
        return 0.0, {}, 0
    final = log.events[-1]
    product_pnl = {product: float(value) for product, value in final.pnl.items()}
    fills = sum(len(event.fills) for event in log.events)
    return sum(product_pnl.values()), product_pnl, fills


def _run_one(trader: Any, *, data_dir: str, day: int) -> tuple[float, dict[str, float], int]:
    config = BacktestConfig(
        fill_model="intercept",
        data_dir=data_dir,
        position_limits=R3_POSITION_LIMITS,
        capture_detail=False,
    )
    engine = BacktestEngine(config)
    return _final_pnl(engine.run(trader, 3, day))


def _write_markdown(payload: dict[str, Any], out: Path) -> None:
    rows = payload["rows"]
    lines = [
        "# R3 Distilled Candidate Backtest",
        "",
        f"Strategy: `{payload['strategy_path']}`",
        "Fill model: `intercept`",
        "Implementation guardrails: passive inside-spread quote only, max absolute target position 20, max order size 5, inline fresh-trade diff.",
        "Runner guardrail: strategy import requires explicit `--allow-strategy-exec` and a path under repo `strategies/`.",
        "",
        "| Day | Candidate PnL | Baseline PnL | Delta | Fills | Hydrogel PnL |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['day']} | {row['candidate_total_pnl']:.2f} | "
            f"{row['baseline_total_pnl']:.2f} | {row['delta_total_pnl']:.2f} | "
            f"{row['candidate_fills']} | {row['candidate_product_pnl'].get('HYDROGEL_PACK', 0.0):.2f} |"
        )
    lines.extend(
        [
            "",
            f"Total candidate PnL: `{payload['candidate_total_pnl']:.2f}`",
            f"Total baseline PnL: `{payload['baseline_total_pnl']:.2f}`",
            f"Total delta: `{payload['delta_total_pnl']:.2f}`",
            "",
            "Candidate traceability:",
            "",
            "- `r3cand_5daec2981421`: `near_extreme_buy` on `HYDROGEL_PACK`, h=1000.",
            "- `r3cand_85a35c3b7f77`: `near_extreme_sell` on `HYDROGEL_PACK`, h=1000.",
        ]
    )
    out.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", type=Path, default=DEFAULT_STRATEGY)
    parser.add_argument("--data-dir", default="ROUND_3")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--days", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument(
        "--allow-strategy-exec",
        action="store_true",
        help="Allow importing and executing the selected strategy file.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    strategy_path = _validate_strategy_path(args.strategy, allow_strategy_exec=args.allow_strategy_exec)
    args.out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for day in args.days:
        candidate_total, candidate_products, candidate_fills = _run_one(
            _load_trader(strategy_path),
            data_dir=args.data_dir,
            day=int(day),
        )
        baseline_total, baseline_products, baseline_fills = _run_one(
            NoTradeTrader(),
            data_dir=args.data_dir,
            day=int(day),
        )
        rows.append(
            {
                "day": int(day),
                "candidate_total_pnl": candidate_total,
                "candidate_product_pnl": candidate_products,
                "candidate_fills": candidate_fills,
                "baseline_total_pnl": baseline_total,
                "baseline_product_pnl": baseline_products,
                "baseline_fills": baseline_fills,
                "delta_total_pnl": candidate_total - baseline_total,
            }
        )

    payload = {
        "strategy_path": str(strategy_path),
        "data_dir": args.data_dir,
        "fill_model": "intercept",
        "days": list(args.days),
        "candidate_total_pnl": sum(row["candidate_total_pnl"] for row in rows),
        "baseline_total_pnl": sum(row["baseline_total_pnl"] for row in rows),
        "delta_total_pnl": sum(row["delta_total_pnl"] for row in rows),
        "rows": rows,
    }
    (args.out / "r3_distilled_backtest.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    pd.DataFrame(rows).to_csv(args.out / "r3_distilled_backtest.csv", index=False)
    _write_markdown(payload, args.out / "r3_distilled_backtest.md")
    print(
        f"candidate={payload['candidate_total_pnl']:.2f} "
        f"baseline={payload['baseline_total_pnl']:.2f} "
        f"delta={payload['delta_total_pnl']:.2f}"
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
