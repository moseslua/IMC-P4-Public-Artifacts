#!/usr/bin/env python3
"""Extract canonical Round 3 events."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analyzer.r3.events import build_r3_events
from src.analyzer.r3.loaders import load_market_tape, load_option_chain_view, load_trades
from src.analyzer.r3.schemas import validate_events, validate_option_chain


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="ROUND_3")
    parser.add_argument(
        "--features",
        default=None,
        help="Feature directory or r3_option_chain.csv path used to reuse a precomputed option chain.",
    )
    parser.add_argument("--out", default="backtests/derived/r3-research/events")
    parser.add_argument("--days", nargs="*", type=int)
    parser.add_argument(
        "--skip-legacy-analyzer-events",
        action="store_true",
        help="Skip the existing analyzer.events registry adapter lane.",
    )
    return parser.parse_args()


def _option_chain_from_features(path_value: str | None, *, days: tuple[int, ...] | None = None) -> pd.DataFrame | None:
    if not path_value:
        return None
    path = Path(path_value)
    candidates = []
    if path.is_dir():
        candidates.append(path / "r3_option_chain.csv")
    else:
        candidates.append(path)
    for candidate in candidates:
        if candidate.exists() and candidate.name.endswith(".csv"):
            chain = pd.read_csv(candidate)
            validate_option_chain(chain)
            if days is not None and "day" in chain.columns:
                chain = chain[chain["day"].astype(int).isin(set(days))].reset_index(drop=True)
            return chain
    return None


def main() -> int:
    args = parse_args()
    days = tuple(args.days) if args.days else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tape = load_market_tape(args.data_dir, days=days)
    trades = load_trades(args.data_dir, days=days)
    chain = _option_chain_from_features(args.features, days=days)
    if chain is None:
        chain = load_option_chain_view(args.data_dir, days=days, market_tape=tape, trades=trades)
    events = build_r3_events(
        tape,
        trades=trades,
        option_chain=chain,
        include_legacy_analyzer=not args.skip_legacy_analyzer_events,
    )
    validate_events(events)
    events.to_csv(out / "r3_events.csv", index=False)
    print(f"wrote {len(events)} events to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
