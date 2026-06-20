#!/usr/bin/env python3
"""Extract Round 3 feature and option-chain research tables."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analyzer.r3.features import build_book_features
from src.analyzer.r3.loaders import load_market_tape, load_option_chain_view, load_trades
from src.analyzer.r3.schemas import validate_book_features, validate_option_chain


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="ROUND_3")
    parser.add_argument("--out", default="backtests/derived/r3-research/features")
    parser.add_argument("--days", nargs="*", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    days = tuple(args.days) if args.days else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tape = load_market_tape(args.data_dir, days=days)
    trades = load_trades(args.data_dir, days=days)
    chain = load_option_chain_view(args.data_dir, days=days, market_tape=tape, trades=trades)
    features = build_book_features(tape, trades=trades, option_chain=chain)
    validate_option_chain(chain)
    validate_book_features(features, require_option_fields=True, require_cross_product_fields=True)
    chain.to_csv(out / "r3_option_chain.csv", index=False)
    features.to_csv(out / "r3_book_features.csv", index=False)
    print(f"wrote {len(features)} feature rows and {len(chain)} option rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
