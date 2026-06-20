#!/usr/bin/env python3
"""Extract canonical Round 3 market tape and trades."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analyzer.r3.loaders import load_market_tape, load_trades
from src.analyzer.r3.schemas import validate_market_tape, validate_trades


def _write_csv(df, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="ROUND_3")
    parser.add_argument("--out", default="backtests/derived/r3-research")
    parser.add_argument("--days", nargs="*", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    days = tuple(args.days) if args.days else None
    out = Path(args.out)
    tape = load_market_tape(args.data_dir, days=days)
    trades = load_trades(args.data_dir, days=days)
    validate_market_tape(tape)
    validate_trades(trades)
    _write_csv(tape, out / "market_tape" / "r3_market_tape.csv")
    _write_csv(trades, out / "trades" / "r3_trades.csv")
    print(f"wrote {len(tape)} market rows and {len(trades)} trade rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
