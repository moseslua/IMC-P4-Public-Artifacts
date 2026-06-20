#!/usr/bin/env python3
"""Offline-only Round 3 candidate-spec generator."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analyzer.r3.autoresearch import run_autoresearch, write_candidate_specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=False, help="Reserved; candidates are event-study driven in v1.")
    parser.add_argument("--events", required=True, help="Directory or CSV path containing r3_events.csv")
    parser.add_argument("--studies", required=True, help="Directory or CSV path containing r3_event_studies.csv")
    parser.add_argument("--out", default="backtests/derived/r3-research/candidates")
    parser.add_argument("--min-sample-count", type=int, default=5)
    return parser.parse_args()


def _path(value: str, filename: str) -> Path:
    path = Path(value)
    return path / filename if path.is_dir() else path


def main() -> int:
    args = parse_args()
    events = pd.read_csv(_path(args.events, "r3_events.csv"))
    studies = pd.read_csv(_path(args.studies, "r3_event_studies.csv"))
    specs = run_autoresearch(events, studies, min_sample_count=args.min_sample_count)
    paths = write_candidate_specs(specs, args.out)
    print(f"wrote {len(specs)} candidate specs to {args.out} ({len(paths)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
