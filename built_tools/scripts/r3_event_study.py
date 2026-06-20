#!/usr/bin/env python3
"""Build Round 3 event-study markout tables."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analyzer.r3.loaders import load_market_tape
from src.analyzer.r3.studies import build_event_studies, summarize_event_families, summarize_event_studies
from src.analyzer.r3.schemas import validate_event_studies


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="ROUND_3")
    parser.add_argument("--events", required=True, help="Directory or CSV path containing r3_events.csv")
    parser.add_argument("--features", default=None, help="Directory or CSV path containing r3_book_features.csv")
    parser.add_argument("--out", default="backtests/derived/r3-research/studies")
    parser.add_argument("--days", nargs="*", type=int)
    return parser.parse_args()


def _events_path(value: str) -> Path:
    path = Path(value)
    return path / "r3_events.csv" if path.is_dir() else path


def _features_path(value: str | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    if path.is_dir():
        return path / "r3_book_features.csv"
    return path


def main() -> int:
    args = parse_args()
    days = tuple(args.days) if args.days else None
    events = pd.read_csv(_events_path(args.events))
    tape = load_market_tape(args.data_dir, days=days)
    feature_path = _features_path(args.features)
    features = pd.read_csv(feature_path) if feature_path is not None and feature_path.exists() else None
    studies = build_event_studies(events, tape, features=features)
    validate_event_studies(studies)
    summary = summarize_event_studies(studies)
    family_summary = summarize_event_families(studies, events)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    studies.to_csv(out / "r3_event_studies.csv", index=False)
    summary.to_csv(out / "r3_event_study_summary.csv", index=False)
    family_summary.to_csv(out / "r3_event_family_scorecard.csv", index=False)
    print(
        f"wrote {len(studies)} study rows, {len(summary)} event summaries, "
        f"and {len(family_summary)} family score rows to {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
