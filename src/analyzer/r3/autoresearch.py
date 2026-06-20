"""Offline-only candidate discovery for Round 3 research."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.analyzer.r3.candidates import generate_candidates_from_studies
from src.analyzer.r3.schemas import canonical_json, validate_candidate_spec


def run_autoresearch(
    events: pd.DataFrame,
    studies: pd.DataFrame,
    *,
    min_sample_count: int = 5,
) -> list[dict]:
    """Return candidate specs from study scorecards.

    This intentionally emits specs only. It does not generate strategy code.
    """
    specs = generate_candidates_from_studies(events, studies, min_sample_count=min_sample_count)
    for spec in specs:
        validate_candidate_spec(spec)
    return specs


def write_candidate_specs(specs: list[dict], out_dir: str | Path) -> list[Path]:
    """Write candidate specs as JSON files."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    for stale in root.glob("r3cand_*.json"):
        stale.unlink()
    paths: list[Path] = []
    for spec in specs:
        path = root / f"{spec['candidate_id']}.json"
        path.write_text(canonical_json(spec) + "\n")
        paths.append(path)
    manifest = root / "manifest.json"
    manifest.write_text(canonical_json({"candidate_count": len(specs), "candidates": [s["candidate_id"] for s in specs]}) + "\n")
    paths.append(manifest)
    return paths
