"""Shared helpers for variant-centric backtest tooling.

Extracted from `scripts/sweep_replay.py` so both that script and
`scripts/variant_compare.py` can share PnL-matrix / paired-delta
output and variant-artifact resolution logic.

Governed by: openspec/specs/variant-compare-harness/ §
"Shared helpers extracted to `_variant_lib.py`".
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.backtester.reconcile.portal_replay import StrategyReplayResult


_REPO_ROOT = Path(__file__).resolve().parents[1]
_BACKTESTS_LOCAL = _REPO_ROOT / "backtests" / "local"
_BACKTESTS_PORTAL = _REPO_ROOT / "backtests" / "portal"
_HEADER_VARIANT_RE = re.compile(r"^#\s*Variant:\s*(.+?)\s*$", re.IGNORECASE)


def write_pnl_matrix(
    out_dir: Path,
    rows: list[dict],
    products: list[str],
) -> None:
    """Emit `<out_dir>/pnl_matrix.csv`.

    Row schema: `{variant, log_id, day_count, product_pnls: {...}, total_pnl}`.
    Wall time is deliberately omitted for byte-identical reproducibility;
    it lives in the caller's `run-config.json` instead.
    """
    path = out_dir / "pnl_matrix.csv"
    header = ["variant", "log_id", "day_count"]
    header.extend(f"{p}_pnl" for p in products)
    header.append("total_pnl")
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            out_row = [r["variant"], r["log_id"], r["day_count"]]
            for p in products:
                out_row.append(f"{r['product_pnls'].get(p, 0.0):.4f}")
            out_row.append(f"{r['total_pnl']:.4f}")
            w.writerow(out_row)


def write_paired_deltas(
    out_dir: Path,
    baseline_results: dict[str, "StrategyReplayResult"],
    variant_results: dict[str, dict[str, "StrategyReplayResult"]],
    products: list[str],
) -> None:
    """Emit `<out_dir>/paired_deltas.csv` with per-log variant − baseline."""
    path = out_dir / "paired_deltas.csv"
    header = ["variant", "log_id"]
    header.extend(f"{p}_delta" for p in products)
    header.append("total_delta")
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for variant_name, per_log in variant_results.items():
            for log_id, res in per_log.items():
                base = baseline_results[log_id]
                row = [variant_name, log_id]
                for p in products:
                    row.append(
                        f"{res.product_pnls.get(p, 0.0) - base.product_pnls.get(p, 0.0):+.4f}"
                    )
                row.append(f"{res.total_pnl - base.total_pnl:+.4f}")
                w.writerow(row)


def find_cached_local_run(variant_id: str, git_hash: str | None = None) -> Path | None:
    """Return the latest local run dir for `variant_id`, optionally filtered by git hash.

    Walks `backtests/local/<variant_id>/` sorted by timestamp descending;
    returns the first run whose `meta.json::git_hash` matches (when
    `git_hash` is provided) or the latest run (when `git_hash is None`).
    Returns `None` when no matching run exists.
    """
    variant_dir = _BACKTESTS_LOCAL / variant_id
    if not variant_dir.is_dir():
        return None
    for run_dir in sorted(variant_dir.iterdir(), reverse=True):
        if not run_dir.is_dir():
            continue
        meta_path = run_dir / "meta.json"
        if not meta_path.is_file():
            continue
        if git_hash is None:
            return run_dir
        try:
            meta = json.loads(meta_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if meta.get("git_hash") == git_hash:
            return run_dir
    return None


def resolve_portal_traces_for_variant(variant_id: str) -> list[Path]:
    """Find portal trace dirs whose `<id>.py` `# Variant:` matches.

    `variant_id` is the strategies/ filename stem (e.g. `combined_r2_v3_E`).
    The portal header records the generator's short name (e.g. `r2_v3_E`),
    so we match on the `combined_` suffix.

    Returns a list of `backtests/portal/<round>/<id>/` Path objects.
    """
    if not _BACKTESTS_PORTAL.is_dir():
        return []
    suffix = variant_id[len("combined_"):] if variant_id.startswith("combined_") else variant_id
    matches: list[Path] = []
    for py_path in _BACKTESTS_PORTAL.glob("*/*/*.py"):
        try:
            head = py_path.read_text(errors="replace").splitlines()[:40]
        except OSError:
            continue
        for line in head:
            m = _HEADER_VARIANT_RE.match(line)
            if m and m.group(1) == suffix:
                matches.append(py_path.parent)
                break
    return matches
