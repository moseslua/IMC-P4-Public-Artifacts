"""Extract metrics from a portal download artifact.

Reuses the canonical ``portal_reader.parse_portal_log`` rather than
re-implementing the JSON envelope schema.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

from tools.auto_submitter.config import PORTAL_ARTIFACT_ROOT

try:
    from src.backtester.reconcile.portal_reader import parse_portal_log

    _HAS_PORTAL_READER = True
except Exception:  # pragma: no cover
    _HAS_PORTAL_READER = False


def extract_metrics(artifact_path: Path) -> dict[str, Any]:
    """Parse a portal ``.zip`` or ``.log`` and return structured metrics.

    Returns a dict with keys:
        - ``run_id`` (str)
        - ``total_pnl`` (float)
        - ``per_product`` (dict[str, float])
        - ``day`` (int)
    """
    if artifact_path.suffix == ".zip":
        log_bytes = _extract_log_from_zip(artifact_path)
        log_path = artifact_path.with_suffix(".log")
        log_path.write_bytes(log_bytes)
    else:
        log_path = artifact_path

    if _HAS_PORTAL_READER:
        run = parse_portal_log(log_path)
        per_product: dict[str, float] = {}
        for p in run.products:
            # PnL at final tick
            if run.ticks:
                last_tick = run.ticks[-1]
                per_product[p] = float(last_tick.gt_pnl.get(p, 0.0))
        total_pnl = sum(per_product.values())
        return {
            "run_id": str(log_path.stem),
            "total_pnl": total_pnl,
            "per_product": per_product,
            "day": run.day,
        }
    else:
        # Fallback lightweight parse when portal_reader is unavailable
        return _fallback_parse(log_path)


def _extract_log_from_zip(zip_path: Path) -> bytes:
    with zipfile.ZipFile(zip_path) as z:
        log_names = [n for n in z.namelist() if n.endswith(".log")]
        if not log_names:
            raise ValueError(f"No .log file found inside {zip_path}")
        return z.read(log_names[0])


def _fallback_parse(log_path: Path) -> dict[str, Any]:
    with open(log_path) as f:
        env = json.load(f)

    activities = env.get("activitiesLog") or ""
    per_product: dict[str, float] = {}
    day = 0
    if activities:
        import csv
        import io
        reader = csv.DictReader(io.StringIO(activities), delimiter=";")
        for row in reader:
            try:
                day = int(row.get("day", day))
                product = row["product"]
                pnl = float(row.get("profit_and_loss", "0") or "0")
                per_product[product] = pnl
            except (KeyError, ValueError):
                continue

    return {
        "run_id": log_path.stem,
        "total_pnl": sum(per_product.values()),
        "per_product": per_product,
        "day": day,
    }


def save_to_canonical_location(
    artifact_path: Path,
    run_id: str,
    round_num: int | None = None,
) -> Path:
    """Move or copy *artifact_path* into ``backtests/portal/round-<N>/<run_id>/``.

    Returns the destination path.
    """
    if round_num is None:
        round_num = _infer_round_from_run_id(run_id)
    dest_dir = PORTAL_ARTIFACT_ROOT / f"round-{round_num}" / run_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / artifact_path.name
    if artifact_path.resolve() != dest.resolve():
        import shutil
        shutil.copy2(artifact_path, dest)
    return dest


def _infer_round_from_run_id(run_id: str) -> int:
    """Heuristic: look for existing round directories that contain this run_id."""
    if not PORTAL_ARTIFACT_ROOT.exists():
        return 3  # default to current round
    for rd in sorted(PORTAL_ARTIFACT_ROOT.glob("round-*"), reverse=True):
        if (rd / run_id).exists():
            return int(rd.name.split("-")[1])
    return 3
