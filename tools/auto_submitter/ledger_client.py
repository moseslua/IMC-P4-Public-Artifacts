"""Read / write portal-ensemble ledger with atomic updates."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from tools.auto_submitter.config import ENSEMBLE_ROOT


def _ledger_path(name: str) -> Path:
    return ENSEMBLE_ROOT / name / "ledger.json"


def load_experiment(name: str) -> dict[str, Any] | None:
    """Load a ledger by experiment name. Return None if absent."""
    p = _ledger_path(name)
    if not p.exists():
        return None
    return json.loads(p.read_text())


def save_experiment(name: str, ledger: dict[str, Any]) -> None:
    """Persist ledger atomically via write-to-temp + replace."""
    p = _ledger_path(name)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(ledger, indent=2) + "\n")
    tmp.replace(p)


def next_pending(ledger: dict[str, Any]) -> dict[str, Any] | None:
    """Return the next pending entry, interleaving variants round-robin.

    Ties broken by original variant queue order.
    """
    variants: list[str] = ledger.get("variants", [])
    pending_counts: dict[str, int] = {v: 0 for v in variants}
    for e in ledger.get("entries", []):
        if e.get("status") == "pending":
            v = e.get("variant", "")
            pending_counts[v] = pending_counts.get(v, 0) + 1

    ordered = [v for v in variants if pending_counts.get(v, 0) > 0]
    if not ordered:
        return None
    ordered.sort(key=lambda v: (-pending_counts[v], variants.index(v)))
    target_variant = ordered[0]

    for e in ledger.get("entries", []):
        if e.get("variant") == target_variant and e.get("status") == "pending":
            return e
    return None


def update_entry(
    name: str,
    variant: str,
    run_index: int,
    **fields: Any,
) -> bool:
    """Update the first matching entry atomically. Return True if found."""
    ledger = load_experiment(name)
    if ledger is None:
        return False

    for e in ledger.get("entries", []):
        if e.get("variant") == variant and e.get("run_index") == run_index:
            e.update(fields)
            save_experiment(name, ledger)
            return True
    return False


def reset_stalled_uploads(name: str, stall_threshold_secs: float = 600.0) -> int:
    """Reset entries stuck in 'uploading' or 'running' back to 'pending'.

    Returns the number of entries reset.
    """

    ledger = load_experiment(name)
    if ledger is None:
        return 0

    now = time.time()
    reset_count = 0
    for e in ledger.get("entries", []):
        if e.get("status") in ("uploading", "running"):
            last_change = e.get("status_changed_at")
            if last_change is None or (now - float(last_change)) > stall_threshold_secs:
                e["status"] = "pending"
                e["status_changed_at"] = now
                reset_count += 1

    if reset_count:
        save_experiment(name, ledger)
    return reset_count
