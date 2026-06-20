"""Tests for tools.auto_submitter.ledger_client."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools.auto_submitter import ledger_client


@pytest.fixture(autouse=True)
def _patch_ensemble_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate ensemble root to tmp_path."""
    monkeypatch.setattr(ledger_client, "ENSEMBLE_ROOT", tmp_path)


def _make_ledger() -> dict:
    return {
        "experiment": "probe-compare",
        "created_at": "2026-04-23T00:00:00+00:00",
        "n_target": 2,
        "variants": ["candidate_a", "candidate_b"],
        "entries": [
            {
                "variant": "candidate_a",
                "run_index": 0,
                "status": "pending",
                "run_id": None,
                "total_pnl": None,
                "osmium_pnl": None,
                "pepper_pnl": None,
            },
            {
                "variant": "candidate_a",
                "run_index": 1,
                "status": "done",
                "run_id": "1",
                "total_pnl": 100.0,
                "osmium_pnl": 40.0,
                "pepper_pnl": 60.0,
            },
            {
                "variant": "candidate_b",
                "run_index": 0,
                "status": "pending",
                "run_id": None,
                "total_pnl": None,
                "osmium_pnl": None,
                "pepper_pnl": None,
            },
        ],
    }


def test_load_and_save_experiment(tmp_path: Path) -> None:
    ledger = _make_ledger()
    ledger_client.save_experiment("probe-compare", ledger)

    loaded = ledger_client.load_experiment("probe-compare")
    assert loaded is not None
    assert loaded["experiment"] == "probe-compare"
    assert len(loaded["entries"]) == 3


def test_next_pending_round_robin() -> None:
    ledger = _make_ledger()
    nxt = ledger_client.next_pending(ledger)
    assert nxt is not None
    # candidate_a has 1 pending, candidate_b has 1 pending;
    # tie broken by variant order → candidate_a first
    assert nxt["variant"] == "candidate_a"
    assert nxt["run_index"] == 0


def test_next_pending_prefers_higher_pending_count() -> None:
    ledger = _make_ledger()
    # Add another pending for candidate_b so it has 2 pending vs 1 for candidate_a
    ledger["entries"].append(
        {
            "variant": "candidate_b",
            "run_index": 1,
            "status": "pending",
            "run_id": None,
            "total_pnl": None,
            "osmium_pnl": None,
            "pepper_pnl": None,
        }
    )
    nxt = ledger_client.next_pending(ledger)
    assert nxt is not None
    assert nxt["variant"] == "candidate_b"


def test_next_pending_returns_none_when_empty() -> None:
    ledger = _make_ledger()
    for e in ledger["entries"]:
        e["status"] = "done"
    assert ledger_client.next_pending(ledger) is None


def test_update_entry(tmp_path: Path) -> None:
    ledger = _make_ledger()
    ledger_client.save_experiment("probe-compare", ledger)

    ok = ledger_client.update_entry(
        "probe-compare", "candidate_a", 0, status="uploading", run_id="12345"
    )
    assert ok is True

    loaded = ledger_client.load_experiment("probe-compare")
    entry = loaded["entries"][0]
    assert entry["status"] == "uploading"
    assert entry["run_id"] == "12345"


def test_update_entry_missing_returns_false(tmp_path: Path) -> None:
    ledger = _make_ledger()
    ledger_client.save_experiment("probe-compare", ledger)

    ok = ledger_client.update_entry(
        "probe-compare", "nonexistent", 99, status="done"
    )
    assert ok is False


def test_reset_stalled_uploads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    ledger = _make_ledger()
    now = time.time()
    # entry 0 is pending — not stalled
    # make entry 2 (candidate_b, run_index 0) uploading with old timestamp
    ledger["entries"][2]["status"] = "uploading"
    ledger["entries"][2]["status_changed_at"] = now - 900.0

    ledger_client.save_experiment("probe-compare", ledger)

    monkeypatch.setattr(ledger_client.time, "time", lambda: now)
    count = ledger_client.reset_stalled_uploads("probe-compare", stall_threshold_secs=600.0)
    assert count == 1

    loaded = ledger_client.load_experiment("probe-compare")
    assert loaded["entries"][2]["status"] == "pending"
    assert loaded["entries"][0]["status"] == "pending"  # unchanged
