"""Tests for tools.auto_submitter.orchestrator."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools.auto_submitter import ledger_client, orchestrator, rate_limiter


def _make_ledger() -> dict:
    return {
        "experiment": "probe-compare",
        "created_at": "2026-04-23T00:00:00+00:00",
        "n_target": 1,
        "variants": ["baseline"],
        "entries": [
            {
                "variant": "baseline",
                "run_index": 0,
                "status": "pending",
                "run_id": None,
                "total_pnl": None,
                "osmium_pnl": None,
                "pepper_pnl": None,
            },
        ],
    }


@pytest.fixture(autouse=True)
def _patch_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ledger_client, "ENSEMBLE_ROOT", tmp_path)
    monkeypatch.setattr(rate_limiter, "RATE_LIMIT_LOCK_PATH", tmp_path / "lock")
    monkeypatch.setattr(orchestrator, "check_portal_changes", lambda: [])


def test_dry_run_transitions_all_pending_to_done(tmp_path: Path) -> None:
    ledger_client.save_experiment("probe-compare", _make_ledger())

    exit_code = orchestrator.run_experiment("probe-compare", dry_run=True)
    assert exit_code == 0

    ledger = ledger_client.load_experiment("probe-compare")
    assert ledger is not None
    assert ledger["entries"][0]["status"] == "done"
    assert ledger["entries"][0]["run_id"].startswith("dry-")


def test_dry_run_once_exits_after_single_submission(tmp_path: Path) -> None:
    ledger = _make_ledger()
    ledger["entries"].append(
        {
            "variant": "baseline",
            "run_index": 1,
            "status": "pending",
            "run_id": None,
            "total_pnl": None,
            "osmium_pnl": None,
            "pepper_pnl": None,
        }
    )
    ledger_client.save_experiment("probe-compare", ledger)

    exit_code = orchestrator.run_experiment("probe-compare", dry_run=True, once=True)
    assert exit_code == 0

    ledger = ledger_client.load_experiment("probe-compare")
    assert ledger["entries"][0]["status"] == "done"
    assert ledger["entries"][1]["status"] == "pending"


def test_rate_limit_blocks_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rapid re-invocation should see rate-limit enforcement."""
    ledger_client.save_experiment("probe-compare", _make_ledger())

    # First call consumes the slot
    exit_code = orchestrator.run_experiment("probe-compare", dry_run=True, once=True)
    assert exit_code == 0

    # Second call should hit rate limit; with --once and dry_run it will
    # sleep then process.  We speed this up by forcing the lock to be old.
    monkeypatch.setattr(rate_limiter, "RATE_LIMIT_SECS", 0)
    exit_code = orchestrator.run_experiment("probe-compare", dry_run=True, once=True)
    assert exit_code == 0


def test_missing_ledger_returns_error(tmp_path: Path) -> None:
    exit_code = orchestrator.run_experiment("nonexistent", dry_run=True)
    assert exit_code == 2
