"""Tests for tools.auto_submitter.rate_limiter."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools.auto_submitter import rate_limiter


@pytest.fixture(autouse=True)
def _patch_lock_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate rate-limiter lock file to tmp_path."""
    monkeypatch.setattr(rate_limiter, "RATE_LIMIT_LOCK_PATH", tmp_path / "lock")


def test_can_submit_when_no_lock_file() -> None:
    assert rate_limiter.can_submit() is True


def test_seconds_until_next_when_no_lock_file() -> None:
    assert rate_limiter.seconds_until_next() == 0.0


def test_can_submit_respects_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rate_limiter, "RATE_LIMIT_SECS", 180)
    now = time.time()
    rate_limiter.record_submit()

    # Immediately after recording, should be blocked
    assert rate_limiter.can_submit() is False
    assert rate_limiter.seconds_until_next() > 170.0

    # Fast-forward 181 seconds
    monkeypatch.setattr(rate_limiter, "RATE_LIMIT_SECS", 0)
    assert rate_limiter.can_submit() is True
    assert rate_limiter.seconds_until_next() == 0.0


def test_record_submit_is_atomic(tmp_path: Path) -> None:
    lock = tmp_path / "lock"
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(rate_limiter, "RATE_LIMIT_LOCK_PATH", lock)
    rate_limiter.record_submit()
    assert lock.exists()
    ts = float(lock.read_text().strip())
    assert time.time() - ts < 2.0
    monkeypatch.undo()
