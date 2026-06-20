"""Filesystem-based rate limiter enforcing a minimum gap between submissions."""

from __future__ import annotations

import time
from pathlib import Path

from tools.auto_submitter.config import RATE_LIMIT_LOCK_PATH, RATE_LIMIT_SECS


def can_submit() -> bool:
    """Return True if enough time has passed since the last recorded submission."""
    lock = Path(RATE_LIMIT_LOCK_PATH)
    if not lock.exists():
        return True
    try:
        last_ts = float(lock.read_text().strip())
    except (ValueError, OSError):
        return True
    return time.time() - last_ts >= RATE_LIMIT_SECS


def seconds_until_next() -> float:
    """Return seconds remaining until the next submission slot. 0.0 if ready now."""
    lock = Path(RATE_LIMIT_LOCK_PATH)
    if not lock.exists():
        return 0.0
    try:
        last_ts = float(lock.read_text().strip())
    except (ValueError, OSError):
        return 0.0
    remaining = RATE_LIMIT_SECS - (time.time() - last_ts)
    return max(0.0, remaining)


def record_submit() -> None:
    """Atomically record the current timestamp as the last submission time."""
    lock = Path(RATE_LIMIT_LOCK_PATH)
    lock.parent.mkdir(parents=True, exist_ok=True)
    tmp = lock.with_suffix(".tmp")
    tmp.write_text(str(time.time()))
    tmp.replace(lock)
