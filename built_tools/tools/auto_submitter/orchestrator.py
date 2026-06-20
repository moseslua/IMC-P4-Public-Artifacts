"""Orchestrator: state machine that drives the full submission pipeline."""

from __future__ import annotations

import logging
import signal
import sys
import time
from pathlib import Path
from typing import Any

from tools.auto_submitter.config import (
    MAX_POLL_MINUTES,
    MAX_RETRIES,
    POLL_INTERVAL_SECS,
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_FINISHED,
    STATUS_PENDING,
    STATUS_RUNNING,
    STATUS_UPLOADING,
)
from tools.auto_submitter.download_parser import extract_metrics, save_to_canonical_location
from tools.auto_submitter.ledger_client import (
    load_experiment,
    next_pending,
    reset_stalled_uploads,
    update_entry,
)
from tools.auto_submitter.rate_limiter import can_submit, record_submit, seconds_until_next
from tools.auto_submitter.tavily_guard import check_portal_changes

logger = logging.getLogger(__name__)

# Graceful shutdown flag
_shutdown_requested = False


def _handle_sigint(_signum: int, _frame: Any) -> None:
    global _shutdown_requested
    logger.warning("SIGINT received — finishing current iteration then exiting.")
    _shutdown_requested = True


signal.signal(signal.SIGINT, _handle_sigint)


def _sleep_interruptible(seconds: float) -> bool:
    """Sleep in 1-second increments, returning False if shutdown was requested."""
    deadline = time.time() + seconds
    while time.time() < deadline:
        if _shutdown_requested:
            return False
        time.sleep(1.0)
    return True


def run_experiment(
    name: str,
    *,
    dry_run: bool = False,
    once: bool = False,
    headless: bool = False,
    storage_state: Path | None = None,
) -> int:
    """Run the auto-submitter for *name* until the ledger is empty.

    Returns 0 on success (all entries processed or dry-run completed),
    1 if interrupted, 2 on unrecoverable error.
    """
    # Pre-flight: Tavily guard
    logger.info("Tavily guard check...")
    guard_results = check_portal_changes()
    if guard_results:
        logger.info("Tavily returned %d result(s)", len(guard_results))

    # Reset any uploads that crashed mid-flight on a previous run
    reset_count = reset_stalled_uploads(name, stall_threshold_secs=600.0)
    if reset_count:
        logger.info("Reset %d stalled upload(s) back to pending", reset_count)

    # Lazy-import PortalDriver so tests without Playwright can still import orchestrator
    from tools.auto_submitter.portal_driver import PortalDriver

    driver: PortalDriver | None = None

    while True:
        if _shutdown_requested:
            logger.info("Shutdown requested — exiting cleanly.")
            return 1

        ledger = load_experiment(name)
        if ledger is None:
            logger.error("No ledger found for experiment '%s'", name)
            return 2

        entry = next_pending(ledger)
        if entry is None:
            logger.info("All entries processed for experiment '%s'.", name)
            return 0

        variant = entry["variant"]
        run_index = entry["run_index"]
        logger.info(
            "Next: %s run_index=%d (dry_run=%s)", variant, run_index, dry_run
        )

        # Rate-limit check
        if not can_submit():
            wait = seconds_until_next()
            logger.info("Rate limit active — sleeping %.0f seconds...", wait)
            if not _sleep_interruptible(wait):
                return 1
            continue

        # State: uploading
        update_entry(
            name,
            variant,
            run_index,
            status=STATUS_UPLOADING,
            status_changed_at=time.time(),
        )

        if dry_run:
            logger.info("[dry-run] Would upload %s", variant)
            # Simulate success path
            _mark_done(
                name,
                variant,
                run_index,
                run_id=f"dry-{variant}-{run_index}",
                total_pnl=0.0,
                per_product={},
            )
            if once:
                return 0
            continue

        # Real submission flow
        retry_count = entry.get("retry_count", 0)
        success = False

        try:
            if driver is None:
                logger.info("Starting Playwright session...")
                driver = PortalDriver(headless=headless, storage_state=storage_state)
                driver.__enter__()
                driver.login()
                logger.info("Logged in.")

            # Upload
            file_guess = Path("strategies/generated") / f"{variant}.py"
            if not file_guess.is_file():
                # Fallback: search strategies/ for any file matching variant stem
                candidates = list(Path("strategies").rglob(f"{variant}.py"))
                if candidates:
                    file_guess = candidates[0]
                else:
                    raise FileNotFoundError(
                        f"Cannot find strategy file for variant '{variant}'"
                    )

            run_id = driver.upload_strategy(file_guess)
            logger.info("Uploaded %s → run_id=%s", variant, run_id)

            # State: running
            update_entry(
                name,
                variant,
                run_index,
                status=STATUS_RUNNING,
                run_id=run_id,
                status_changed_at=time.time(),
            )
            record_submit()

            # Poll
            status = driver.poll_status(
                run_id,
                timeout_secs=MAX_POLL_MINUTES * 60.0,
                interval_secs=POLL_INTERVAL_SECS,
            )
            logger.info("Poll result for run_id=%s: %s", run_id, status)

            if status == STATUS_FINISHED:
                # Download
                dest_dir = Path("backtests/portal") / f"round-?" / run_id
                artifact = driver.download_result(run_id, dest_dir)
                logger.info("Downloaded artifact to %s", artifact)

                # Parse
                metrics = extract_metrics(artifact)
                logger.info(
                    "Metrics: total_pnl=%.2f products=%s",
                    metrics["total_pnl"],
                    list(metrics.get("per_product", {}).keys()),
                )

                # Move to canonical location
                canonical = save_to_canonical_location(
                    artifact, run_id, round_num=None
                )

                _mark_done(
                    name,
                    variant,
                    run_index,
                    run_id=run_id,
                    total_pnl=metrics["total_pnl"],
                    per_product=metrics.get("per_product", {}),
                )
                success = True

            elif status == "TIMEOUT":
                logger.warning("Polling timed out for run_id=%s", run_id)
                raise RuntimeError("Poll timeout")
            else:
                logger.error("Portal reported status=%s for run_id=%s", status, run_id)
                raise RuntimeError(f"Portal status: {status}")

        except Exception as exc:
            logger.exception("Submission failed for %s run_index=%d", variant, run_index)
            retry_count += 1

            # Screenshot on failure
            error_dir = (
                Path("backtests/derived/portal-ensemble") / name / "errors"
            )
            error_dir.mkdir(parents=True, exist_ok=True)
            shot_path = error_dir / f"{variant}_{run_index}_retry{retry_count}.png"
            if driver:
                try:
                    driver.screenshot(shot_path)
                    logger.info("Screenshot saved to %s", shot_path)
                except Exception:
                    pass

            if retry_count > MAX_RETRIES:
                logger.error(
                    "Max retries (%d) exceeded for %s run_index=%d — marking FAILED",
                    MAX_RETRIES,
                    variant,
                    run_index,
                )
                update_entry(
                    name,
                    variant,
                    run_index,
                    status=STATUS_FAILED,
                    retry_count=retry_count,
                    error=str(exc),
                    status_changed_at=time.time(),
                )
            else:
                # Re-queue with backoff
                backoff = 2 ** retry_count
                logger.info(
                    "Retry %d/%d for %s run_index=%d — backing off %d seconds",
                    retry_count,
                    MAX_RETRIES,
                    variant,
                    run_index,
                    backoff,
                )
                update_entry(
                    name,
                    variant,
                    run_index,
                    status=STATUS_PENDING,
                    retry_count=retry_count,
                    status_changed_at=time.time(),
                )
                if not _sleep_interruptible(backoff):
                    return 1

        if success and once:
            logger.info("--once specified — exiting after single submission.")
            return 0

        # Small pause between iterations to avoid hammering
        if not _sleep_interruptible(2.0):
            return 1

    # unreachable


def _mark_done(
    name: str,
    variant: str,
    run_index: int,
    *,
    run_id: str,
    total_pnl: float,
    per_product: dict[str, float],
) -> None:
    """Update ledger entry to DONE with extracted metrics."""
    fields: dict[str, Any] = {
        "status": STATUS_DONE,
        "run_id": run_id,
        "total_pnl": total_pnl,
        "status_changed_at": time.time(),
    }
    for product, pnl in per_product.items():
        # Normalize product name to ledger key convention
        key = product.lower().replace(" ", "_") + "_pnl"
        fields[key] = pnl
    update_entry(name, variant, run_index, **fields)
    logger.info("Marked %s run_index=%d as DONE", variant, run_index)


def cleanup_driver() -> None:
    """Call at process exit to ensure the browser context is closed."""
    # The driver context manager handles this normally, but if the process
    # is killed we rely on OS teardown.
    pass
