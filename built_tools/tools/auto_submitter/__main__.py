"""CLI entry point for the auto-portal submitter."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from tools.auto_submitter.orchestrator import run_experiment


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main() -> int:
    _setup_logging()
    p = argparse.ArgumentParser(description="Auto-submit Prosperity strategies to the IMC portal.")
    p.add_argument("--experiment", required=True, help="Experiment name (kebab-case).")
    p.add_argument("--dry-run", action="store_true", help="Simulate without touching the portal.")
    p.add_argument("--once", action="store_true", help="Submit a single variant then exit.")
    p.add_argument("--headless", action="store_true", help="Run browser in headless mode (likely blocked by portal).")
    p.add_argument(
        "--storage-state",
        type=Path,
        default=None,
        help="Path to a Playwright storage_state.json to skip login.",
    )
    args = p.parse_args()

    return run_experiment(
        name=args.experiment,
        dry_run=args.dry_run,
        once=args.once,
        headless=args.headless,
        storage_state=args.storage_state,
    )


if __name__ == "__main__":
    sys.exit(main())
