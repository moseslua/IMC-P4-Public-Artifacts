"""Playwright + optional browser-use wrapper for IMC Prosperity portal interaction.

Deterministic Playwright selectors are the primary path; browser-use NLP is a
fallback when the portal UI drifts.  The module is import-safe even when
playwright is not installed — the dependency is only required at runtime.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path
from typing import Any

from tools.auto_submitter.config import (
    PORTAL_BASE_URL,
    PORTAL_EMAIL,
    PORTAL_LOGIN_PATH,
    PORTAL_PASSWORD,
    PORTAL_RESULTS_PATH,
    PORTAL_SUBMIT_PATH,
)

try:
    from playwright.sync_api import Page, sync_playwright

    _HAS_PLAYWRIGHT = True
except Exception:  # pragma: no cover
    _HAS_PLAYWRIGHT = False

try:
    from browser_use import Agent

    _HAS_BROWSER_USE = True
except Exception:  # pragma: no cover
    _HAS_BROWSER_USE = False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class PortalDriver:
    """High-level facade around a Playwright page session."""

    def __init__(self, headless: bool = False, storage_state: Path | None = None) -> None:
        if not _HAS_PLAYWRIGHT:
            raise RuntimeError(
                "playwright is not installed. Run: pip install playwright && playwright install"
            )
        self._headless = headless
        self._storage_state = storage_state
        self._playwright = None
        self._browser = None
        self._context = None
        self._page: Page | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def __enter__(self) -> "PortalDriver":
        self._playwright = sync_playwright().start()
        launch_kwargs: dict[str, Any] = {"headless": self._headless}
        self._browser = self._playwright.chromium.launch(**launch_kwargs)
        ctx_kwargs: dict[str, Any] = {}
        if self._storage_state and self._storage_state.exists():
            ctx_kwargs["storage_state"] = str(self._storage_state)
        self._context = self._browser.new_context(**ctx_kwargs)
        self._page = self._context.new_page()
        return self

    def __exit__(self, *_) -> None:
        if self._context:
            self._context.close()
        if self._browser:
            self._browser.close()
        if self._playwright:
            self._playwright.stop()

    def save_session(self, path: Path) -> None:
        """Persist cookies / localStorage so the next driver can skip login."""
        if self._context and path:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._context.storage_state(path=str(path))

    # ------------------------------------------------------------------
    # Core actions
    # ------------------------------------------------------------------

    def login(self, email: str | None = None, password: str | None = None) -> None:
        """Log into the portal using deterministic selectors.

        Credentials are sourced (in order) from:
        1. The *email* and *password* arguments,
        2. The ``IMC_PORTAL_EMAIL`` / ``IMC_PORTAL_PASSWORD`` environment variables,
        3. An interactive ``input()`` prompt (stdin).
        """
        page = self._page
        assert page is not None
        email = email or PORTAL_EMAIL
        password = password or PORTAL_PASSWORD

        if not email:
            email = input("Portal email: ")
        if not password:
            password = input("Portal password: ")

        if not email or not password:
            raise RuntimeError("Portal credentials missing.")

        page.goto(f"{PORTAL_BASE_URL.rstrip('/')}{PORTAL_LOGIN_PATH}")
        page.wait_for_load_state("networkidle")

        # Deterministic selectors — adjust if portal redesigns
        page.locator("input[type='email'], input[name='email'], #email").first.fill(email)
        page.locator("input[type='password'], input[name='password'], #password").first.fill(password)
        page.locator("button[type='submit'], button:has-text('Log in'), button:has-text('Sign in')").first.click()
        page.wait_for_load_state("networkidle")

        # Simple guard: if we're still on the login page, something broke
        if PORTAL_LOGIN_PATH in page.url:
            raise RuntimeError("Login failed — still on login page after submit.")

    def upload_strategy(self, file_path: Path) -> str:
        """Upload a strategy file and return the portal-assigned run_id.

        Raises RuntimeError if run_id cannot be extracted.
        """
        page = self._page
        assert page is not None
        if not file_path.is_file():
            raise FileNotFoundError(file_path)

        page.goto(f"{PORTAL_BASE_URL.rstrip('/')}{PORTAL_SUBMIT_PATH}")
        page.wait_for_load_state("networkidle")

        # Attach file
        input_loc = page.locator("input[type='file']").first
        input_loc.set_input_files(str(file_path.resolve()))

        # Trigger submit
        page.locator("button[type='submit'], button:has-text('Submit'), button:has-text('Upload')").first.click()
        page.wait_for_load_state("networkidle")

        # Scrape run_id from confirmation text or URL
        run_id = self._extract_run_id(page)
        if not run_id:
            raise RuntimeError("Upload succeeded but run_id could not be extracted.")
        return run_id

    def poll_status(self, run_id: str, timeout_secs: float = 600.0, interval_secs: float = 10.0) -> str:
        """Poll the results page until the run reaches a terminal status.

        Returns one of: ``FINISHED``, ``FAILED``, ``TIMEOUT``.
        """
        page = self._page
        assert page is not None
        import time

        deadline = time.time() + timeout_secs
        while time.time() < deadline:
            page.goto(f"{PORTAL_BASE_URL.rstrip('/')}{PORTAL_RESULTS_PATH}")
            page.wait_for_load_state("networkidle")

            status = self._scrape_status_for_run(page, run_id)
            if status in ("FINISHED", "FAILED"):
                return status
            time.sleep(interval_secs)

        return "TIMEOUT"

    def download_result(self, run_id: str, dest_dir: Path) -> Path:
        """Click the download button for *run_id* and return the saved path."""
        page = self._page
        assert page is not None
        dest_dir.mkdir(parents=True, exist_ok=True)

        page.goto(f"{PORTAL_BASE_URL.rstrip('/')}{PORTAL_RESULTS_PATH}")
        page.wait_for_load_state("networkidle")

        # Wait for the download event
        with page.expect_download() as download_info:
            # Click the download link/button associated with this run_id
            row = page.locator(f"tr:has-text('{run_id}')").first
            if row.count() == 0:
                # Fallback: any link containing the run_id
                page.locator(f"a:has-text('{run_id}')").first.click()
            else:
                row.locator("a, button").first.click()

        download = download_info.value
        dest = dest_dir / download.suggested_filename
        download.save_as(dest)
        return dest

    # ------------------------------------------------------------------
    # Recovery helpers
    # ------------------------------------------------------------------

    def screenshot(self, path: Path) -> None:
        """Capture a full-page screenshot."""
        if self._page:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._page.screenshot(path=str(path), full_page=True)

    def fallback_agent_click(self, instruction: str) -> None:
        """Use browser-use Agent to recover when deterministic selectors fail.

        Only available when browser-use is installed.
        """
        if not _HAS_BROWSER_USE or self._page is None:
            raise RuntimeError("browser-use fallback unavailable.")
        agent = Agent(
            task=instruction,
            llm=None,  # user must configure default LLM in browser-use
        )
        agent.run()

    # ------------------------------------------------------------------
    # Internal scrapers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_run_id(page: "Page") -> str | None:
        """Attempt to find a numeric run_id in page text or URL."""
        import re
        # URL first
        m = re.search(r"/run[s]?/(\d+)", page.url)
        if m:
            return m.group(1)
        # Body text
        text = page.content()
        m = re.search(r"run[_\s]?id[:\s]*(\d+)", text, re.IGNORECASE)
        if m:
            return m.group(1)
        # Any 6–10 digit number near "submission" or "run"
        m = re.search(r"(?:submission|run)[^\d]{0,20}(\d{6,10})", text, re.IGNORECASE)
        if m:
            return m.group(1)
        return None

    @staticmethod
    def _scrape_status_for_run(page: "Page", run_id: str) -> str | None:
        """Return the status text for a given run_id, or None if not found."""
        # Try row-based lookup first
        row = page.locator(f"tr:has-text('{run_id}')").first
        if row.count():
            # Assume status is in the same row
            cells = row.locator("td").all_inner_texts()
            for cell in cells:
                cell_upper = cell.strip().upper()
                if cell_upper in ("PENDING", "RUNNING", "FINISHED", "FAILED"):
                    return cell_upper
        # Fallback: search entire page text
        text = page.inner_text("body")
        for status in ("FINISHED", "FAILED", "RUNNING", "PENDING"):
            if f"{run_id}" in text and status in text.upper():
                return status
        return None


# ---------------------------------------------------------------------------
# Convenience context-manager
# ---------------------------------------------------------------------------

def with_driver(headless: bool = False, storage_state: Path | None = None):
    """Return a PortalDriver context manager."""
    return PortalDriver(headless=headless, storage_state=storage_state)
