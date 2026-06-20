"""Tests for tools.auto_submitter.portal_driver using mock Playwright objects."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools.auto_submitter import portal_driver


class _FakeLocator:
    def __init__(self, count_val: int = 1) -> None:
        self._count = count_val
        self._last_fill: str | None = None
        self._last_files: list[str] | None = None

    @property
    def first(self):
        return self

    def count(self) -> int:
        return self._count

    def fill(self, value: str) -> None:
        self._last_fill = value

    def set_input_files(self, files: str | list[str]) -> None:
        self._last_files = [files] if isinstance(files, str) else files

    def click(self) -> None:
        pass

    def all_inner_texts(self) -> list[str]:
        return []

    def locator(self, _selector: str) -> '_FakeLocator':
        return _FakeLocator()

class _FakePage:
    def __init__(self, url: str = "", content_text: str = "") -> None:
        self.url = url
        self._content = content_text
        self._downloads: list[SimpleNamespace] = []
        self.goto_calls: list[str] = []
        self.screenshot_path: str | None = None

    def goto(self, url: str) -> None:
        self.goto_calls.append(url)
        # Don't overwrite url — tests may pre-set a post-login URL

    def wait_for_load_state(self, _state: str) -> None:
        pass

    def screenshot(self, *, path: str, full_page: bool = True) -> None:
        self.screenshot_path = path

    def locator(self, _selector: str) -> _FakeLocator:
        return _FakeLocator()

    def content(self) -> str:
        return self._content

    def inner_text(self, _selector: str) -> str:
        return self._content

    def screenshot(self, *, path: str, full_page: bool = True) -> None:
        self.screenshot_path = path

    def expect_download(self):
        class _Ctx:
            def __enter__(ctx_self):
                return ctx_self

            def __exit__(ctx_self, *_, **__):
                pass

            @property
            def value(self):
                dl = SimpleNamespace(
                    suggested_filename="286731.zip",
                    save_as=lambda p: Path(p).write_bytes(b"fake zip"),
                )
                return dl

        return _Ctx()


def test_login_fills_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    page = _FakePage(url="https://prosperity.imc.com/dashboard")
    drv = portal_driver.PortalDriver.__new__(portal_driver.PortalDriver)
    drv._page = page
    drv._headless = True

    monkeypatch.setattr(portal_driver, "PORTAL_EMAIL", "test@example.com")
    monkeypatch.setattr(portal_driver, "PORTAL_PASSWORD", "secret")

    drv.login()

    assert any("login" in call for call in page.goto_calls)


def test_login_raises_without_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    page = _FakePage()
    drv = portal_driver.PortalDriver.__new__(portal_driver.PortalDriver)
    drv._page = page

    monkeypatch.setattr("builtins.input", lambda _: "")

    with pytest.raises(RuntimeError, match="credentials missing"):
        drv.login()

def test_extract_run_id_from_url() -> None:
    page = _FakePage(url="https://prosperity.imc.com/runs/286731")
    assert portal_driver.PortalDriver._extract_run_id(page) == "286731"


def test_extract_run_id_from_text() -> None:
    page = _FakePage(content_text="Your submission run_id 84215 is now running.")
    assert portal_driver.PortalDriver._extract_run_id(page) == "84215"


def test_extract_run_id_returns_none_when_missing() -> None:
    page = _FakePage(content_text="No ids here.")
    assert portal_driver.PortalDriver._extract_run_id(page) is None


def test_scrape_status_found() -> None:
    page = _FakePage(content_text="286731 FINISHED 1234")
    assert portal_driver.PortalDriver._scrape_status_for_run(page, "286731") == "FINISHED"


def test_scrape_status_not_found() -> None:
    page = _FakePage(content_text="Some other run")
    assert portal_driver.PortalDriver._scrape_status_for_run(page, "286731") is None


def test_download_result_saves_file(tmp_path: Path) -> None:
    page = _FakePage()
    drv = portal_driver.PortalDriver.__new__(portal_driver.PortalDriver)
    drv._page = page

    dest = drv.download_result("286731", tmp_path)
    assert dest.name == "286731.zip"
    assert dest.exists()


def test_screenshot_creates_file(tmp_path: Path) -> None:
    page = _FakePage()
    drv = portal_driver.PortalDriver.__new__(portal_driver.PortalDriver)
    drv._page = page

    shot_path = tmp_path / "error.png"
    drv.screenshot(shot_path)
    assert page.screenshot_path == str(shot_path)


def test_with_driver_returns_context_manager(monkeypatch: pytest.MonkeyPatch) -> None:
    # This only validates the factory function signature; real browser
    # launch is gated behind _HAS_PLAYWRIGHT and skipped in CI.
    monkeypatch.setattr(portal_driver, "_HAS_PLAYWRIGHT", True)
    cm = portal_driver.with_driver(headless=True)
    assert cm is not None
