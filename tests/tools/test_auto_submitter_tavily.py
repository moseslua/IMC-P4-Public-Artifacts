"""Tests for tools.auto_submitter.tavily_guard."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools.auto_submitter import tavily_guard


def test_check_portal_changes_returns_empty_when_tavily_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tavily_guard, "_HAS_TAVILY", False)
    assert tavily_guard.check_portal_changes() == []


def test_check_portal_changes_returns_empty_when_no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tavily_guard, "_HAS_TAVILY", True)
    monkeypatch.setattr(tavily_guard, "TAVILY_API_KEY", None)
    assert tavily_guard.check_portal_changes() == []


def test_check_portal_changes_parses_response(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeClient:
        def __init__(self, **_: Any) -> None:
            pass
        def search(self, **_: Any) -> dict[str, Any]:
            return {
                "results": [
                    {
                        "title": "Portal Update",
                        "url": "https://example.com",
                        "content": "Rate limit remains 1 per 3 minutes.",
                        "score": 0.95,
                    }
                ],
                "answer": "No changes detected.",
            }

    monkeypatch.setattr(tavily_guard, "_HAS_TAVILY", True)
    monkeypatch.setattr(tavily_guard, "TAVILY_API_KEY", "fake-key")
    monkeypatch.setattr(tavily_guard, "TavilyClient", _FakeClient)

    results = tavily_guard.check_portal_changes()
    assert len(results) == 1
    assert results[0]["title"] == "Portal Update"
    assert results[0]["score"] == pytest.approx(0.95)


def test_check_portal_changes_survives_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    class _BadClient:
        def search(self, **_: Any) -> dict[str, Any]:
            raise RuntimeError("network down")

    monkeypatch.setattr(tavily_guard, "_HAS_TAVILY", True)
    monkeypatch.setattr(tavily_guard, "TAVILY_API_KEY", "fake-key")
    monkeypatch.setattr(tavily_guard, "TavilyClient", _BadClient)

    assert tavily_guard.check_portal_changes() == []
