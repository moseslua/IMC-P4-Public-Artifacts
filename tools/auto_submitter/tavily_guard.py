"""Pre-flight sanity check using Tavily search for portal policy changes."""

from __future__ import annotations

import logging
from typing import Any

from tools.auto_submitter.config import TAVILY_API_KEY, TAVILY_QUERY

logger = logging.getLogger(__name__)

try:
    from tavily import TavilyClient

    _HAS_TAVILY = True
except Exception:  # pragma: no cover
    _HAS_TAVILY = False
    TavilyClient = None  # type: ignore[misc,assignment]


def check_portal_changes() -> list[dict[str, Any]]:
    """Search for recent announcements about portal rate limits or UI changes.

    Returns a list of result dicts (empty if Tavily is unavailable or errors).
    """
    if not _HAS_TAVILY or not TAVILY_API_KEY:
        logger.warning("Tavily unavailable or TAVILY_API_KEY missing — skipping guard check.")
        return []

    try:
        client = TavilyClient(api_key=TAVILY_API_KEY)
        response = client.search(
            query=TAVILY_QUERY,
            search_depth="basic",
            max_results=5,
            include_answer=True,
        )
    except Exception as exc:
        logger.warning("Tavily search failed: %s", exc)
        return []

    results: list[dict[str, Any]] = []
    for item in response.get("results", []):
        results.append(
            {
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "content": item.get("content", "")[:500],
                "score": item.get("score", 0.0),
            }
        )

    answer = response.get("answer", "")
    if answer:
        logger.info("Tavily guard answer: %s", answer)
    logger.info("Tavily guard returned %d results", len(results))
    return results
