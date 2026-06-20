"""Configuration and constants for the auto-portal submitter."""

from __future__ import annotations

import os
from pathlib import Path


# ---------------------------------------------------------------------------
# Rate limit
# ---------------------------------------------------------------------------
RATE_LIMIT_SECS: int = int(os.getenv("AUTO_SUBMITTER_RATE_LIMIT_SECS", "180"))
RATE_LIMIT_LOCK_PATH: Path = Path(
    os.getenv("AUTO_SUBMITTER_LOCK_PATH", "backtests/derived/.last_portal_submit")
)

# ---------------------------------------------------------------------------
# Retry / polling
# ---------------------------------------------------------------------------
MAX_RETRIES: int = int(os.getenv("AUTO_SUBMITTER_MAX_RETRIES", "3"))
POLL_INTERVAL_SECS: int = int(os.getenv("AUTO_SUBMITTER_POLL_INTERVAL", "10"))
MAX_POLL_MINUTES: int = int(os.getenv("AUTO_SUBMITTER_MAX_POLL_MINUTES", "10"))

# ---------------------------------------------------------------------------
# Portal
# ---------------------------------------------------------------------------
PORTAL_BASE_URL: str = os.getenv(
    "IMC_PORTAL_URL", "https://prosperity.imc.com/"
)
PORTAL_LOGIN_PATH: str = "/login"
PORTAL_SUBMIT_PATH: str = "/algorithmic-trading"
PORTAL_RESULTS_PATH: str = "/results"

# ---------------------------------------------------------------------------
# Credentials
# ---------------------------------------------------------------------------
PORTAL_EMAIL: str | None = os.getenv("IMC_PORTAL_EMAIL")
PORTAL_PASSWORD: str | None = os.getenv("IMC_PORTAL_PASSWORD")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT: Path = Path(__file__).resolve().parent.parent.parent
ENSEMBLE_ROOT: Path = REPO_ROOT / "backtests" / "derived" / "portal-ensemble"
PORTAL_ARTIFACT_ROOT: Path = REPO_ROOT / "backtests" / "portal"

# ---------------------------------------------------------------------------
# Tavily
# ---------------------------------------------------------------------------
TAVILY_API_KEY: str | None = os.getenv("TAVILY_API_KEY")
TAVILY_QUERY: str = (
    "IMC Prosperity portal submission rate limit or UI change announcement"
)

# ---------------------------------------------------------------------------
# State-machine statuses
# ---------------------------------------------------------------------------
STATUS_PENDING = "pending"
STATUS_UPLOADING = "uploading"
STATUS_RUNNING = "running"
STATUS_FINISHED = "finished"
STATUS_DONE = "done"
STATUS_FAILED = "failed"
