"""Integration test: full pipeline with mocked browser."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools.auto_submitter import download_parser, ledger_client, orchestrator, rate_limiter


def _make_ledger() -> dict:
    return {
        "experiment": "integration-test",
        "created_at": "2026-04-23T00:00:00+00:00",
        "n_target": 2,
        "variants": ["v1", "v2"],
        "entries": [
            {
                "variant": "v1",
                "run_index": 0,
                "status": "pending",
                "run_id": None,
                "total_pnl": None,
                "osmium_pnl": None,
                "pepper_pnl": None,
            },
            {
                "variant": "v2",
                "run_index": 0,
                "status": "pending",
                "run_id": None,
                "total_pnl": None,
                "osmium_pnl": None,
                "pepper_pnl": None,
            },
        ],
    }


def test_full_pipeline_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Dry-run processes all pending entries end-to-end."""
    monkeypatch.setattr(ledger_client, "ENSEMBLE_ROOT", tmp_path)
    monkeypatch.setattr(rate_limiter, "RATE_LIMIT_LOCK_PATH", tmp_path / "lock")
    monkeypatch.setattr(orchestrator, "check_portal_changes", lambda: [])

    ledger_client.save_experiment("integration-test", _make_ledger())

    exit_code = orchestrator.run_experiment("integration-test", dry_run=True)
    assert exit_code == 0

    ledger = ledger_client.load_experiment("integration-test")
    assert ledger is not None
    for e in ledger["entries"]:
        assert e["status"] == "done"
        assert e["run_id"].startswith("dry-")


def test_parser_integration_with_real_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Parser correctly extracts metrics from a synthetic portal JSON."""
    envelope = {
        "activitiesLog": (
            "day;timestamp;product;bid_price_1;bid_volume_1;ask_price_1;ask_volume_1;mid_price;profit_and_loss\n"
            "1;0;PROD_A;100;1;102;1;101;555.0\n"
            "1;0;PROD_B;200;1;202;1;201;777.0\n"
        ),
        "tradeHistory": [],
        "logs": [],
    }
    log_path = tmp_path / "999999.log"
    log_path.write_text(json.dumps(envelope))

    monkeypatch.setattr(download_parser, "_HAS_PORTAL_READER", False)
    metrics = download_parser.extract_metrics(log_path)
    assert metrics["run_id"] == "999999"
    assert metrics["total_pnl"] == pytest.approx(1332.0)
    assert metrics["per_product"]["PROD_A"] == pytest.approx(555.0)
    assert metrics["per_product"]["PROD_B"] == pytest.approx(777.0)


def test_rate_limiter_blocks_rapid_fire(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two rapid submissions should be rate-limited."""
    monkeypatch.setattr(rate_limiter, "RATE_LIMIT_LOCK_PATH", tmp_path / "lock")
    monkeypatch.setattr(rate_limiter, "RATE_LIMIT_SECS", 180)

    assert rate_limiter.can_submit() is True
    rate_limiter.record_submit()
    assert rate_limiter.can_submit() is False
    assert rate_limiter.seconds_until_next() > 170.0

    # Fast-forward
    monkeypatch.setattr(rate_limiter, "RATE_LIMIT_SECS", 0)
    assert rate_limiter.can_submit() is True
