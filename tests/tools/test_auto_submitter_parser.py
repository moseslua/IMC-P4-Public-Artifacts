"""Tests for tools.auto_submitter.download_parser."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools.auto_submitter import download_parser


def _make_portal_json(total_pnl: float = 1234.56) -> dict:
    """Return a minimal portal JSON envelope."""
    return {
        "activitiesLog": (
            "day;timestamp;product;bid_price_1;bid_volume_1;ask_price_1;ask_volume_1;mid_price;profit_and_loss\n"
            "1;0;ASH_COATED_OSMIUM;100;1;102;1;101;500.0\n"
            "1;0;INTARIAN_PEPPER_ROOT;200;1;202;1;201;734.56\n"
        ),
        "tradeHistory": [],
        "logs": [],
    }


def test_fallback_parse_log_file(tmp_path: Path) -> None:
    log_path = tmp_path / "286731.log"
    envelope = _make_portal_json()
    log_path.write_text(json.dumps(envelope))

    metrics = download_parser._fallback_parse(log_path)
    assert metrics["run_id"] == "286731"
    assert metrics["total_pnl"] == pytest.approx(1234.56)
    assert metrics["per_product"]["ASH_COATED_OSMIUM"] == pytest.approx(500.0)
    assert metrics["per_product"]["INTARIAN_PEPPER_ROOT"] == pytest.approx(734.56)


def test_extract_metrics_from_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(download_parser, "_HAS_PORTAL_READER", False)
    log_path = tmp_path / "286731.log"
    envelope = _make_portal_json()
    log_path.write_text(json.dumps(envelope))

    metrics = download_parser.extract_metrics(log_path)
    assert metrics["run_id"] == "286731"
    assert metrics["total_pnl"] == pytest.approx(1234.56)


def test_extract_metrics_from_zip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(download_parser, "_HAS_PORTAL_READER", False)
    zip_path = tmp_path / "286731.zip"
    envelope = _make_portal_json()
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("286731.log", json.dumps(envelope))

    metrics = download_parser.extract_metrics(zip_path)
    assert metrics["run_id"] == "286731"
    assert metrics["total_pnl"] == pytest.approx(1234.56)


def test_extract_metrics_missing_log_in_zip_raises(tmp_path: Path) -> None:
    zip_path = tmp_path / "empty.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("readme.txt", "hello")

    with pytest.raises(ValueError, match="No .log file found"):
        download_parser.extract_metrics(zip_path)


def test_save_to_canonical_location(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(download_parser, "PORTAL_ARTIFACT_ROOT", tmp_path)
    artifact = tmp_path / "286731.zip"
    artifact.write_bytes(b"fake")

    dest = download_parser.save_to_canonical_location(artifact, "286731", round_num=2)
    assert dest.exists()
    assert dest.parent.name == "286731"
    assert dest.parent.parent.name == "round-2"
