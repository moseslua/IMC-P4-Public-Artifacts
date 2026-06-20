"""CLI smoke tests for scripts/reconcile_portal_run.py."""

import subprocess
import sys
from pathlib import Path

import pytest

CLI = ["python", "scripts/reconcile_portal_run.py"]


def test_help_prints_and_exits_zero():
    result = subprocess.run(CLI + ["--help"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "--model" in result.stdout
    assert "--all-models" in result.stdout
    assert "--both-limit-rules" in result.stdout
    assert "--validation-set" in result.stdout
    assert "--engine" in result.stdout
    assert "--engine-parity" in result.stdout


def test_missing_log_path_errors():
    result = subprocess.run(CLI, capture_output=True, text=True)
    assert result.returncode != 0
    assert "either provide a log_path" in result.stderr


def test_nonexistent_log_errors(tmp_path):
    result = subprocess.run(
        CLI + [str(tmp_path / "does-not-exist.log")],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "log not found" in result.stderr


def test_smoke_against_synthetic_fixture(tmp_path):
    # Use the test fixture as if it were a portal download
    fix = Path("tests/backtester/reconcile/fixtures/synthetic_run.log")
    if not fix.is_file():
        pytest.skip("fixture missing")
    result = subprocess.run(
        CLI + [str(fix), "--out-dir", str(tmp_path)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "summary.md").is_file()
    assert (tmp_path / "tick_diffs.csv").is_file()
    assert (tmp_path / "tick_diffs.jsonl").is_file()
