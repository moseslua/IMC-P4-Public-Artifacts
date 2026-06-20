"""Tests for report writers."""

from pathlib import Path

from src.backtester.reconcile.portal_reader import parse_portal_log
from src.backtester.reconcile.replay_runner import replay_portal_run
from src.backtester.reconcile.report import write_run_report, write_scorecard


FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_run.log"


def test_write_run_report_emits_three_artifacts(tmp_path):
    run = parse_portal_log(FIXTURE)
    r = replay_portal_run(run, fill_model_name="intercept",
                         position_limit_rule="keep_one_side",
                         limits={"FOO": 80})
    paths = write_run_report(r, tmp_path)
    assert paths["summary"].is_file()
    assert paths["csv"].is_file()
    assert paths["jsonl"].is_file()
    # JSONL is line-delimited
    with open(paths["jsonl"]) as f:
        lines = [l for l in f.read().splitlines() if l]
    assert len(lines) == len(r.diffs)
    import json
    for l in lines:
        json.loads(l)  # each line is valid JSON


def test_run_report_idempotent(tmp_path):
    run = parse_portal_log(FIXTURE)
    r = replay_portal_run(run, fill_model_name="intercept",
                         position_limit_rule="keep_one_side",
                         limits={"FOO": 80})
    p1 = write_run_report(r, tmp_path / "first")
    p2 = write_run_report(r, tmp_path / "second")
    assert p1["csv"].read_bytes() == p2["csv"].read_bytes()
    assert p1["jsonl"].read_bytes() == p2["jsonl"].read_bytes()


def test_scorecard_before_after_delta(tmp_path):
    """When pre_fix_results supplied, scorecard emits a Before/After delta block."""
    run = parse_portal_log(FIXTURE)
    post = replay_portal_run(run, fill_model_name="intercept",
                             position_limit_rule="keep_one_side",
                             limits={"FOO": 80})
    pre = replay_portal_run(run, fill_model_name="intercept",
                            position_limit_rule="keep_one_side",
                            limits={"FOO": 80})
    path = write_scorecard([post], tmp_path / "score.md", pre_fix_results=[pre])
    txt = path.read_text()
    assert "Before/After delta" in txt
    assert "Tier1 Δ" in txt


def test_write_scorecard_handles_multiple_results(tmp_path):
    run = parse_portal_log(FIXTURE)
    r1 = replay_portal_run(run, fill_model_name="intercept",
                          position_limit_rule="keep_one_side",
                          limits={"FOO": 80})
    r2 = replay_portal_run(run, fill_model_name="accel",
                          position_limit_rule="keep_one_side",
                          limits={"FOO": 80})
    path = write_scorecard([r1, r2], tmp_path / "scorecard.md")
    assert path.is_file()
    txt = path.read_text()
    assert "Per-run match rates" in txt
    assert "Verdict" in txt
