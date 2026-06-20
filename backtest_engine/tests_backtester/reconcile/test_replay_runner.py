"""Unit tests for the portal forced-replay runner."""

from pathlib import Path

from src.backtester.reconcile.portal_reader import parse_portal_log
from src.backtester.reconcile.replay_runner import replay_portal_run


FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_run.log"


def test_runner_shape_and_determinism():
    run = parse_portal_log(FIXTURE)
    r1 = replay_portal_run(run, fill_model_name="intercept",
                           position_limit_rule="keep_one_side",
                           limits={"FOO": 80})
    r2 = replay_portal_run(run, fill_model_name="intercept",
                           position_limit_rule="keep_one_side",
                           limits={"FOO": 80})
    # Determinism
    assert r1.diffs == r2.diffs
    assert r1.final_position == r2.final_position
    # Basic shape
    assert r1.meta.parsed_ticks == 2
    assert len(r1.diffs) == 2  # one per tick per product


def test_runner_reproduces_fixture_ground_truth():
    """On the synthetic fixture, replay should match the GT fills exactly."""
    run = parse_portal_log(FIXTURE)
    r = replay_portal_run(run, fill_model_name="intercept",
                         position_limit_rule="keep_one_side",
                         limits={"FOO": 80})
    # Tick 0: BUY 3@102 (aggressive cross), GT has same
    d0 = r.diffs[0]
    assert d0.timestamp == 0 and d0.product == "FOO"
    assert d0.tier1, f"fill symdiff: {d0.fill_symdiff}"
    assert d0.tier2, f"pos {d0.replay_position} vs gt {d0.gt_position}"

    # Tick 1: SELL -1@100 (aggressive cross), GT has same
    d1 = r.diffs[1]
    assert d1.timestamp == 100 and d1.product == "FOO"
    assert d1.tier1, f"fill symdiff: {d1.fill_symdiff}"


def test_runner_no_strategy_modules_imported():
    """`strategies` package must not be loaded during replay."""
    import sys
    # Snapshot
    already_loaded = {k for k in sys.modules if k.startswith("strategies")}
    run = parse_portal_log(FIXTURE)
    replay_portal_run(run, fill_model_name="intercept",
                     position_limit_rule="keep_one_side",
                     limits={"FOO": 80})
    after = {k for k in sys.modules if k.startswith("strategies")}
    assert after == already_loaded, f"new strategy imports: {after - already_loaded}"


def test_runner_limit_rule_toggle():
    """Both rules run cleanly on the synthetic; exact behaviour diverges on
    runs that hit limits — covered by real-log regression tests."""
    run = parse_portal_log(FIXTURE)
    r_keep = replay_portal_run(run, fill_model_name="intercept",
                               position_limit_rule="keep_one_side",
                               limits={"FOO": 80})
    r_cancel = replay_portal_run(run, fill_model_name="intercept",
                                 position_limit_rule="cancel_all",
                                 limits={"FOO": 80})
    # On this tiny fixture, there's no limit-breach, so outputs match
    assert r_keep.final_position == r_cancel.final_position
