"""Unit tests for the portal-log parser on a synthetic 2-tick fixture."""

from pathlib import Path

import pytest

from src.backtester.reconcile.portal_reader import parse_portal_log, _coerce_int_price


FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_run.log"


def test_parses_expected_structure():
    run = parse_portal_log(FIXTURE)
    assert run.submission_id == "synthetic_run"  # filename stem
    assert run.day == 1
    assert run.products == ["FOO"]
    assert len(run.ticks) == 2


def test_tick_zero_book_and_orders():
    run = parse_portal_log(FIXTURE)
    t0 = run.ticks[0]
    assert t0.timestamp == 0
    foo = t0.book["FOO"]
    assert foo.buy_orders == {100: 10}
    assert foo.sell_orders == {102: -8}
    assert t0.submitted_orders["FOO"][0].price == 102
    assert t0.submitted_orders["FOO"][0].quantity == 3
    assert t0.position_before == {}
    assert t0.conversions == 0


def test_market_trades_derived_from_trade_history():
    """Market trades at tick T come from tradeHistory (not lambdaLog's sticky state[5]).

    Both bot-bot trades AND SUBMISSION-involving trades are included;
    SUBMISSION-involving ones are re-emitted as synthetic 'BOT_AGGRESSOR'
    trades so the fill model can reproduce passive fills.
    """
    run = parse_portal_log(FIXTURE)
    # Fixture tradeHistory at ts=0: [SUBMISSION BUY 102@3, bot-bot 100@2]
    # So market_trades at ts=0 should contain 2 entries: the bot-bot plus a
    # synthetic BOT_AGGRESSOR seller emitted for the SUBMISSION buy (102@3).
    t0 = run.ticks[0]
    mt0 = t0.market_trades["FOO"]
    assert len(mt0) == 2
    # Bot-bot @ 100
    bot_bot = [m for m in mt0 if m.price == 100]
    assert len(bot_bot) == 1 and bot_bot[0].buyer == "" and bot_bot[0].seller == ""
    # Synthetic aggressor @ 102 — SUBMISSION was buyer so bot was seller aggressor
    synth = [m for m in mt0 if m.price == 102]
    assert len(synth) == 1 and synth[0].seller == "BOT_AGGRESSOR" and synth[0].buyer == ""

    # At ts=100 there's one SUBMISSION SELL 100@1 → bot was buyer aggressor
    t1 = run.ticks[1]
    mt1 = t1.market_trades["FOO"]
    assert len(mt1) == 1
    assert mt1[0].price == 100 and mt1[0].buyer == "BOT_AGGRESSOR" and mt1[0].seller == ""


def test_gt_fills_submission_only():
    run = parse_portal_log(FIXTURE)
    t0 = run.ticks[0]
    # Only SUBMISSION trade at ts=0 kept; bot-bot 100@2 filtered
    assert len(t0.gt_fills) == 1
    assert t0.gt_fills[0].buyer == "SUBMISSION"
    assert t0.gt_fills[0].price == 102
    assert t0.gt_fills[0].quantity == 3

    t1 = run.ticks[1]
    assert len(t1.gt_fills) == 1
    assert t1.gt_fills[0].seller == "SUBMISSION"
    assert t1.gt_fills[0].price == 100


def test_activities_mid_and_pnl():
    run = parse_portal_log(FIXTURE)
    assert run.ticks[0].gt_mid["FOO"] == 101.0
    assert run.ticks[0].gt_pnl["FOO"] == 0.0
    assert run.ticks[1].gt_mid["FOO"] == 101.0
    assert run.ticks[1].gt_pnl["FOO"] == -0.5


def test_coerce_int_price_accepts_integral_float():
    assert _coerce_int_price(13007.0) == 13007
    assert _coerce_int_price(13007) == 13007
    assert _coerce_int_price("13007") == 13007


def test_coerce_int_price_rejects_non_integral():
    with pytest.raises(ValueError):
        _coerce_int_price(13007.5)


def test_regression_real_portal_log():
    """Lightweight regression: real portal log parses with expected shape."""
    real_path = Path("performance/287517/287517.log")
    if not real_path.exists():
        pytest.skip(f"portal log not present at {real_path}")
    run = parse_portal_log(real_path)
    assert run.submission_id == "287517"
    assert len(run.ticks) == 1000
    assert set(run.products) == {"ASH_COATED_OSMIUM", "INTARIAN_PEPPER_ROOT"}
    # Spot-check: tick 0 has the two PEPPER orders we know about
    t0 = run.ticks[0]
    assert "INTARIAN_PEPPER_ROOT" in t0.submitted_orders
    assert len(t0.submitted_orders["INTARIAN_PEPPER_ROOT"]) == 2
    # Timestamps are multiples of 100
    assert t0.timestamp == 0
    assert run.ticks[-1].timestamp == 99900
