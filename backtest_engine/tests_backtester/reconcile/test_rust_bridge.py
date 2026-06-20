"""Tests for the Rust bridge. Rust integration tests require the release
binary; those are marked and skipped when the binary is missing so CI stays
portable."""

import csv
from pathlib import Path

import pytest

from src.backtester.reconcile.portal_reader import parse_portal_log
from src.backtester.reconcile.rust_bridge import (
    RUST_BINARY,
    RUST_TRADER,
    build_rust_replay_result,
    load_rust_fills_by_ts,
)
from src.backtester.event_log import Fill


FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_run.log"


def test_build_rust_replay_result_with_synthetic_fills(tmp_path):
    """Given synthetic pre-computed fills, the Rust result builder runs the
    same 5-tier diff as the Python runner in oracle mode."""
    run = parse_portal_log(FIXTURE)
    # Force Tier-1 pass: fill exactly what the portal fills
    # Fixture: t=0 BUY 3@102 (GT), t=100 SELL 1@100 (GT)
    fills_by_ts = {
        0: [Fill(symbol="FOO", price=102, quantity=3, side="BUY", fill_source="rust")],
        100: [Fill(symbol="FOO", price=100, quantity=1, side="SELL", fill_source="rust")],
    }
    result = build_rust_replay_result(run, fills_by_ts)
    assert result.meta.fill_model == "rust"
    assert result.meta.position_limit_rule == "cancel_all"
    # Two ticks × one product
    assert len(result.diffs) == 2
    # Both Tier-1 should pass
    assert all(d.tier1 for d in result.diffs)


def test_load_rust_fills_by_ts_parses_trades_csv(tmp_path):
    """The loader reads a Rust-format trades.csv into Fill objects."""
    run_dir = tmp_path / "rust-fake"
    run_dir.mkdir()
    trades_path = run_dir / "trades.csv"
    with open(trades_path, "w", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["timestamp", "buyer", "seller", "symbol", "currency", "price", "quantity"])
        w.writerow(["0", "SUBMISSION", "", "FOO", "XIRECS", "102", "3"])
        w.writerow(["100", "", "SUBMISSION", "FOO", "XIRECS", "100", "1"])
        # Non-submission row — should be ignored
        w.writerow(["100", "", "", "FOO", "XIRECS", "99", "2"])
    out = load_rust_fills_by_ts(run_dir)
    assert set(out.keys()) == {0, 100}
    assert out[0][0].side == "BUY" and out[0][0].quantity == 3
    assert out[100][0].side == "SELL" and out[100][0].quantity == 1


@pytest.mark.skipif(
    not RUST_BINARY.is_file(),
    reason=f"Rust binary missing at {RUST_BINARY}; run cargo build --release",
)
def test_rust_bridge_end_to_end_on_real_log():
    """Integration: invoke Rust binary on a real portal log and diff.

    Requires:
    - cargo-built release binary
    - libpython on LD_LIBRARY_PATH (handled inside run_rust_backtester)
    """
    log = Path("performance/287517/287517.log")
    if not log.is_file():
        pytest.skip("portal log 287517 not present")
    run = parse_portal_log(log)
    from src.backtester.reconcile.rust_bridge import replay_portal_run_rust
    result = replay_portal_run_rust(run, log)
    # Regression target: Rust Tier-1 ≥ 99.5% on this log
    rates = sum(1 for d in result.diffs if d.tier1) / max(len(result.diffs), 1)
    assert rates >= 0.995, f"Rust Tier-1 on 287517 fell below 99.5%: {rates:.4%}"
