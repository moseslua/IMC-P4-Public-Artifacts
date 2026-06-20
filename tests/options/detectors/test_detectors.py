"""Tests for all unusual-activity detectors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.options.detectors import detect_all
from src.options.detectors import (
    arb_persistence,
    depth_anomaly,
    flash_event,
    flow_anomaly,
    iv_jump,
    smile_anomaly,
    strike_concentration,
    sweep_detector,
    term_dislocation,
    volume_spike,
)
from src.options.schema import UnusualActivity


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _base_row(
    timestamp: int = 1,
    underlying_mid: float = 100.0,
    strike: int = 100,
    side: str = "C",
    tte: float = 0.25,
    bid: float = 3.0,
    ask: float = 4.0,
    mid: float = 3.5,
    spread: float = 1.0,
    iv: float | None = 0.20,
    moneyness: float = 0.0,
    smile_residual: float | None = 0.0,
    theo_residual: float | None = 0.0,
    depth_bid: int = 10,
    depth_ask: int = 10,
    last_trade_price: int | None = 3,
    last_trade_qty: int | None = 1,
    last_trade_side: str | None = "BUY",
) -> dict:
    return {
        "timestamp": timestamp,
        "underlying_mid": underlying_mid,
        "strike": strike,
        "side": side,
        "tte": tte,
        "bid": bid,
        "ask": ask,
        "mid": mid,
        "spread": spread,
        "iv": iv,
        "moneyness": moneyness,
        "smile_residual": smile_residual,
        "theo_residual": theo_residual,
        "depth_bid": depth_bid,
        "depth_ask": depth_ask,
        "last_trade_price": last_trade_price,
        "last_trade_qty": last_trade_qty,
        "last_trade_side": last_trade_side,
    }


def _make_chain(rows: list[dict] | None = None) -> pd.DataFrame:
    if rows is None:
        rows = [_base_row()]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# volume_spike
# ---------------------------------------------------------------------------

class TestVolumeSpike:
    def test_empty_returns_empty(self):
        assert volume_spike.detect(pd.DataFrame()) == []

    def test_single_row_no_rolling(self):
        df = _make_chain([_base_row()])
        assert volume_spike.detect(df) == []

    def test_missing_column_returns_empty(self):
        df = pd.DataFrame({"timestamp": [1], "strike": [100], "side": ["C"]})
        assert volume_spike.detect(df) == []

    def test_planted_spike(self):
        rows = []
        for t in range(1, 26):
            qty = 1000 if t == 25 else 5
            rows.append(_base_row(timestamp=t, strike=100, side="C", last_trade_qty=qty))
        df = _make_chain(rows)
        alerts = volume_spike.detect(df, z_threshold=2.0, window=20)
        assert len(alerts) >= 1
        assert all(a.alert_type == "volume_spike" for a in alerts)
        assert any(a.timestamp == 25 for a in alerts)


# ---------------------------------------------------------------------------
# iv_jump
# ---------------------------------------------------------------------------

class TestIvJump:
    def test_empty_returns_empty(self):
        assert iv_jump.detect(pd.DataFrame()) == []

    def test_missing_iv_column(self):
        df = pd.DataFrame({"timestamp": [1, 2], "strike": [100, 100], "side": ["C", "C"]})
        assert iv_jump.detect(df) == []

    def test_planted_jump(self):
        rows = []
        for t in range(1, 6):
            iv = 0.50 if t == 5 else 0.20
            rows.append(_base_row(timestamp=t, strike=100, side="C", iv=iv))
        df = _make_chain(rows)
        alerts = iv_jump.detect(df, iv_threshold=0.05)
        assert len(alerts) >= 1
        assert all(a.alert_type == "iv_jump" for a in alerts)
        assert any(a.timestamp == 5 for a in alerts)


# ---------------------------------------------------------------------------
# flow_anomaly
# ---------------------------------------------------------------------------

class TestFlowAnomaly:
    def test_empty_returns_empty(self):
        assert flow_anomaly.detect(pd.DataFrame()) == []

    def test_missing_column(self):
        df = pd.DataFrame({"timestamp": [1], "side": ["C"]})
        assert flow_anomaly.detect(df) == []

    def test_planted_pc_ratio(self):
        rows = [
            _base_row(timestamp=1, side="C", last_trade_qty=10),
            _base_row(timestamp=1, side="P", last_trade_qty=100),
        ]
        df = _make_chain(rows)
        alerts = flow_anomaly.detect(df, pc_ratio_threshold=2.0)
        assert len(alerts) >= 1
        assert any(a.alert_type == "flow_anomaly" for a in alerts)


# ---------------------------------------------------------------------------
# flash_event
# ---------------------------------------------------------------------------

class TestFlashEvent:
    def test_empty_returns_empty(self):
        assert flash_event.detect(pd.DataFrame()) == []

    def test_too_few_ticks(self):
        rows = [
            _base_row(timestamp=1, underlying_mid=100.0),
            _base_row(timestamp=2, underlying_mid=101.0),
        ]
        assert flash_event.detect(_make_chain(rows)) == []

    def test_planted_flash(self):
        rows = []
        prices = [100.0] * 10 + [105.0, 110.0, 115.0]  # 3 big consecutive jumps
        for t, p in enumerate(prices, 1):
            rows.append(_base_row(timestamp=t, underlying_mid=p))
        df = _make_chain(rows)
        alerts = flash_event.detect(df, std_threshold=1.5, consecutive_ticks=3)
        assert len(alerts) >= 1
        assert all(a.alert_type == "flash_event" for a in alerts)


# ---------------------------------------------------------------------------
# strike_concentration
# ---------------------------------------------------------------------------

class TestStrikeConcentration:
    def test_empty_returns_empty(self):
        assert strike_concentration.detect(pd.DataFrame()) == []

    def test_missing_column(self):
        df = pd.DataFrame({"timestamp": [1], "strike": [100], "side": ["C"]})
        assert strike_concentration.detect(df) == []

    def test_planted_concentration(self):
        rows = []
        for k in [70, 75, 80, 85, 90]:
            rows.append(
                _base_row(
                    timestamp=1,
                    strike=k,
                    side="P",
                    moneyness=-0.30,
                    last_trade_qty=50,
                )
            )
        df = _make_chain(rows)
        alerts = strike_concentration.detect(df, min_strikes=3, otm_threshold=0.05)
        assert len(alerts) >= 1
        assert all(a.alert_type == "strike_concentration" for a in alerts)


# ---------------------------------------------------------------------------
# term_dislocation
# ---------------------------------------------------------------------------

class TestTermDislocation:
    def test_empty_returns_empty(self):
        assert term_dislocation.detect(pd.DataFrame()) == []

    def test_single_expiry_skipped(self):
        rows = [
            _base_row(timestamp=1, tte=0.25, iv=0.20),
            _base_row(timestamp=1, tte=0.25, iv=0.21),
        ]
        assert term_dislocation.detect(_make_chain(rows)) == []

    def test_planted_dislocation(self):
        rows = []
        for t in range(1, 11):
            near_iv = 0.20
            far_iv = 0.40 if t == 10 else 0.21
            rows.append(_base_row(timestamp=t, tte=0.25, iv=near_iv))
            rows.append(_base_row(timestamp=t, tte=0.50, iv=far_iv))
        df = _make_chain(rows)
        alerts = term_dislocation.detect(df, z_threshold=1.5)
        assert len(alerts) >= 1
        assert all(a.alert_type == "term_dislocation" for a in alerts)


# ---------------------------------------------------------------------------
# smile_anomaly
# ---------------------------------------------------------------------------

class TestSmileAnomaly:
    def test_empty_returns_empty(self):
        assert smile_anomaly.detect(pd.DataFrame()) == []

    def test_missing_column(self):
        df = pd.DataFrame({"timestamp": [1], "strike": [100]})
        assert smile_anomaly.detect(df) == []

    def test_planted_anomaly(self):
        rows = [
            _base_row(timestamp=1, smile_residual=0.05),
            _base_row(timestamp=1, smile_residual=0.50),
        ]
        df = _make_chain(rows)
        alerts = smile_anomaly.detect(df, residual_threshold=0.10)
        assert len(alerts) >= 1
        assert all(a.alert_type == "smile_anomaly" for a in alerts)


# ---------------------------------------------------------------------------
# arb_persistence
# ---------------------------------------------------------------------------

class TestArbPersistence:
    def test_empty_returns_empty(self):
        assert arb_persistence.detect(pd.DataFrame()) == []

    def test_no_violations_returns_empty(self):
        rows = [
            _base_row(timestamp=1, strike=100, side="C", mid=10.0, underlying_mid=100.0),
            _base_row(timestamp=2, strike=100, side="C", mid=10.0, underlying_mid=100.0),
        ]
        assert arb_persistence.detect(_make_chain(rows), min_ticks=2) == []

    def test_planted_persistence(self):
        # ITM call with mid below intrinsic persists for 5 ticks
        rows = []
        for t in range(1, 6):
            rows.append(
                _base_row(
                    timestamp=t,
                    strike=90,
                    side="C",
                    mid=5.0,
                    underlying_mid=100.0,
                    bid=4.0,
                    ask=6.0,
                )
            )
            rows.append(
                _base_row(
                    timestamp=t,
                    strike=90,
                    side="P",
                    mid=0.5,
                    underlying_mid=100.0,
                    bid=0.0,
                    ask=1.0,
                )
            )
        df = _make_chain(rows)
        alerts = arb_persistence.detect(df, min_ticks=3)
        assert len(alerts) >= 1
        assert all(a.alert_type == "arb_persistence" for a in alerts)
        assert any(a.metrics["run_length"] >= 3 for a in alerts)


# ---------------------------------------------------------------------------
# depth_anomaly
# ---------------------------------------------------------------------------

class TestDepthAnomaly:
    def test_empty_returns_empty(self):
        assert depth_anomaly.detect(pd.DataFrame()) == []

    def test_single_row(self):
        assert depth_anomaly.detect(_make_chain([_base_row()])) == []

    def test_planted_drop(self):
        rows = [
            _base_row(timestamp=1, strike=100, side="C", depth_bid=20, depth_ask=20),
            _base_row(timestamp=2, strike=100, side="C", depth_bid=2, depth_ask=2),
        ]
        df = _make_chain(rows)
        alerts = depth_anomaly.detect(df, drop_threshold=0.5)
        assert len(alerts) == 1
        assert alerts[0].alert_type == "depth_anomaly"
        assert alerts[0].metrics["drop"] == pytest.approx(0.90)


# ---------------------------------------------------------------------------
# sweep_detector
# ---------------------------------------------------------------------------

class TestSweepDetector:
    def test_empty_returns_empty(self):
        assert sweep_detector.detect(pd.DataFrame()) == []

    def test_no_large_qty(self):
        assert sweep_detector.detect(_make_chain([_base_row()])) == []

    def test_planted_sweep(self):
        rows = [
            _base_row(
                timestamp=1,
                strike=100,
                side="C",
                depth_bid=5,
                depth_ask=5,
                last_trade_qty=50,
            )
        ]
        df = _make_chain(rows)
        alerts = sweep_detector.detect(df, qty_multiplier=3.0)
        assert len(alerts) == 1
        assert alerts[0].alert_type == "sweep"
        assert alerts[0].metrics["ratio"] == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# detect_all
# ---------------------------------------------------------------------------

class TestDetectAll:
    def test_empty_returns_empty(self):
        assert detect_all(pd.DataFrame()) == []

    def test_aggregates_and_sorts(self):
        # Plant a smile anomaly at t=2 and a sweep at t=1
        rows = [
            _base_row(
                timestamp=2,
                strike=100,
                side="C",
                smile_residual=0.50,
            ),
            _base_row(
                timestamp=1,
                strike=100,
                side="C",
                depth_bid=5,
                depth_ask=5,
                last_trade_qty=50,
            ),
        ]
        df = _make_chain(rows)
        alerts = detect_all(
            df,
            residual_threshold=0.10,
            qty_multiplier=3.0,
            z_threshold=1.0,
            pc_ratio_threshold=10.0,
            std_threshold=10.0,
            consecutive_ticks=10,
            min_strikes=10,
            otm_threshold=0.05,
            iv_threshold=10.0,
            drop_threshold=0.9,
            min_ticks=10,
        )
        assert len(alerts) >= 2
        ts_list = [a.timestamp for a in alerts]
        assert ts_list == sorted(ts_list)
        types = {a.alert_type for a in alerts}
        assert "smile_anomaly" in types
        assert "sweep" in types

    def test_single_row_no_crash(self):
        df = _make_chain([_base_row()])
        alerts = detect_all(df)
        assert isinstance(alerts, list)
