"""Tests for src/options/skew_tracker.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.options.skew_tracker import track_skew
from src.options.schema import OPTION_CHAIN_SCHEMA


def _make_chain(rows: list[dict]) -> pd.DataFrame:
    """Build a chain DataFrame with all OPTION_CHAIN_SCHEMA columns."""
    df = pd.DataFrame(rows)
    defaults = {
        "bid": 0,
        "ask": 1,
        "spread": 1,
        "depth_bid": 10,
        "depth_ask": 10,
    }
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val

    for col in ("smile_residual", "theo_residual", "iv"):
        if col not in df.columns:
            df[col] = np.nan

    for col in ("last_trade_price", "last_trade_qty"):
        if col not in df.columns:
            df[col] = pd.NA

    if "last_trade_side" not in df.columns:
        df["last_trade_side"] = pd.NA

    df = df[list(OPTION_CHAIN_SCHEMA.keys())]
    for col, dtype in OPTION_CHAIN_SCHEMA.items():
        if dtype == "Int64":
            df[col] = df[col].astype("Int64")
        elif dtype == "str":
            df[col] = df[col].astype("object")
        else:
            df[col] = df[col].astype(dtype)
    return df


class TestTrackSkewEmpty:
    def test_empty_dataframe(self):
        out = track_skew(pd.DataFrame())
        assert out.empty
        assert list(out.columns) == [
            "timestamp",
            "risk_reversal_25d",
            "butterfly_metric",
            "skewness",
        ]


class TestTrackSkewSingleTimestamp:
    def test_risk_reversal_25d(self):
        rows = [
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 95,
             "side": "P", "tte": 0.25, "mid": 5.0, "iv": 0.25,
             "moneyness": -0.5},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "P", "tte": 0.25, "mid": 3.0, "iv": 0.20,
             "moneyness": 0.0},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 105,
             "side": "C", "tte": 0.25, "mid": 2.0, "iv": 0.18,
             "moneyness": 0.5},
        ]
        chain = _make_chain(rows)
        out = track_skew(chain)

        assert len(out) == 1
        assert out.iloc[0]["timestamp"] == 1.0
        # put_iv_25d = 0.25, call_iv_25d = 0.18
        assert out.iloc[0]["risk_reversal_25d"] == pytest.approx(0.07)

    def test_butterfly_metric(self):
        rows = [
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 95,
             "side": "P", "tte": 0.25, "mid": 5.0, "iv": 0.25,
             "moneyness": -0.5},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "P", "tte": 0.25, "mid": 3.0, "iv": 0.20,
             "moneyness": 0.0},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 105,
             "side": "C", "tte": 0.25, "mid": 2.0, "iv": 0.18,
             "moneyness": 0.5},
        ]
        chain = _make_chain(rows)
        out = track_skew(chain)

        # butterfly = (0.25 - 2*0.20 + 0.18) / 5^2 = 0.03 / 25 = 0.0012
        assert out.iloc[0]["butterfly_metric"] == pytest.approx(0.0012)

    def test_skewness_positive(self):
        # IV distribution skewed right.
        rows = [
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 90,
             "side": "P", "tte": 0.25, "mid": 5.0, "iv": 0.15,
             "moneyness": -1.0},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 95,
             "side": "P", "tte": 0.25, "mid": 4.0, "iv": 0.18,
             "moneyness": -0.5},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "mid": 3.0, "iv": 0.20,
             "moneyness": 0.0},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 105,
             "side": "C", "tte": 0.25, "mid": 2.0, "iv": 0.30,
             "moneyness": 0.5},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 110,
             "side": "C", "tte": 0.25, "mid": 1.0, "iv": 0.50,
             "moneyness": 1.0},
        ]
        chain = _make_chain(rows)
        out = track_skew(chain)

        assert out.iloc[0]["skewness"] > 0

    def test_skewness_negative(self):
        # IV distribution skewed left (low-side outlier).
        rows = [
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 90,
             "side": "P", "tte": 0.25, "mid": 5.0, "iv": 0.05,
             "moneyness": -1.0},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 95,
             "side": "P", "tte": 0.25, "mid": 4.0, "iv": 0.10,
             "moneyness": -0.5},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "mid": 3.0, "iv": 0.20,
             "moneyness": 0.0},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 105,
             "side": "C", "tte": 0.25, "mid": 2.0, "iv": 0.22,
             "moneyness": 0.5},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 110,
             "side": "C", "tte": 0.25, "mid": 1.0, "iv": 0.25,
             "moneyness": 1.0},
        ]
        chain = _make_chain(rows)
        out = track_skew(chain)

        assert out.iloc[0]["skewness"] < 0
    def test_missing_25d_put_returns_nan_risk_reversal(self):
        rows = [
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "mid": 3.0, "iv": 0.20,
             "moneyness": 0.0},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 105,
             "side": "C", "tte": 0.25, "mid": 2.0, "iv": 0.18,
             "moneyness": 0.5},
        ]
        chain = _make_chain(rows)
        out = track_skew(chain)

        assert pd.isna(out.iloc[0]["risk_reversal_25d"])

    def test_missing_25d_call_returns_nan_risk_reversal(self):
        rows = [
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 95,
             "side": "P", "tte": 0.25, "mid": 4.0, "iv": 0.22,
             "moneyness": -0.5},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "P", "tte": 0.25, "mid": 3.0, "iv": 0.20,
             "moneyness": 0.0},
        ]
        chain = _make_chain(rows)
        out = track_skew(chain)

        assert pd.isna(out.iloc[0]["risk_reversal_25d"])

    def test_insufficient_points_butterfly(self):
        rows = [
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "mid": 3.0, "iv": 0.20,
             "moneyness": 0.0},
        ]
        chain = _make_chain(rows)
        out = track_skew(chain)

        assert pd.isna(out.iloc[0]["butterfly_metric"])

    def test_insufficient_points_skewness(self):
        rows = [
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "mid": 3.0, "iv": 0.20,
             "moneyness": 0.0},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 105,
             "side": "C", "tte": 0.25, "mid": 2.0, "iv": 0.18,
             "moneyness": 0.5},
        ]
        chain = _make_chain(rows)
        out = track_skew(chain)

        assert pd.isna(out.iloc[0]["skewness"])

    def test_multiple_timestamps(self):
        rows = []
        for ts in range(1, 4):
            rows.extend([
                {"timestamp": ts, "underlying_mid": 100.0, "strike": 95,
                 "side": "P", "tte": 0.25, "mid": 5.0, "iv": 0.25 + ts * 0.01,
                 "moneyness": -0.5},
                {"timestamp": ts, "underlying_mid": 100.0, "strike": 100,
                 "side": "P", "tte": 0.25, "mid": 3.0, "iv": 0.20,
                 "moneyness": 0.0},
                {"timestamp": ts, "underlying_mid": 100.0, "strike": 105,
                 "side": "C", "tte": 0.25, "mid": 2.0, "iv": 0.18,
                 "moneyness": 0.5},
            ])
        chain = _make_chain(rows)
        out = track_skew(chain)

        assert len(out) == 3
        assert set(out["timestamp"].tolist()) == {1.0, 2.0, 3.0}
        # Risk reversal increases with put IV.
        assert out.iloc[0]["risk_reversal_25d"] < out.iloc[2]["risk_reversal_25d"]

    def test_butterfly_with_uneven_strike_spacing(self):
        rows = [
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 94,
             "side": "P", "tte": 0.25, "mid": 5.0, "iv": 0.24,
             "moneyness": -0.6},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "mid": 3.0, "iv": 0.20,
             "moneyness": 0.0},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 107,
             "side": "C", "tte": 0.25, "mid": 2.0, "iv": 0.18,
             "moneyness": 0.7},
        ]
        chain = _make_chain(rows)
        out = track_skew(chain)

        # dK = (107 - 94) / 2 = 6.5
        # butterfly = (0.24 - 2*0.20 + 0.18) / 6.5^2 = 0.02 / 42.25 ≈ 0.000473
        assert out.iloc[0]["butterfly_metric"] == pytest.approx(0.02 / 42.25, abs=1e-6)

    def test_no_valid_iv(self):
        rows = [
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 95,
             "side": "P", "tte": 0.25, "mid": 5.0, "iv": np.nan,
             "moneyness": -0.5},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 105,
             "side": "C", "tte": 0.25, "mid": 2.0, "iv": np.nan,
             "moneyness": 0.5},
        ]
        chain = _make_chain(rows)
        out = track_skew(chain)

        assert pd.isna(out.iloc[0]["risk_reversal_25d"])
        assert pd.isna(out.iloc[0]["butterfly_metric"])
        assert pd.isna(out.iloc[0]["skewness"])
