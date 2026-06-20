"""Tests for src/options/term_structure.py."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.options.schema import OPTION_CHAIN_SCHEMA
from src.options.term_structure import analyze_term_structure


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


class TestEmpty:
    def test_empty_input(self):
        empty = pd.DataFrame(columns=list(OPTION_CHAIN_SCHEMA.keys()))
        out = analyze_term_structure(empty)
        assert out.empty
        assert list(out.columns) == [
            "timestamp",
            "tte",
            "atm_iv",
            "fitted_iv",
            "residual",
            "slope",
            "curvature",
        ]

    def test_empty_no_columns(self):
        out = analyze_term_structure(pd.DataFrame())
        assert out.empty
        assert list(out.columns) == [
            "timestamp",
            "tte",
            "atm_iv",
            "fitted_iv",
            "residual",
            "slope",
            "curvature",
        ]

    def test_all_missing_iv(self):
        rows = [
            {
                "timestamp": 1,
                "underlying_mid": 100.0,
                "strike": 100,
                "side": "C",
                "tte": 0.25,
                "mid": 4.0,
                "iv": None,
                "moneyness": 0.0,
            },
        ]
        chain = _make_chain(rows)
        out = analyze_term_structure(chain)
        assert out.empty


class TestSingleExpiry:
    def test_single_expiry_returns_empty(self):
        """Single expiry has no term structure to fit."""
        ts = 1
        S = 100.0
        T = 0.25
        rows = [
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 95,
                "side": "C",
                "tte": T,
                "mid": 6.0,
                "iv": 0.22,
                "moneyness": -0.33,
            },
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T,
                "mid": 4.0,
                "iv": 0.20,
                "moneyness": 0.0,
            },
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 105,
                "side": "C",
                "tte": T,
                "mid": 2.5,
                "iv": 0.18,
                "moneyness": 0.33,
            },
        ]
        chain = _make_chain(rows)
        out = analyze_term_structure(chain)

        # Single expiry → empty DataFrame with correct schema
        assert out.empty
        assert list(out.columns) == [
            "timestamp",
            "tte",
            "atm_iv",
            "fitted_iv",
            "residual",
            "slope",
            "curvature",
        ]


class TestTwoExpiries:
    def test_linear_fit_two_tenors(self):
        """Two expiries should produce a perfect linear fit and slope."""
        ts = 1
        S = 100.0
        T1, T2 = 0.25, 0.50
        # IV increases linearly with tte: 0.20 + 0.08 * tte
        iv1 = 0.20 + 0.08 * T1  # 0.22
        iv2 = 0.20 + 0.08 * T2  # 0.24

        rows = [
            # T1 — ATM at strike 100
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T1,
                "mid": 4.0,
                "iv": iv1,
                "moneyness": 0.0,
            },
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 105,
                "side": "C",
                "tte": T1,
                "mid": 2.5,
                "iv": iv1 + 0.02,
                "moneyness": 0.33,
            },
            # T2 — ATM at strike 100
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T2,
                "mid": 5.5,
                "iv": iv2,
                "moneyness": 0.0,
            },
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 105,
                "side": "C",
                "tte": T2,
                "mid": 3.5,
                "iv": iv2 + 0.02,
                "moneyness": 0.33,
            },
        ]
        chain = _make_chain(rows)
        out = analyze_term_structure(chain)

        assert len(out) == 2
        assert out["timestamp"].tolist() == [ts, ts]
        assert sorted(out["tte"].tolist()) == sorted([T1, T2])

        # Perfect linear fit → residuals ~ 0
        assert np.allclose(out["residual"], 0.0, atol=1e-10)
        assert np.allclose(out["fitted_iv"], out["atm_iv"], atol=1e-10)

        # Slope should match the synthetic linear coefficient
        assert np.isclose(out["slope"].iloc[0], 0.08, atol=1e-10)

        # Curvature is NaN with only 2 tenors
        assert out["curvature"].isna().all()

    def test_two_tenors_non_atm_skew(self):
        """ATM selection picks strike closest to underlying, not lowest IV."""
        ts = 1
        S = 100.0
        T1, T2 = 0.25, 0.50
        rows = [
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 99,
                "side": "C",
                "tte": T1,
                "mid": 4.0,
                "iv": 0.21,
                "moneyness": -0.07,
            },
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T1,
                "mid": 3.8,
                "iv": 0.20,
                "moneyness": 0.0,
            },
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 101,
                "side": "C",
                "tte": T1,
                "mid": 3.6,
                "iv": 0.19,
                "moneyness": 0.07,
            },
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T2,
                "mid": 5.0,
                "iv": 0.24,
                "moneyness": 0.0,
            },
        ]
        chain = _make_chain(rows)
        out = analyze_term_structure(chain)

        # ATM IV for T1 should be 0.20 (strike 100), not 0.21 or 0.19
        t1_row = out[out["tte"] == T1].iloc[0]
        assert t1_row["atm_iv"] == pytest.approx(0.20)


class TestThreeExpiries:
    def test_slope_and_curvature_three_tenors(self):
        """Three expiries allow both slope and curvature computation."""
        ts = 1
        S = 100.0
        T1, T2, T3 = 0.25, 0.50, 0.75
        # IV = 0.20 + 0.08 * tte  (linear, so curvature = 0)
        iv1 = 0.20 + 0.08 * T1
        iv2 = 0.20 + 0.08 * T2
        iv3 = 0.20 + 0.08 * T3

        rows = [
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T1,
                "mid": 4.0,
                "iv": iv1,
                "moneyness": 0.0,
            },
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T2,
                "mid": 5.5,
                "iv": iv2,
                "moneyness": 0.0,
            },
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T3,
                "mid": 7.0,
                "iv": iv3,
                "moneyness": 0.0,
            },
        ]
        chain = _make_chain(rows)
        out = analyze_term_structure(chain)

        assert len(out) == 3
        assert np.allclose(out["residual"], 0.0, atol=1e-10)
        assert np.isclose(out["slope"].iloc[0], 0.08, atol=1e-10)
        # Linear IV → second differences are 0 → curvature = 0
        assert np.isclose(out["curvature"].iloc[0], 0.0, atol=1e-10)

    def test_concave_curvature(self):
        """Concave term structure (decreasing slope) → negative curvature."""
        ts = 1
        S = 100.0
        T1, T2, T3 = 0.25, 0.50, 0.75
        # IVs: 0.30, 0.35, 0.38  (concave — increases at decreasing rate)
        # second diffs: 0.38 - 2*0.35 + 0.30 = -0.02
        iv1, iv2, iv3 = 0.30, 0.35, 0.38

        rows = [
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T1,
                "mid": 4.0,
                "iv": iv1,
                "moneyness": 0.0,
            },
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T2,
                "mid": 5.5,
                "iv": iv2,
                "moneyness": 0.0,
            },
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T3,
                "mid": 7.0,
                "iv": iv3,
                "moneyness": 0.0,
            },
        ]
        chain = _make_chain(rows)
        out = analyze_term_structure(chain)

        assert len(out) == 3
        assert np.isclose(out["curvature"].iloc[0], -0.02, atol=1e-10)

    def test_convex_curvature(self):
        """Convex term structure (increasing slope) → positive curvature."""
        ts = 1
        S = 100.0
        T1, T2, T3 = 0.25, 0.50, 0.75
        # IVs: 0.30, 0.38, 0.48  (convex — increases at increasing rate)
        # second diffs: 0.48 - 2*0.38 + 0.30 = 0.02
        iv1, iv2, iv3 = 0.30, 0.38, 0.48

        rows = [
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T1,
                "mid": 4.0,
                "iv": iv1,
                "moneyness": 0.0,
            },
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T2,
                "mid": 5.5,
                "iv": iv2,
                "moneyness": 0.0,
            },
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T3,
                "mid": 7.0,
                "iv": iv3,
                "moneyness": 0.0,
            },
        ]
        chain = _make_chain(rows)
        out = analyze_term_structure(chain)

        assert len(out) == 3
        assert np.isclose(out["curvature"].iloc[0], 0.02, atol=1e-10)


class TestMissingIV:
    def test_missing_iv_skips_tenor(self):
        """A tenor with all NaN IVs should be skipped."""
        ts = 1
        S = 100.0
        T1, T2, T3 = 0.25, 0.50, 0.75
        rows = [
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T1,
                "mid": 4.0,
                "iv": 0.20,
                "moneyness": 0.0,
            },
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T2,
                "mid": 5.5,
                "iv": None,
                "moneyness": 0.0,
            },
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T3,
                "mid": 7.0,
                "iv": 0.30,
                "moneyness": 0.0,
            },
        ]
        chain = _make_chain(rows)
        out = analyze_term_structure(chain)

        # T2 skipped → only 2 tenors, slope computed but no curvature
        assert len(out) == 2
        assert T2 not in out["tte"].values
        assert not out["slope"].isna().any()
        assert out["curvature"].isna().all()


class TestMultipleTimestamps:
    def test_multiple_timestamps_independent(self):
        """Each timestamp is analyzed independently."""
        S = 100.0
        rows_ts1 = [
            {
                "timestamp": 1,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": 0.25,
                "mid": 4.0,
                "iv": 0.20,
                "moneyness": 0.0,
            },
            {
                "timestamp": 1,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": 0.50,
                "mid": 5.5,
                "iv": 0.24,
                "moneyness": 0.0,
            },
        ]
        rows_ts2 = [
            {
                "timestamp": 2,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": 0.25,
                "mid": 4.0,
                "iv": 0.22,
                "moneyness": 0.0,
            },
            {
                "timestamp": 2,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": 0.50,
                "mid": 5.5,
                "iv": 0.26,
                "moneyness": 0.0,
            },
            {
                "timestamp": 2,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": 0.75,
                "mid": 7.0,
                "iv": 0.30,
                "moneyness": 0.0,
            },
        ]
        chain = _make_chain(rows_ts1 + rows_ts2)
        out = analyze_term_structure(chain)

        assert len(out) == 5
        ts1 = out[out["timestamp"] == 1]
        ts2 = out[out["timestamp"] == 2]

        assert len(ts1) == 2
        assert len(ts2) == 3

        # ts1: slope = (0.24 - 0.20) / (0.50 - 0.25) = 0.16
        assert np.isclose(ts1["slope"].iloc[0], 0.16, atol=1e-10)
        # ts1: no curvature
        assert ts1["curvature"].isna().all()

        # ts2: slope = 0.16 (perfect linear), curvature = 0
        assert np.isclose(ts2["slope"].iloc[0], 0.16, atol=1e-10)
        assert np.isclose(ts2["curvature"].iloc[0], 0.0, atol=1e-10)

    def test_one_timestamp_single_expiry_other_multi(self):
        """Mixed: one timestamp has single expiry, another has multiple."""
        S = 100.0
        rows_ts1 = [
            {
                "timestamp": 1,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": 0.25,
                "mid": 4.0,
                "iv": 0.20,
                "moneyness": 0.0,
            },
        ]
        rows_ts2 = [
            {
                "timestamp": 2,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": 0.25,
                "mid": 4.0,
                "iv": 0.20,
                "moneyness": 0.0,
            },
            {
                "timestamp": 2,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": 0.50,
                "mid": 5.5,
                "iv": 0.24,
                "moneyness": 0.0,
            },
        ]
        chain = _make_chain(rows_ts1 + rows_ts2)
        out = analyze_term_structure(chain)

        # ts1 single expiry is skipped; ts2 produces 2 rows
        assert len(out) == 2
        assert set(out["timestamp"].tolist()) == {2}
