"""Tests for src/options/greeks.py compute_greeks."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.options.greeks import compute_greeks
from src.options.schema import GREEKS_SCHEMA


def _make_chain(rows: list[dict]) -> pd.DataFrame:
    """Helper to build a chain DataFrame with all required columns."""
    df = pd.DataFrame(rows)
    # Ensure iv is nullable float
    df["iv"] = df["iv"].astype("float64")
    return df


class TestComputeGreeksSchema:
    def test_empty_input_returns_empty_with_schema(self):
        out = compute_greeks(pd.DataFrame())
        assert out.empty
        assert list(out.columns) == list(GREEKS_SCHEMA.keys())
        for col, dtype in GREEKS_SCHEMA.items():
            if dtype == "str":
                assert out[col].dtype.name == "object"
            else:
                assert out[col].dtype == dtype

    def test_correct_schema_on_non_empty(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "mid": 4.0, "iv": 0.2},
        ])
        out = compute_greeks(chain)
        assert list(out.columns) == list(GREEKS_SCHEMA.keys())
        for col, dtype in GREEKS_SCHEMA.items():
            if dtype == "str":
                assert out[col].dtype.name == "object"
            else:
                assert out[col].dtype == dtype


class TestComputeGreeksNoPositions:
    def test_all_positions_zero_when_no_positions_df(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "mid": 4.0, "iv": 0.2},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "P", "tte": 0.25, "mid": 4.0, "iv": 0.2},
        ])
        out = compute_greeks(chain)
        assert (out["position"] == 0).all()
        assert (out["delta"] == 0.0).all()
        assert (out["gamma"] == 0.0).all()
        assert (out["theta"] == 0.0).all()
        assert (out["vega"] == 0.0).all()
        assert (out["vanna"] == 0.0).all()
        assert (out["charm"] == 0.0).all()


class TestComputeGreeksWithPositions:
    def test_position_scaling(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "mid": 4.0, "iv": 0.2},
        ])
        positions = pd.DataFrame([
            {"timestamp": 1, "strike": 100, "side": "C", "position": 2},
        ])
        out = compute_greeks(chain, positions)
        assert out.iloc[0]["position"] == 2
        # Delta should be scaled by position
        from src.analyzer.options_pricer import bs_call
        _, delta = bs_call(100.0, 100, 0.25, 0.2)
        assert abs(out.iloc[0]["delta"] - delta * 2) < 1e-6

    def test_missing_position_defaults_to_zero(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "mid": 4.0, "iv": 0.2},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 105,
             "side": "P", "tte": 0.25, "mid": 6.0, "iv": 0.22},
        ])
        positions = pd.DataFrame([
            {"timestamp": 1, "strike": 100, "side": "C", "position": 3},
        ])
        out = compute_greeks(chain, positions)
        assert out.iloc[0]["position"] == 3
        assert out.iloc[1]["position"] == 0


class TestComputeGreeksEdgeCases:
    def test_none_iv_returns_all_zero_greeks(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "mid": 4.0, "iv": None},
        ])
        out = compute_greeks(chain)
        assert out.iloc[0]["delta"] == 0.0
        assert out.iloc[0]["gamma"] == 0.0
        assert out.iloc[0]["theta"] == 0.0
        assert out.iloc[0]["vega"] == 0.0
        assert out.iloc[0]["vanna"] == 0.0
        assert out.iloc[0]["charm"] == 0.0

    def test_t_zero_boundary(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.0, "mid": 0.0, "iv": 0.2},
        ])
        out = compute_greeks(chain)
        # At T=0, gamma/theta/vega/vanna/charm are all zero
        assert out.iloc[0]["gamma"] == 0.0
        assert out.iloc[0]["theta"] == 0.0
        assert out.iloc[0]["vega"] == 0.0
        assert out.iloc[0]["vanna"] == 0.0
        assert out.iloc[0]["charm"] == 0.0

    def test_sigma_zero_boundary(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "mid": 0.0, "iv": 0.0},
        ])
        out = compute_greeks(chain)
        assert out.iloc[0]["gamma"] == 0.0
        assert out.iloc[0]["theta"] == 0.0
        assert out.iloc[0]["vega"] == 0.0
        assert out.iloc[0]["vanna"] == 0.0
        assert out.iloc[0]["charm"] == 0.0

    def test_notional_computed(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "mid": 4.0, "iv": 0.2},
        ])
        positions = pd.DataFrame([
            {"timestamp": 1, "strike": 100, "side": "C", "position": 5},
        ])
        out = compute_greeks(chain, positions)
        assert out.iloc[0]["notional"] == 500.0  # 5 * 100.0


class TestComputeGreeksPutCall:
    def test_call_and_put_greeks_differ(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "mid": 4.0, "iv": 0.2},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "P", "tte": 0.25, "mid": 4.0, "iv": 0.2},
        ])
        positions = pd.DataFrame([
            {"timestamp": 1, "strike": 100, "side": "C", "position": 1},
            {"timestamp": 1, "strike": 100, "side": "P", "position": 1},
        ])
        out = compute_greeks(chain, positions)
        # Call delta > 0, put delta < 0
        assert out.iloc[0]["delta"] > 0
        assert out.iloc[1]["delta"] < 0
        # Gamma should be equal (same params)
        assert abs(out.iloc[0]["gamma"] - out.iloc[1]["gamma"]) < 1e-10

    def test_gamma_positive_atm(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "mid": 4.0, "iv": 0.2},
        ])
        positions = pd.DataFrame([
            {"timestamp": 1, "strike": 100, "side": "C", "position": 1},
        ])
        out = compute_greeks(chain, positions)
        assert out.iloc[0]["gamma"] > 0
