"""Tests for src/options/pnl_attribution.py attribute_pnl."""

from __future__ import annotations

import pandas as pd
import pytest

from src.options.pnl_attribution import PNL_ATTRIBUTION_COLUMNS, attribute_pnl


def _make_chain(rows: list[dict]) -> pd.DataFrame:
    """Helper to build a chain DataFrame with required columns."""
    df = pd.DataFrame(rows)
    df["iv"] = df["iv"].astype("float64")
    return df


def _make_positions(rows: list[dict]) -> pd.DataFrame:
    """Helper to build a positions DataFrame."""
    return pd.DataFrame(rows)


def _make_greeks(rows: list[dict]) -> pd.DataFrame:
    """Helper to build a greeks DataFrame with required columns."""
    df = pd.DataFrame(rows)
    for col in ["delta", "gamma", "theta", "vega"]:
        if col in df.columns:
            df[col] = df[col].astype("float64")
    return df


class TestEmptyInputs:
    def test_empty_chain_returns_empty_with_schema(self):
        out = attribute_pnl(
            pd.DataFrame(),
            _make_positions([{"timestamp": 1, "strike": 100, "side": "C", "position": 1}]),
            _make_greeks([{"timestamp": 1, "strike": 100, "side": "C", "delta": 0.5, "gamma": 0.0, "theta": 0.0, "vega": 0.0}]),
        )
        assert out.empty
        assert list(out.columns) == PNL_ATTRIBUTION_COLUMNS

    def test_empty_positions_returns_empty_with_schema(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100, "side": "C", "mid": 4.0, "iv": 0.2},
        ])
        out = attribute_pnl(
            chain,
            pd.DataFrame(),
            _make_greeks([{"timestamp": 1, "strike": 100, "side": "C", "delta": 0.5, "gamma": 0.0, "theta": 0.0, "vega": 0.0}]),
        )
        assert out.empty
        assert list(out.columns) == PNL_ATTRIBUTION_COLUMNS

    def test_empty_greeks_returns_empty_with_schema(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100, "side": "C", "mid": 4.0, "iv": 0.2},
        ])
        out = attribute_pnl(
            chain,
            _make_positions([{"timestamp": 1, "strike": 100, "side": "C", "position": 1}]),
            pd.DataFrame(),
        )
        assert out.empty
        assert list(out.columns) == PNL_ATTRIBUTION_COLUMNS


class TestSingleTimestamp:
    def test_single_timestamp_returns_empty(self):
        """With only one timestamp there are no transitions."""
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100, "side": "C", "mid": 4.0, "iv": 0.2},
        ])
        positions = _make_positions([
            {"timestamp": 1, "strike": 100, "side": "C", "position": 1},
        ])
        greeks = _make_greeks([
            {"timestamp": 1, "strike": 100, "side": "C", "delta": 0.5, "gamma": 0.0, "theta": 0.0, "vega": 0.0},
        ])
        out = attribute_pnl(chain, positions, greeks)
        assert out.empty
        assert list(out.columns) == PNL_ATTRIBUTION_COLUMNS


class TestDeltaOnlyPnl:
    def test_delta_only_decomposition(self):
        """Only delta contributes; model_pnl should equal actual_pnl."""
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100, "side": "C", "mid": 4.0, "iv": 0.2},
            {"timestamp": 2, "underlying_mid": 101.0, "strike": 100, "side": "C", "mid": 4.5, "iv": 0.2},
        ])
        positions = _make_positions([
            {"timestamp": 1, "strike": 100, "side": "C", "position": 1},
            {"timestamp": 2, "strike": 100, "side": "C", "position": 1},
        ])
        greeks = _make_greeks([
            {"timestamp": 1, "strike": 100, "side": "C", "delta": 0.5, "gamma": 0.0, "theta": 0.0, "vega": 0.0},
            {"timestamp": 2, "strike": 100, "side": "C", "delta": 0.5, "gamma": 0.0, "theta": 0.0, "vega": 0.0},
        ])
        out = attribute_pnl(chain, positions, greeks)

        assert len(out) == 1
        row = out.iloc[0]
        assert row["timestamp"] == 2
        assert row["delta_pnl"] == pytest.approx(0.5)   # 0.5 * (101 - 100)
        assert row["gamma_pnl"] == pytest.approx(0.0)
        assert row["theta_pnl"] == pytest.approx(0.0)
        assert row["vega_pnl"] == pytest.approx(0.0)
        assert row["model_pnl"] == pytest.approx(0.5)
        assert row["actual_pnl"] == pytest.approx(0.5)  # 1 * (4.5 - 4.0)
        assert row["residual_pnl"] == pytest.approx(0.0)


class TestGammaOnlyPnl:
    def test_gamma_only_decomposition(self):
        """Only gamma contributes; model_pnl should equal actual_pnl."""
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100, "side": "C", "mid": 4.0, "iv": 0.2},
            {"timestamp": 2, "underlying_mid": 102.0, "strike": 100, "side": "C", "mid": 4.2, "iv": 0.2},
        ])
        positions = _make_positions([
            {"timestamp": 1, "strike": 100, "side": "C", "position": 1},
            {"timestamp": 2, "strike": 100, "side": "C", "position": 1},
        ])
        # dS = 2, gamma = 0.1  -> gamma_pnl = 0.5 * 0.1 * 4 = 0.2
        greeks = _make_greeks([
            {"timestamp": 1, "strike": 100, "side": "C", "delta": 0.0, "gamma": 0.1, "theta": 0.0, "vega": 0.0},
            {"timestamp": 2, "strike": 100, "side": "C", "delta": 0.0, "gamma": 0.1, "theta": 0.0, "vega": 0.0},
        ])
        out = attribute_pnl(chain, positions, greeks)

        assert len(out) == 1
        row = out.iloc[0]
        assert row["timestamp"] == 2
        assert row["delta_pnl"] == pytest.approx(0.0)
        assert row["gamma_pnl"] == pytest.approx(0.2)
        assert row["theta_pnl"] == pytest.approx(0.0)
        assert row["vega_pnl"] == pytest.approx(0.0)
        assert row["model_pnl"] == pytest.approx(0.2)
        assert row["actual_pnl"] == pytest.approx(0.2)  # 1 * (4.2 - 4.0)
        assert row["residual_pnl"] == pytest.approx(0.0)


class TestFullDecomposition:
    def test_all_greeks_contribute(self):
        """Every greek contributes and model_pnl equals sum of parts."""
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100, "side": "C", "mid": 4.0, "iv": 0.2},
            {"timestamp": 2, "underlying_mid": 101.0, "strike": 100, "side": "C", "mid": 4.6, "iv": 0.22},
        ])
        positions = _make_positions([
            {"timestamp": 1, "strike": 100, "side": "C", "position": 1},
            {"timestamp": 2, "strike": 100, "side": "C", "position": 1},
        ])
        # dS = 1, dIV = 0.02, dt = 1
        greeks = _make_greeks([
            {"timestamp": 1, "strike": 100, "side": "C", "delta": 0.5, "gamma": 0.1, "theta": -0.05, "vega": 0.3},
            {"timestamp": 2, "strike": 100, "side": "C", "delta": 0.5, "gamma": 0.1, "theta": -0.05, "vega": 0.3},
        ])
        out = attribute_pnl(chain, positions, greeks)

        assert len(out) == 1
        row = out.iloc[0]
        assert row["timestamp"] == 2
        assert row["delta_pnl"] == pytest.approx(0.5)          # 0.5 * 1
        assert row["gamma_pnl"] == pytest.approx(0.05)        # 0.5 * 0.1 * 1
        assert row["theta_pnl"] == pytest.approx(-0.05)       # -0.05 * 1
        assert row["vega_pnl"] == pytest.approx(0.006)        # 0.3 * 0.02
        assert row["model_pnl"] == pytest.approx(0.506)
        assert row["model_pnl"] == pytest.approx(
            row["delta_pnl"] + row["gamma_pnl"] + row["theta_pnl"] + row["vega_pnl"]
        )
        assert row["actual_pnl"] == pytest.approx(0.6)        # 1 * (4.6 - 4.0)
        assert row["residual_pnl"] == pytest.approx(0.094)    # 0.6 - 0.506


class TestEdgeCases:
    def test_position_zero_produces_all_zeros(self):
        """When position is zero, both actual and model P&L are zero."""
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100, "side": "C", "mid": 4.0, "iv": 0.2},
            {"timestamp": 2, "underlying_mid": 101.0, "strike": 100, "side": "C", "mid": 4.5, "iv": 0.2},
        ])
        positions = _make_positions([
            {"timestamp": 1, "strike": 100, "side": "C", "position": 0},
            {"timestamp": 2, "strike": 100, "side": "C", "position": 0},
        ])
        greeks = _make_greeks([
            {"timestamp": 1, "strike": 100, "side": "C", "delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0},
            {"timestamp": 2, "strike": 100, "side": "C", "delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0},
        ])
        out = attribute_pnl(chain, positions, greeks)

        assert len(out) == 1
        row = out.iloc[0]
        assert row["actual_pnl"] == pytest.approx(0.0)
        assert row["model_pnl"] == pytest.approx(0.0)
        assert row["residual_pnl"] == pytest.approx(0.0)

    def test_missing_iv_at_time_t_model_pnl_zero(self):
        """If iv is None at time t, model_pnl must be zero and residual = actual."""
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100, "side": "C", "mid": 4.0, "iv": None},
            {"timestamp": 2, "underlying_mid": 101.0, "strike": 100, "side": "C", "mid": 4.5, "iv": 0.2},
        ])
        positions = _make_positions([
            {"timestamp": 1, "strike": 100, "side": "C", "position": 1},
            {"timestamp": 2, "strike": 100, "side": "C", "position": 1},
        ])
        # Even if greeks are non-zero (custom greeks_df), iv_prev=None forces model=0
        greeks = _make_greeks([
            {"timestamp": 1, "strike": 100, "side": "C", "delta": 0.5, "gamma": 0.1, "theta": -0.05, "vega": 0.3},
            {"timestamp": 2, "strike": 100, "side": "C", "delta": 0.5, "gamma": 0.1, "theta": -0.05, "vega": 0.3},
        ])
        out = attribute_pnl(chain, positions, greeks)

        assert len(out) == 1
        row = out.iloc[0]
        assert row["model_pnl"] == pytest.approx(0.0)
        assert row["actual_pnl"] == pytest.approx(0.5)
        assert row["residual_pnl"] == pytest.approx(0.5)

    def test_multiple_strikes_aggregated_by_timestamp(self):
        """P&L from multiple strikes is summed by timestamp."""
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100, "side": "C", "mid": 4.0, "iv": 0.2},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 105, "side": "P", "mid": 3.0, "iv": 0.2},
            {"timestamp": 2, "underlying_mid": 101.0, "strike": 100, "side": "C", "mid": 4.5, "iv": 0.2},
            {"timestamp": 2, "underlying_mid": 101.0, "strike": 105, "side": "P", "mid": 2.5, "iv": 0.2},
        ])
        positions = _make_positions([
            {"timestamp": 1, "strike": 100, "side": "C", "position": 1},
            {"timestamp": 1, "strike": 105, "side": "P", "position": 2},
            {"timestamp": 2, "strike": 100, "side": "C", "position": 1},
            {"timestamp": 2, "strike": 105, "side": "P", "position": 2},
        ])
        greeks = _make_greeks([
            {"timestamp": 1, "strike": 100, "side": "C", "delta": 0.5, "gamma": 0.0, "theta": 0.0, "vega": 0.0},
            {"timestamp": 1, "strike": 105, "side": "P", "delta": -0.3, "gamma": 0.0, "theta": 0.0, "vega": 0.0},
            {"timestamp": 2, "strike": 100, "side": "C", "delta": 0.5, "gamma": 0.0, "theta": 0.0, "vega": 0.0},
            {"timestamp": 2, "strike": 105, "side": "P", "delta": -0.3, "gamma": 0.0, "theta": 0.0, "vega": 0.0},
        ])
        out = attribute_pnl(chain, positions, greeks)

        assert len(out) == 1
        row = out.iloc[0]
        assert row["timestamp"] == 2
        # Call: dS=1, delta=0.5  -> 0.5; Put: dS=1, delta=-0.3 -> -0.3
        assert row["delta_pnl"] == pytest.approx(0.5 + (-0.3))
        # actual: call 0.5, put 2 * (-0.5) = -1.0  -> total -0.5
        assert row["actual_pnl"] == pytest.approx(0.5 + (-1.0))
        assert row["model_pnl"] == pytest.approx(row["delta_pnl"])
        assert row["residual_pnl"] == pytest.approx(row["actual_pnl"] - row["model_pnl"])
