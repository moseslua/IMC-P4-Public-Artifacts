"""Tests for options artifact generation from backtest run outputs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.analyzer.options_pricer import bs_call, bs_put
from src.options.artifacts import (
    build_options_artifacts,
    infer_option_specs,
    parse_option_product,
    parse_option_spec_arg,
)
from src.options.r3 import R3_UNDERLYING_PRODUCT, r3_tte_for_day
from src.options.r4 import R4_UNDERLYING_PRODUCT, r4_tte_for_day


def _write_synthetic_options_run(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    events = []
    trades = []
    fills = []
    tte = 0.25
    for ts, underlying in [(0, 100.0), (100, 101.0)]:
        rows.extend(
            [
                _book_row(ts, "UNDER", "bid", underlying - 0.5, 100),
                _book_row(ts, "UNDER", "ask", underlying + 0.5, 100),
            ]
        )
        events.append(
            {
                "timestamp": ts,
                "product": "UNDER",
                "position": 0,
                "pnl": 0.0,
                "cash": 0.0,
                "mid_price": underlying,
            }
        )
        for strike in (90, 100, 110):
            for side in ("C", "P"):
                if side == "C":
                    mid, _ = bs_call(underlying, strike, tte, 0.2)
                    product = f"CALL_{strike}"
                else:
                    mid, _ = bs_put(underlying, strike, tte, 0.2)
                    product = f"PUT_{strike}"
                rows.extend(
                    [
                        _book_row(ts, product, "bid", max(mid - 0.05, 0.01), 30),
                        _book_row(ts, product, "ask", mid + 0.05, 25),
                    ]
                )
                events.append(
                    {
                        "timestamp": ts,
                        "product": product,
                        "position": 1 if ts == 100 and strike == 100 else 0,
                        "pnl": 0.0,
                        "cash": 0.0,
                        "mid_price": mid,
                    }
                )

    trades.append(
        {
            "timestamp": 100,
            "symbol": "CALL_100",
            "buyer": "BOT",
            "seller": "",
            "price": 5,
            "quantity": 3,
        }
    )
    fills.append(
        {
            "timestamp": 100,
            "symbol": "CALL_100",
            "price": 5,
            "quantity": 2,
            "side": "BUY",
            "fill_source": "depth",
        }
    )

    pd.DataFrame(rows).to_parquet(run_dir / "orderbook.parquet", index=False)
    pd.DataFrame(events).to_parquet(run_dir / "events.parquet", index=False)
    pd.DataFrame(trades).to_parquet(run_dir / "market_trades.parquet", index=False)
    (run_dir / "fills.json").write_text(json.dumps(fills))
    (run_dir / "meta.json").write_text("{}")


def _book_row(
    timestamp: int,
    product: str,
    side: str,
    price: float,
    volume: int,
) -> dict:
    return {
        "timestamp": timestamp,
        "product": product,
        "side": side,
        "level": 0,
        "price": price,
        "volume": volume,
    }


def test_parse_option_product_generic_names() -> None:
    spec = parse_option_product(
        "VOLCANIC_CALL_100",
        underlying_product="VOLCANIC",
        tte=0.25,
    )
    assert spec is not None
    assert spec.strike == 100
    assert spec.side == "C"

    inferred = infer_option_specs(
        ["UNDER", "CALL_90", "PUT_90", "NO_STRIKE"],
        underlying_product="UNDER",
        tte=0.5,
    )
    assert [(spec.product, spec.strike, spec.side) for spec in inferred] == [
        ("CALL_90", 90, "C"),
        ("PUT_90", 90, "P"),
    ]


def test_parse_explicit_option_spec_arg() -> None:
    spec = parse_option_spec_arg(
        "X:123:P:0.1:UNDER:50",
        default_underlying="DEFAULT",
        default_tte=0.25,
    )
    assert spec.product == "X"
    assert spec.strike == 123
    assert spec.side == "P"
    assert spec.tte == 0.1
    assert spec.underlying_product == "UNDER"
    assert spec.position_limit == 50


def test_r3_vev_products_infer_as_call_vouchers() -> None:
    spec = parse_option_product(
        "VEV_5200",
        underlying_product=R3_UNDERLYING_PRODUCT,
        tte=r3_tte_for_day(1),
        default_side="C",
        position_limit=300,
    )

    assert spec is not None
    assert spec.product == "VEV_5200"
    assert spec.strike == 5200
    assert spec.side == "C"
    assert spec.tte == 7 / 250
    assert spec.position_limit == 300


def test_r3_products_have_default_backtester_limits() -> None:
    from src.backtester.engine import DEFAULT_LIMITS

    assert DEFAULT_LIMITS[R3_UNDERLYING_PRODUCT] == 200
    assert DEFAULT_LIMITS["VEV_5200"] == 300
    assert DEFAULT_LIMITS["HYDROGEL_PACK"] == 200


def test_build_options_artifacts_from_run_dir(tmp_path: Path) -> None:
    _write_synthetic_options_run(tmp_path)

    result = build_options_artifacts(
        tmp_path,
        underlying_product="UNDER",
        tte=0.25,
    )

    assert result.rows == 12
    assert set(result.option_products) == {
        "CALL_90",
        "CALL_100",
        "CALL_110",
        "PUT_90",
        "PUT_100",
        "PUT_110",
    }
    for path in result.paths.values():
        assert path.exists()

    snapshot = pd.read_parquet(tmp_path / "options_snapshot.parquet")
    assert len(snapshot) == 12
    assert {"iv", "moneyness", "smile_residual", "theo_residual"} <= set(
        snapshot.columns
    )
    call_trade = snapshot[
        (snapshot["timestamp"] == 100)
        & (snapshot["strike"] == 100)
        & (snapshot["side"] == "C")
    ].iloc[0]
    assert call_trade["last_trade_qty"] == 3

    greeks = pd.read_parquet(tmp_path / "portfolio_greeks.parquet")
    assert len(greeks) == 12
    assert greeks["position"].sum() == 2

    forward = pd.read_parquet(tmp_path / "forward_curve.parquet")
    assert forward["n_strikes_used"].tolist() == [3, 3]

    meta = json.loads((tmp_path / "options_artifact_meta.json").read_text())
    assert meta["rows"] == 12


def test_cli_options_build(tmp_path: Path) -> None:
    _write_synthetic_options_run(tmp_path)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.cli",
            "options-build",
            str(tmp_path),
            "--underlying",
            "UNDER",
            "--tte",
            "0.25",
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "Options artifacts built" in result.stdout
    assert (tmp_path / "options_snapshot.parquet").exists()


def test_cli_options_build_infers_r3_metadata(tmp_path: Path) -> None:
    run_dir = tmp_path / "r3_run"
    _write_r3_options_run(run_dir)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.cli",
            "options-build",
            str(run_dir),
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "Options artifacts built" in result.stdout
    snapshot = pd.read_parquet(run_dir / "options_snapshot.parquet")
    assert set(snapshot["side"]) == {"C"}
    assert set(snapshot["strike"]) == {5000, 5200, 5400}
    assert snapshot["tte"].unique().tolist() == [7 / 250]


def test_cli_options_build_infers_r4_deep_itm_metadata(tmp_path: Path) -> None:
    run_dir = tmp_path / "r4_run"
    _write_r4_options_run(run_dir)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.cli",
            "options-build",
            str(run_dir),
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    snapshot = pd.read_parquet(run_dir / "options_snapshot.parquet")
    assert set(snapshot["side"]) == {"C"}
    assert set(snapshot["strike"]) == {4000, 4500}
    assert snapshot["tte"].unique().tolist() == [r4_tte_for_day(1)]


def _write_r3_options_run(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    events = []
    tte = 7 / 250
    timestamp = 0
    underlying = 5250.0
    rows.extend(
        [
            _book_row(timestamp, R3_UNDERLYING_PRODUCT, "bid", 5249, 100),
            _book_row(timestamp, R3_UNDERLYING_PRODUCT, "ask", 5251, 100),
        ]
    )
    events.append(
        {
            "timestamp": timestamp,
            "product": R3_UNDERLYING_PRODUCT,
            "position": 0,
            "pnl": 0.0,
            "cash": 0.0,
            "mid_price": underlying,
        }
    )
    for strike in (5000, 5200, 5400):
        mid, _ = bs_call(underlying, strike, tte, 0.2)
        product = f"VEV_{strike}"
        rows.extend(
            [
                _book_row(timestamp, product, "bid", max(mid - 0.05, 0.01), 30),
                _book_row(timestamp, product, "ask", mid + 0.05, 25),
            ]
        )
        events.append(
            {
                "timestamp": timestamp,
                "product": product,
                "position": 0,
                "pnl": 0.0,
                "cash": 0.0,
                "mid_price": mid,
            }
        )

    pd.DataFrame(rows).to_parquet(run_dir / "orderbook.parquet", index=False)
    pd.DataFrame(events).to_parquet(run_dir / "events.parquet", index=False)
    (run_dir / "fills.json").write_text("[]")
    (run_dir / "meta.json").write_text(json.dumps({"round": 3, "day": 1}))


def _write_r4_options_run(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    events = []
    tte = r4_tte_for_day(1)
    timestamp = 0
    underlying = 5250.0
    rows.extend(
        [
            _book_row(timestamp, R4_UNDERLYING_PRODUCT, "bid", 5249, 100),
            _book_row(timestamp, R4_UNDERLYING_PRODUCT, "ask", 5251, 100),
        ]
    )
    events.append(
        {
            "timestamp": timestamp,
            "product": R4_UNDERLYING_PRODUCT,
            "position": 0,
            "pnl": 0.0,
            "cash": 0.0,
            "mid_price": underlying,
        }
    )
    for strike in (4000, 4500):
        mid, _ = bs_call(underlying, strike, tte, 0.2)
        product = f"VEV_{strike}"
        rows.extend(
            [
                _book_row(timestamp, product, "bid", max(mid - 0.05, 0.01), 30),
                _book_row(timestamp, product, "ask", mid + 0.05, 25),
            ]
        )
        events.append(
            {
                "timestamp": timestamp,
                "product": product,
                "position": 0,
                "pnl": 0.0,
                "cash": 0.0,
                "mid_price": mid,
            }
        )

    pd.DataFrame(rows).to_parquet(run_dir / "orderbook.parquet", index=False)
    pd.DataFrame(events).to_parquet(run_dir / "events.parquet", index=False)
    (run_dir / "fills.json").write_text("[]")
    (run_dir / "meta.json").write_text(json.dumps({"round": 4, "day": 1}))
