"""Adapters from staged portal submissions to event-study day frames.

This module reshapes a staged portal submission under
`backtests/portal/round-<N>/<id>/` into the same DataFrame shapes consumed
by the existing event detectors: a raw L1-L3-like `prices_df`, optional
`trades_df`, and a derived `book_df` wrapped in `DayFrame`.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.analyzer.events.book import build_book_df
from src.analyzer.events.types import DayFrame
from src.backtester.reconcile.portal_reader import parse_portal_log
from src.backtester.reconcile.diff_types import PortalRun


REPO_ROOT = Path(__file__).resolve().parents[3]
PORTAL_ROOT = REPO_ROOT / "backtests" / "portal"


@dataclass(frozen=True)
class PortalDayBundle:
    round_num: int
    day: int
    symbol: str
    submission_id: str
    log_path: Path
    run: PortalRun
    prices_df: pd.DataFrame
    trades_df: pd.DataFrame
    book_df: pd.DataFrame

    @property
    def day_frame(self) -> DayFrame:
        return DayFrame(
            round=self.round_num,
            day=self.day,
            symbol=self.symbol,
            prices_df=self.prices_df,
            trades_df=self.trades_df,
            book_df=self.book_df,
        )


def _submission_dir(submission_id: str | int, round_num: int) -> Path:
    sub = str(submission_id)
    out = PORTAL_ROOT / f"round-{round_num}" / sub
    if not out.is_dir():
        raise FileNotFoundError(f"portal submission not found: {out}")
    return out


def _log_path(submission_dir: Path) -> Path:
    candidates = sorted(submission_dir.glob("*.log"))
    if not candidates:
        raise FileNotFoundError(f"portal log missing under {submission_dir}")
    return candidates[0]


def _day_by_timestamp(log_path: Path) -> dict[int, int]:
    with open(log_path) as f:
        env = json.load(f)
    csv_text = env.get("activitiesLog", "") or ""
    if not csv_text:
        return {}

    out: dict[int, int] = {}
    reader = csv.DictReader(io.StringIO(csv_text), delimiter=";")
    for row in reader:
        try:
            ts = int(row["timestamp"])
            day = int(row["day"])
        except (KeyError, TypeError, ValueError):
            continue
        out[ts] = day
    return out


def _available_days(day_by_ts: dict[int, int], run: PortalRun) -> list[int]:
    days = sorted(set(day_by_ts.values()))
    return days if days else [run.day]


def _levels_for_symbol(run: PortalRun, symbol: str, target_day: int, day_by_ts: dict[int, int]) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []

    for tick in run.ticks:
        if day_by_ts.get(tick.timestamp, run.day) != target_day:
            continue
        depth = tick.book.get(symbol)
        if depth is None:
            continue

        bids = sorted(depth.buy_orders.items(), key=lambda kv: -kv[0])[:3]
        asks = sorted(depth.sell_orders.items(), key=lambda kv: kv[0])[:3]

        row: dict[str, float | int | str] = {
            "timestamp": int(tick.timestamp),
            "day": int(target_day),
            "product": symbol,
            "mid_price": float(tick.gt_mid.get(symbol, np.nan)),
            "profit_and_loss": float(tick.gt_pnl.get(symbol, np.nan)),
        }
        for level in range(1, 4):
            if level <= len(bids):
                bid_px, bid_qty = bids[level - 1]
                row[f"bid_price_{level}"] = int(bid_px)
                row[f"bid_volume_{level}"] = int(bid_qty)
            else:
                row[f"bid_price_{level}"] = np.nan
                row[f"bid_volume_{level}"] = 0

            if level <= len(asks):
                ask_px, ask_qty = asks[level - 1]
                row[f"ask_price_{level}"] = int(ask_px)
                row[f"ask_volume_{level}"] = int(abs(ask_qty))
            else:
                row[f"ask_price_{level}"] = np.nan
                row[f"ask_volume_{level}"] = 0

        if not np.isfinite(float(row["mid_price"])):
            bid_1 = row["bid_price_1"]
            ask_1 = row["ask_price_1"]
            if pd.notna(bid_1) and pd.notna(ask_1):
                row["mid_price"] = (float(bid_1) + float(ask_1)) / 2.0
        rows.append(row)

    if not rows:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "day",
                "product",
                "mid_price",
                "profit_and_loss",
                "bid_price_1",
                "bid_volume_1",
                "bid_price_2",
                "bid_volume_2",
                "bid_price_3",
                "bid_volume_3",
                "ask_price_1",
                "ask_volume_1",
                "ask_price_2",
                "ask_volume_2",
                "ask_price_3",
                "ask_volume_3",
            ]
        )
    return pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)


def _trades_for_symbol(run: PortalRun, symbol: str, target_day: int, day_by_ts: dict[int, int]) -> pd.DataFrame:
    rows: list[dict[str, int | float | str]] = []
    for tick in run.ticks:
        if day_by_ts.get(tick.timestamp, run.day) != target_day:
            continue
        for trade in tick.market_trades.get(symbol, []):
            rows.append(
                {
                    "timestamp": int(trade.timestamp),
                    "symbol": symbol,
                    "price": float(trade.price),
                    "quantity": int(trade.quantity),
                    "buyer": trade.buyer,
                    "seller": trade.seller,
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=["timestamp", "symbol", "price", "quantity", "buyer", "seller"]
        )
    return pd.DataFrame(rows).sort_values(["timestamp", "price", "quantity"]).reset_index(drop=True)


def load_portal_day_bundle(
    submission_id: str | int,
    round_num: int,
    symbol: str,
    day: int | None = None,
) -> PortalDayBundle:
    submission_dir = _submission_dir(submission_id, round_num)
    log_path = _log_path(submission_dir)
    run = parse_portal_log(log_path)
    day_by_ts = _day_by_timestamp(log_path)
    available_days = _available_days(day_by_ts, run)
    target_day = available_days[-1] if day is None else day

    prices_df = _levels_for_symbol(run, symbol, target_day, day_by_ts)
    if prices_df.empty:
        raise ValueError(
            f"no price rows for symbol={symbol} day={target_day} in submission {submission_id}; "
            f"available days={available_days}"
        )
    trades_df = _trades_for_symbol(run, symbol, target_day, day_by_ts)
    book_df = build_book_df(prices_df)

    return PortalDayBundle(
        round_num=round_num,
        day=target_day,
        symbol=symbol,
        submission_id=str(submission_id),
        log_path=log_path,
        run=run,
        prices_df=prices_df,
        trades_df=trades_df,
        book_df=book_df,
    )