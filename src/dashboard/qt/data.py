"""RunData loader — multi-source adapter for the Qt dashboard.

Supports three input shapes, dispatched by `load()`:

1. **Local run dir** — `backtests/local/<variant>/<ts>/` containing
   `meta.json`, `events.parquet`, `fills.json`, and optional
   `orderbook.parquet` / `market_trades.parquet` / `backtest.log`.
   Full fidelity: our fills, per-tick order book, log.

2. **Portal log** — a single `<id>.log` or `<id>.json` file produced
   by the IMC portal. JSON envelope with:
       - `activitiesLog`  — CSV matching raw-data prices format
       - `tradeHistory`   — list of market-trade dicts; own trades
                            carry buyer/seller == "SUBMISSION"
       - `logs`           — list of {timestamp, sandboxLog, lambdaLog}

3. **Raw data CSV(s)** — `data/raw/round-X/prices_*.csv` (with an
   optional sibling `trades_*.csv`). No own trades. Accepts either a
   single `prices_*.csv` file or a directory of them.

All three paths produce the same `RunData` shape so every panel works
unmodified. Panels already degrade when `events_df` is missing `pnl`
or `position` columns (see `PnLPanel` / `PositionPanel`).

Governed by `event-log-orderbook-capture` + `dashboard-frankfurt` specs.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path

import pandas as pd

from src.backtester.engine import DEFAULT_LIMITS
from src.dashboard.figures_v2 import classify_participation
from src.persistence import load_run, load_run_detail

_LOG_TS_RE = re.compile(r"^\[(\d+)\]")
_RAW_PRICES_RE = re.compile(r"prices_round_(-?\d+)_day_(-?\d+)\.csv$", re.IGNORECASE)


@dataclass
class RunData:
    """Everything the Qt dashboard needs for one run."""
    run_dir: Path
    events_df: pd.DataFrame
    fills: list[dict]
    meta: dict
    orderbook_df: pd.DataFrame
    market_trades_df: pd.DataFrame
    trades_df: pd.DataFrame           # unified own + bot trades with trader_type
    log_lines: list[tuple[int, str]]  # (timestamp, raw_line) sorted by timestamp
    products: list[str] = field(default_factory=list)
    log_entries: list[dict] = field(default_factory=list)

    @property
    def has_orderbook(self) -> bool:
        return not self.orderbook_df.empty

    def wall_mid_for(self, product: str) -> pd.Series:
        """Return wall_mid Series indexed by timestamp for `product`."""
        if "wall_mid" not in self.events_df.columns:
            return pd.Series(dtype=float)
        mask = self.events_df["product"] == product
        sub = self.events_df.loc[mask, ["timestamp", "wall_mid"]]
        return sub.set_index("timestamp")["wall_mid"]

    def timestamps_for(self, product: str, side: str, level: int) -> pd.DataFrame:
        """Return (timestamp, price, volume) rows for one book level."""
        mask = (
            (self.orderbook_df["product"] == product)
            & (self.orderbook_df["side"] == side)
            & (self.orderbook_df["level"] == level)
        )
        return self.orderbook_df.loc[
            mask, ["timestamp", "price", "volume"]
        ].sort_values("timestamp")


def position_limits_from_meta(meta: dict, products: list[str] | None = None) -> dict[str, int]:
    """Resolve product limits from run metadata, falling back to backtester defaults."""
    limits = dict(DEFAULT_LIMITS)
    candidates = [meta.get("position_limits")]
    backtest_config = meta.get("backtest_config")
    if isinstance(backtest_config, dict):
        candidates.append(backtest_config.get("position_limits"))

    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        for product, limit in candidate.items():
            try:
                limits[str(product)] = int(limit)
            except (TypeError, ValueError):
                continue

    if products is None:
        return limits
    wanted = set(products)
    return {product: limit for product, limit in limits.items() if product in wanted}


# ---------------------------------------------------------------------------
# Public entry point — dispatch on path shape/content.
# ---------------------------------------------------------------------------

def load(path: str | Path) -> RunData:
    """Detect input kind and route to the matching loader.

    Detection rules (first match wins):
    - Directory containing `meta.json`              → local run
    - Directory containing any `prices_round_*.csv` → raw-data dir
    - File `prices_round_*_day_*.csv`               → raw-data csv
    - File with a JSON-object head (`{...`)         → portal log
    - Anything else                                 → ValueError
    """
    p = Path(path)
    if p.is_dir():
        if (p / "meta.json").exists():
            return _load_local_run(p)
        raw_files = list(p.glob("prices_round_*_day_*.csv"))
        if raw_files:
            return _load_raw_data_dir(p, raw_files)
        raise ValueError(
            f"Directory {p} has no meta.json and no prices_*.csv files"
        )
    if p.is_file():
        if _RAW_PRICES_RE.search(p.name):
            return _load_raw_data_csv(p)
        try:
            head = p.read_text(errors="replace").lstrip()[:1]
        except OSError as exc:
            raise ValueError(f"Cannot read {p}: {exc}") from exc
        if head == "{":
            return _load_portal_log(p)
        raise ValueError(
            f"File {p} is neither a portal JSON log nor a raw prices CSV"
        )
    raise FileNotFoundError(f"No such path: {p}")


# ---------------------------------------------------------------------------
# Loader #1: local backtest run dir (original behaviour).
# ---------------------------------------------------------------------------

def _load_local_run(run_dir: Path) -> RunData:
    events_df, fills, meta = load_run(run_dir)
    orderbook_df, market_trades_df = load_run_detail(run_dir)
    trades_df = _build_trades_df(fills, market_trades_df, events_df)
    log_lines = _parse_log_file(run_dir / "backtest.log")
    log_entries = parse_imc_log_entries(run_dir)
    products = sorted(events_df["product"].unique()) if "product" in events_df.columns else []
    return RunData(
        run_dir=run_dir,
        events_df=events_df,
        fills=fills,
        meta=meta,
        orderbook_df=orderbook_df,
        market_trades_df=market_trades_df,
        trades_df=trades_df,
        log_lines=log_lines,
        products=products,
        log_entries=log_entries,
    )


# ---------------------------------------------------------------------------
# Loader #2: portal JSON log.
# ---------------------------------------------------------------------------

def _load_portal_log(log_path: Path) -> RunData:
    """Parse an IMC portal submission log into RunData."""
    data = json.loads(log_path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Portal log {log_path} is not a JSON object")

    activities_csv = data.get("activitiesLog") or ""
    trade_history = data.get("tradeHistory") or []
    logs = data.get("logs") or []

    events_df, orderbook_df = _parse_activities_csv(activities_csv)
    market_trades_df, fills = _split_portal_trade_history(trade_history)

    if fills and not events_df.empty:
        events_df = _attach_position(events_df, fills)

    trades_df = _build_trades_df(fills, market_trades_df, events_df)
    log_lines = _parse_portal_log_entries(logs)

    products = sorted(events_df["product"].unique()) if "product" in events_df.columns else []
    meta = {
        "source": "portal_log",
        "submission_id": data.get("submissionId"),
        "strategy_name": f"portal:{log_path.stem}",
        "capture_detail": True,
        "round": data.get("round"),
        "day": data.get("day"),
    }
    return RunData(
        run_dir=log_path.parent,
        events_df=events_df,
        fills=fills,
        meta=meta,
        orderbook_df=orderbook_df,
        market_trades_df=market_trades_df,
        trades_df=trades_df,
        log_lines=log_lines,
        products=products,
    )


def _split_portal_trade_history(
    trade_history: list[dict],
) -> tuple[pd.DataFrame, list[dict]]:
    """Split portal `tradeHistory` into (market_trades_df, own_fills).

    A row is an own fill iff buyer OR seller == "SUBMISSION". Side is
    BUY when we were the buyer, SELL when we were the seller. The
    portal doesn't tell us whether we aggressed or got intercepted, so
    `fill_source` defaults to "market_trade" (→ our_maker).
    """
    mt_rows: list[dict] = []
    fills: list[dict] = []
    for tr in trade_history:
        ts = int(tr["timestamp"])
        symbol = str(tr["symbol"])
        price = float(tr["price"])
        qty = int(abs(int(tr["quantity"])))
        buyer = str(tr.get("buyer") or "")
        seller = str(tr.get("seller") or "")
        if buyer == "SUBMISSION" or seller == "SUBMISSION":
            side = "BUY" if buyer == "SUBMISSION" else "SELL"
            signed_qty = qty if side == "BUY" else -qty
            fills.append({
                "timestamp": ts,
                "symbol": symbol,
                "price": price,
                "quantity": signed_qty,
                "side": side,
                "fill_source": "market_trade",
            })
        else:
            mt_rows.append({
                "timestamp": ts, "symbol": symbol,
                "buyer": buyer, "seller": seller,
                "price": price, "quantity": qty,
            })
    mt_cols = ["timestamp", "symbol", "buyer", "seller", "price", "quantity"]
    mt_df = pd.DataFrame(mt_rows, columns=mt_cols)
    return mt_df, fills


def _parse_portal_log_entries(logs: list[dict]) -> list[tuple[int, str]]:
    """Flatten logs[*].sandboxLog + lambdaLog into timestamped lines."""
    out: list[tuple[int, str]] = []
    for entry in logs:
        ts = int(entry.get("timestamp", 0))
        for field_name in ("sandboxLog", "lambdaLog"):
            text = entry.get(field_name) or ""
            if not text:
                continue
            for line in text.splitlines():
                m = _LOG_TS_RE.match(line)
                line_ts = int(m.group(1)) if m else ts
                out.append((line_ts, line))
    out.sort(key=lambda row: row[0])
    return out


# ---------------------------------------------------------------------------
# Loader #3: raw data CSVs (prices + optional trades).
# ---------------------------------------------------------------------------

def _load_raw_data_csv(prices_csv: Path) -> RunData:
    trades_csv = prices_csv.with_name(
        prices_csv.name.replace("prices_", "trades_", 1)
    )
    trades = [trades_csv] if trades_csv.exists() else []
    return _load_raw_pair(prices_csv.parent, [prices_csv], trades)


def _load_raw_data_dir(raw_dir: Path, prices_files: list[Path]) -> RunData:
    trades_files = [
        f.with_name(f.name.replace("prices_", "trades_", 1))
        for f in prices_files
    ]
    trades_files = [f for f in trades_files if f.exists()]
    return _load_raw_pair(raw_dir, sorted(prices_files), trades_files)


def _load_raw_pair(
    root: Path, prices_files: list[Path], trades_files: list[Path],
) -> RunData:
    """Build RunData from paired prices/trades files.

    Pairs are matched by filename day-number so each (prices_*, trades_*)
    set shares a consistent per-day timestamp offset. Without the pairing
    the trades CSV (which has NO `day` column) would be concatenated raw,
    leaving later-day trades stuck in day-0's timestamp range and thus
    missing wall_mid lookups + mismatched on the plot axis.
    """
    if not prices_files:
        return _empty_raw_run(root, 0, 0)

    # Group prices files by day; find matching trades file via day suffix.
    trades_by_day: dict[int, Path] = {}
    for tf in trades_files:
        m = re.search(r"_day_(-?\d+)\.csv$", tf.name, re.IGNORECASE)
        if m:
            trades_by_day[int(m.group(1))] = tf

    # First pass: collect per-day prices + day numbers to anchor the offset.
    day_prices: list[tuple[int, pd.DataFrame, Path | None]] = []
    for pf in prices_files:
        df = pd.read_csv(pf, sep=";")
        day = int(df["day"].iloc[0]) if "day" in df.columns and not df.empty else 0
        day_prices.append((day, df, trades_by_day.get(day)))

    # Anchor offset on the min day present across prices so the axis
    # starts at 0 even if day numbering is negative (round-2 ships
    # day=-1,0,1; we want -1 → 0, 0 → 1_000_000, 1 → 2_000_000).
    day_min = min(d for d, _, _ in day_prices)

    prices_frames: list[pd.DataFrame] = []
    trades_frames: list[pd.DataFrame] = []
    for day, pdf, tf in day_prices:
        offset = (day - day_min) * 1_000_000
        pdf = pdf.copy()
        pdf["_ts_shifted"] = pdf["timestamp"].astype(int) + offset
        prices_frames.append(pdf)
        if tf is not None:
            tdf = pd.read_csv(tf, sep=";")
            if not tdf.empty:
                tdf = tdf.copy()
                tdf["_ts_shifted"] = tdf["timestamp"].astype(int) + offset
                trades_frames.append(tdf)

    prices_all = pd.concat(prices_frames, ignore_index=True)
    trades_all = (
        pd.concat(trades_frames, ignore_index=True)
        if trades_frames else pd.DataFrame()
    )

    events_df, orderbook_df = _prices_to_events_and_book(
        prices_all, ts_col="_ts_shifted",
    )
    market_trades_df = _raw_trades_to_market_trades(
        trades_all, ts_col="_ts_shifted",
    )

    fills: list[dict] = []  # raw data has no own trades
    trades_df = _build_trades_df(fills, market_trades_df, events_df)
    # Re-tag bot trades: in raw mode there are no own-trade markers to
    # collide with, so we render bots as triangles (qty-sized) rather
    # than squares. Red/green edge still encodes aggressor direction.
    if not trades_df.empty and "trader_type" in trades_df.columns:
        trades_df["trader_type"] = trades_df["trader_type"].replace({
            "bot_bot_buy": "raw_bot_buy",
            "bot_bot_sell": "raw_bot_sell",
        })

    products = sorted(events_df["product"].unique()) if "product" in events_df.columns else []
    meta = {
        "source": "raw_data",
        "strategy_name": f"raw:{root.name}",
        "capture_detail": True,
        "num_prices_files": len(prices_files),
        "num_trades_files": len(trades_files),
    }
    return RunData(
        run_dir=root,
        events_df=events_df,
        fills=fills,
        meta=meta,
        orderbook_df=orderbook_df,
        market_trades_df=market_trades_df,
        trades_df=trades_df,
        log_lines=[],
        products=products,
    )


def _empty_raw_run(root: Path, np_prices: int, np_trades: int) -> RunData:
    return RunData(
        run_dir=root,
        events_df=pd.DataFrame(),
        fills=[],
        meta={"source": "raw_data", "strategy_name": f"raw:{root.name}"},
        orderbook_df=pd.DataFrame(),
        market_trades_df=pd.DataFrame(),
        trades_df=pd.DataFrame(),
        log_lines=[],
        products=[],
    )


# ---------------------------------------------------------------------------
# Shared: prices CSV frame → (events_df, orderbook_df).
# Both portal activitiesLog and raw prices CSVs share this schema:
#   day;timestamp;product;bid_price_{1..3};bid_volume_{1..3};
#     ask_price_{1..3};ask_volume_{1..3};mid_price;profit_and_loss
# ---------------------------------------------------------------------------

def _parse_activities_csv(csv_text: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not csv_text.strip():
        return pd.DataFrame(), pd.DataFrame()
    df = pd.read_csv(StringIO(csv_text), sep=";")
    return _prices_to_events_and_book(df)


def _prices_to_events_and_book(
    prices: pd.DataFrame,
    ts_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Long-form prices frame → (events_df, orderbook_df).

    When `ts_col` is given, use that column as the authoritative timestamp
    (already day-shifted by the caller). Otherwise fall back to the
    `day` + `timestamp` columns and compute the offset internally.
    """
    if prices.empty:
        return pd.DataFrame(), pd.DataFrame()

    if ts_col is not None and ts_col in prices.columns:
        ts_series = prices[ts_col].astype(int)
    elif "day" in prices.columns:
        day_min = int(prices["day"].min())
        day_offset = (prices["day"].astype(int) - day_min) * 1_000_000
        ts_series = prices["timestamp"].astype(int) + day_offset.astype(int)
    else:
        ts_series = prices["timestamp"].astype(int)
    ts_by_idx = ts_series.to_dict()

    ob_rows: list[dict] = []
    evt_rows: list[dict] = []
    for idx, row in prices.iterrows():
        t = int(ts_by_idx[idx])
        product = str(row["product"])
        for lvl in (1, 2, 3):
            bp = row.get(f"bid_price_{lvl}")
            bv = row.get(f"bid_volume_{lvl}")
            if pd.notna(bp) and pd.notna(bv):
                ob_rows.append({
                    "timestamp": t, "product": product, "side": "bid",
                    "level": lvl - 1, "price": float(bp), "volume": int(bv),
                })
            ap = row.get(f"ask_price_{lvl}")
            av = row.get(f"ask_volume_{lvl}")
            if pd.notna(ap) and pd.notna(av):
                ob_rows.append({
                    "timestamp": t, "product": product, "side": "ask",
                    "level": lvl - 1, "price": float(ap), "volume": int(av),
                })
        wm = _row_wall_mid(row)
        mid = row.get("mid_price")
        pnl = row.get("profit_and_loss")
        evt_rows.append({
            "timestamp": t,
            "product": product,
            "mid_price": float(mid) if pd.notna(mid) else float("nan"),
            "wall_mid": float(wm) if wm is not None else float("nan"),
            "pnl": float(pnl) if pd.notna(pnl) else float("nan"),
        })

    orderbook_df = pd.DataFrame(
        ob_rows,
        columns=["timestamp", "product", "side", "level", "price", "volume"],
    )
    events_df = pd.DataFrame(evt_rows)
    return events_df, orderbook_df


def _row_wall_mid(row: pd.Series, min_qty: int = 10) -> float | None:
    """Wall-mid from a flat prices row: max-qty level ≥ min_qty each side."""
    bids: list[tuple[float, int]] = []
    asks: list[tuple[float, int]] = []
    for lvl in (1, 2, 3):
        bp, bv = row.get(f"bid_price_{lvl}"), row.get(f"bid_volume_{lvl}")
        if pd.notna(bp) and pd.notna(bv) and int(bv) >= min_qty:
            bids.append((float(bp), int(bv)))
        ap, av = row.get(f"ask_price_{lvl}"), row.get(f"ask_volume_{lvl}")
        if pd.notna(ap) and pd.notna(av) and int(av) >= min_qty:
            asks.append((float(ap), int(av)))
    if not bids or not asks:
        return None
    bid_wall = max(bids, key=lambda kv: kv[1])[0]
    ask_wall = max(asks, key=lambda kv: kv[1])[0]
    return (bid_wall + ask_wall) / 2.0


def _raw_trades_to_market_trades(
    trades: pd.DataFrame, ts_col: str | None = None,
) -> pd.DataFrame:
    """Normalize a raw trades_*.csv frame to our market_trades schema.

    `ts_col` overrides the default `timestamp` column — used by the
    multi-day raw loader to pass an already day-shifted axis.
    """
    mt_cols = ["timestamp", "symbol", "buyer", "seller", "price", "quantity"]
    if trades.empty:
        return pd.DataFrame(columns=mt_cols)
    ts = trades[ts_col] if (ts_col and ts_col in trades.columns) else trades["timestamp"]
    out = pd.DataFrame({
        "timestamp": ts.astype(int),
        "symbol": trades["symbol"].astype(str),
        "buyer": trades.get("buyer", pd.Series("", index=trades.index)).fillna("").astype(str),
        "seller": trades.get("seller", pd.Series("", index=trades.index)).fillna("").astype(str),
        "price": trades["price"].astype(float),
        "quantity": trades["quantity"].astype(int),
    })
    return out[mt_cols]


def _attach_position(events_df: pd.DataFrame, fills: list[dict]) -> pd.DataFrame:
    """Append a cumulative-position column to events_df from own fills."""
    if events_df.empty or not fills:
        return events_df
    fills_df = pd.DataFrame(fills)[["timestamp", "symbol", "quantity"]].copy()
    fills_df.rename(columns={"symbol": "product"}, inplace=True)
    fills_df.sort_values("timestamp", inplace=True)
    fills_records = fills_df.to_records(index=False)

    events_sorted = events_df.sort_values("timestamp").reset_index()
    per_product_cum: dict[str, int] = {}
    fi = 0
    pos_col: list[int] = []
    for _, ev_row in events_sorted.iterrows():
        t = int(ev_row["timestamp"])
        while fi < len(fills_records) and int(fills_records[fi]["timestamp"]) <= t:
            rec = fills_records[fi]
            p = str(rec["product"])
            per_product_cum[p] = per_product_cum.get(p, 0) + int(rec["quantity"])
            fi += 1
        pos_col.append(per_product_cum.get(str(ev_row["product"]), 0))
    events_sorted["position"] = pos_col
    return events_sorted.sort_values("index").drop(columns="index").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Shared: fills + market_trades → unified trades_df with participation tags.
# ---------------------------------------------------------------------------

def _build_trades_df(
    fills: list[dict], market_trades_df: pd.DataFrame,
    events_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Unify own fills and bot market_trades into one frame with `trader_type`.

    `trader_type` ∈ {our_taker, our_maker, bot_bot_buy, bot_bot_sell}.

    Local-run corrections (no-ops for portal/raw sources):

    1. **Own-fill ts shift (+100).** `fills.json` stamps fills with the
       execution ts; the visualizer / `backtest.log` report them one
       tick later. Shifting aligns markers with the log block.
    2. **Maker-intercept dedup.** `InterceptFill` doesn't decrement
       `market_trades` when we intercept, so the same underlying event
       appears twice. Subtract our_maker qty per (ts, symbol) before
       labeling bot_bot; drop rows whose residual qty ≤ 0.
    """
    wall_mid_lookup: dict[tuple[int, str], float] = {}
    if events_df is not None and not events_df.empty and "wall_mid" in events_df.columns:
        sub = events_df.dropna(subset=["wall_mid"])
        for _, row in sub.iterrows():
            wall_mid_lookup[(int(row["timestamp"]), str(row["product"]))] = float(row["wall_mid"])

    rows: list[dict] = []
    own_maker_consumption: dict[tuple[int, str], int] = {}
    for f in fills:
        fs = f.get("fill_source", "unknown")
        exec_ts = int(f["timestamp"])
        trader_type = classify_participation(fs, is_own=True)
        qty = int(abs(f["quantity"]))
        if trader_type == "our_maker":
            key = (exec_ts, str(f["symbol"]))
            own_maker_consumption[key] = own_maker_consumption.get(key, 0) + qty
        rows.append({
            "timestamp": exec_ts + 100,
            "execution_timestamp": exec_ts,
            "symbol": f["symbol"],
            "price": float(f["price"]),
            "quantity": qty,
            "side": f.get("side", ""),
            "trader_type": trader_type,
            "fill_source": fs,
        })
    if market_trades_df is not None and not market_trades_df.empty:
        for _, t in market_trades_df.iterrows():
            ts = int(t["timestamp"])
            symbol = str(t["symbol"])
            qty = int(abs(int(t["quantity"])))
            price = float(t["price"])
            buyer = str(t.get("buyer", "") or "")
            seller = str(t.get("seller", "") or "")
            if buyer == "SUBMISSION" or seller == "SUBMISSION":
                continue
            consumed = own_maker_consumption.get((ts, symbol), 0)
            if consumed > 0:
                take = min(consumed, qty)
                own_maker_consumption[(ts, symbol)] = consumed - take
                qty -= take
                if qty <= 0:
                    continue
            wm = wall_mid_lookup.get((ts, symbol))
            if wm is not None and not math.isnan(wm) and price < wm:
                bb_side = "SELL"
            elif wm is not None and not math.isnan(wm) and price > wm:
                bb_side = "BUY"
            else:
                bb_side = "BUY"
            rows.append({
                "timestamp": ts,
                "execution_timestamp": ts,
                "symbol": symbol,
                "price": price,
                "quantity": qty,
                "side": bb_side,
                "trader_type": "bot_bot_buy" if bb_side == "BUY" else "bot_bot_sell",
                "fill_source": "market_trade",
            })
    return _attach_markouts(pd.DataFrame(rows), events_df)


def _attach_markouts(
    trades_df: pd.DataFrame,
    events_df: pd.DataFrame | None,
    horizons: tuple[int, ...] = (1, 5, 10),
) -> pd.DataFrame:
    """Attach signed fill/trade markouts versus future wall_mid.

    Markouts are measured in ticks, not timestamp units. For BUY rows,
    positive means future wall_mid moved above the fill price. For SELL
    rows, positive means future wall_mid moved below the fill price.
    """
    if trades_df.empty:
        for horizon in horizons:
            trades_df[f"markout_{horizon}"] = pd.Series(dtype=float)
        return trades_df

    out = trades_df.copy()
    for horizon in horizons:
        out[f"markout_{horizon}"] = float("nan")

    if (
        events_df is None
        or events_df.empty
        or "wall_mid" not in events_df.columns
        or "timestamp" not in events_df.columns
        or "product" not in events_df.columns
    ):
        return out

    event_by_product: dict[str, pd.DataFrame] = {}
    for product, sub in events_df.dropna(subset=["wall_mid"]).groupby("product"):
        sub_sorted = sub.sort_values("timestamp")[["timestamp", "wall_mid"]].reset_index(drop=True)
        if not sub_sorted.empty:
            event_by_product[str(product)] = sub_sorted

    for idx, row in out.iterrows():
        product = str(row.get("symbol", ""))
        sub = event_by_product.get(product)
        if sub is None:
            continue
        timestamps = sub["timestamp"].to_numpy()
        base_ts = row.get("execution_timestamp", row["timestamp"])
        if pd.isna(base_ts):
            base_ts = row["timestamp"]
        base_idx = int(timestamps.searchsorted(int(base_ts), side="left"))
        if base_idx >= len(sub):
            continue
        side = str(row.get("side", "")).upper()
        if side not in {"BUY", "SELL"}:
            continue
        price = float(row["price"])
        for horizon in horizons:
            target_idx = base_idx + horizon
            if target_idx >= len(sub):
                continue
            future_wall = float(sub.iloc[target_idx]["wall_mid"])
            if side == "BUY":
                markout = future_wall - price
            else:
                markout = price - future_wall
            out.at[idx, f"markout_{horizon}"] = markout
    return out


# ---------------------------------------------------------------------------
# Shared: backtest.log parser (file-based, local-run only).
# ---------------------------------------------------------------------------

def parse_imc_log_entries(run_dir: Path) -> list[dict]:
    """Parse IMC visualizer log blocks into per-timestamp dictionaries.

    Each entry includes the submitted orders from lambdaLog[1], which are
    not persisted in events.parquet but are needed for timestamp-level
    debugging cards.
    """
    log_path = run_dir / "backtest.log"
    if not log_path.is_file():
        return []
    raw = log_path.read_text(errors="replace")
    entries: list[dict] = []
    depth = 0
    start = None
    for i, ch in enumerate(raw):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                block = raw[start:i + 1]
                start = None
                try:
                    obj = json.loads(block)
                except json.JSONDecodeError:
                    continue
                entry = _parse_imc_log_block(obj)
                if entry is not None:
                    entries.append(entry)
    entries.sort(key=lambda e: e["timestamp"])
    return entries


def _parse_imc_log_block(obj: dict) -> dict | None:
    ts = obj.get("timestamp")
    if ts is None:
        return None
    lambda_log = obj.get("lambdaLog") or ""
    try:
        parsed = json.loads(lambda_log) if lambda_log else None
    except json.JSONDecodeError:
        parsed = None

    position = {}
    own_trades = []
    market_trades = []
    trader_state = {}
    submitted_orders = []
    conversions = 0
    if isinstance(parsed, list) and parsed:
        state_block = parsed[0] if isinstance(parsed[0], list) else None
        if len(parsed) > 1 and isinstance(parsed[1], list):
            submitted_orders = parsed[1]
        if len(parsed) > 2:
            try:
                conversions = int(parsed[2])
            except (TypeError, ValueError):
                conversions = 0
        # lambdaLog[0] is [ts, trader_data, listings, od, own_trades,
        # market_trades, position, obs].
        if isinstance(state_block, list) and len(state_block) >= 7:
            try:
                trader_data_str = state_block[1]
                if isinstance(trader_data_str, str):
                    trader_state = json.loads(trader_data_str)
            except (TypeError, ValueError, json.JSONDecodeError):
                trader_state = {}
            own_trades = state_block[4] if len(state_block) > 4 else []
            market_trades = state_block[5] if len(state_block) > 5 else []
            position = state_block[6] if len(state_block) > 6 else {}
    return {
        "timestamp": int(ts),
        "position": position if isinstance(position, dict) else {},
        "submitted_orders": submitted_orders if isinstance(submitted_orders, list) else [],
        "conversions": conversions,
        "own_trades": own_trades if isinstance(own_trades, list) else [],
        "market_trades": market_trades if isinstance(market_trades, list) else [],
        "trader_state": trader_state if isinstance(trader_state, dict) else {},
    }


def _parse_log_file(log_path: Path) -> list[tuple[int, str]]:
    """Extract (timestamp, raw_line) pairs from `backtest.log`."""
    if not log_path.is_file():
        return []
    out: list[tuple[int, str]] = []
    current_ts = 0
    for line in log_path.read_text(errors="replace").splitlines():
        m = _LOG_TS_RE.match(line)
        if m:
            current_ts = int(m.group(1))
        out.append((current_ts, line))
    return out


# Back-compat alias — older code imported `_parse_log`.
_parse_log = _parse_log_file
