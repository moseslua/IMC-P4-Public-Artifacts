"""Run persistence — save, load, and list backtest results."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.backtester.event_log import EventLog, Fill, RUN_ARTIFACT_SCHEMA_VERSION
from src.core.fair_value import wall_mid as _wall_mid_fn

RESULTS_DIR = Path("backtests/local")
LEGACY_RUN_SCHEMA_VERSION = 1


def _write_json_atomic(path: Path, payload: dict | list[dict]) -> None:
    """Write JSON to `path` via temp-file rename in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=path.stem + ".",
            suffix=path.suffix + ".tmp",
            dir=path.parent,
            delete=False,
            mode="w",
            encoding="utf-8",
        ) as tmp:
            tmp_path = Path(tmp.name)
            json.dump(payload, tmp, indent=2)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _normalize_meta_schema(meta: dict) -> dict:
    """Backfill schema_version for legacy runs that predate versioning."""
    if "schema_version" in meta:
        return meta
    normalized = dict(meta)
    normalized["schema_version"] = LEGACY_RUN_SCHEMA_VERSION
    return normalized


def _normalize_strategy_name(strategy_name: str) -> str:
    """Reject strategy names that are not a single safe path segment."""
    normalized = Path(strategy_name).name
    if normalized != strategy_name or normalized in {"", ".", ".."}:
        raise ValueError("strategy_name must be a single path segment")
    return normalized
def _git_hash() -> str:
    """Get short git hash, appending '-dirty' if uncommitted changes exist."""
    try:
        h = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        # Check for uncommitted changes in the working tree, index, or untracked files.
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        if status.strip():
            h += "-dirty"
        return h
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _unique_dir(base: Path) -> Path:
    """Reserve a unique run directory atomically via mkdir."""
    for i in range(100):
        candidate = base if i == 0 else base.parent / f"{base.name}_{i}"
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError(f"Too many runs with same timestamp: {base}")


def _orderbook_rows(event_log: EventLog, top_n: int) -> list[dict]:
    """Flatten per-tick OrderDepth into long-form rows.

    Schema: `timestamp, product, side, level, price, volume`. Levels are
    0-indexed (0 = best). Missing levels on a side are omitted (not
    zero-filled). Governed by `event-log-orderbook-capture` spec.
    """
    rows: list[dict] = []
    for ev in event_log.events:
        for product, od in ev.order_depths.items():
            # Bids: highest price first (best = 0)
            bids = sorted(od.buy_orders.items(), key=lambda kv: -kv[0])[:top_n]
            for level, (price, vol) in enumerate(bids):
                rows.append({
                    "timestamp": ev.timestamp, "product": product,
                    "side": "bid", "level": level,
                    "price": float(price), "volume": int(vol),
                })
            # Asks: lowest price first (best = 0). Volumes are negative in
            # datamodel — persist absolute magnitude.
            asks = sorted(od.sell_orders.items(), key=lambda kv: kv[0])[:top_n]
            for level, (price, vol) in enumerate(asks):
                rows.append({
                    "timestamp": ev.timestamp, "product": product,
                    "side": "ask", "level": level,
                    "price": float(price), "volume": abs(int(vol)),
                })
    return rows


def _market_trade_rows(event_log: EventLog) -> list[dict]:
    """Flatten per-tick market_trades into long-form rows.

    Schema: `timestamp, symbol, buyer, seller, price, quantity`. Empty
    buyer/seller strings preserved (not normalized to "unknown").
    """
    rows: list[dict] = []
    for ev in event_log.events:
        for symbol, trades in ev.market_trades.items():
            for t in trades:
                rows.append({
                    "timestamp": ev.timestamp,
                    "symbol": symbol,
                    "buyer": t.buyer or "",
                    "seller": t.seller or "",
                    "price": float(t.price),
                    "quantity": int(t.quantity),
                })
    return rows


def _attach_wall_mid(df: pd.DataFrame, event_log: EventLog) -> pd.DataFrame:
    """Append a `wall_mid` column to the events frame.

    Values are NaN when either side lacks a level with volume ≥ 10 at that
    tick — see `src.core.fair_value.wall_mid`.
    """
    lookup: dict[tuple[int, str], float | None] = {}
    for ev in event_log.events:
        for product, od in ev.order_depths.items():
            lookup[(ev.timestamp, product)] = _wall_mid_fn(od)

    def _val(row: pd.Series) -> float:
        v = lookup.get((row["timestamp"], row["product"]))
        return float("nan") if v is None else v

    df = df.copy()
    df["wall_mid"] = df.apply(_val, axis=1)
    return df


def save_run(
    event_log: EventLog,
    *,
    strategy_path: str,
    strategy_name: str,
    round_num: int,
    day: int,
    config: dict | None = None,
    capture_detail: bool = True,
    orderbook_levels: int = 3,
) -> Path:
    """Persist a backtest run to disk.

    When `capture_detail` is True and the event log carries per-tick
    `order_depths` / `market_trades`, additionally writes
    `orderbook.parquet` and `market_trades.parquet`. The events frame
    gains a `wall_mid` column regardless (cheap to compute, zero cost
    when data is missing).

    Returns the path to the created run directory.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    strategy_name = _normalize_strategy_name(strategy_name)
    run_dir = _unique_dir(RESULTS_DIR / strategy_name / ts)

    # Compute total PnL from last event
    total_pnl: dict[str, float] = {}
    if event_log.events:
        total_pnl = dict(event_log.events[-1].pnl)

    cfg = config or {}
    meta = {
        "schema_version": RUN_ARTIFACT_SCHEMA_VERSION,
        "strategy_path": strategy_path,
        "strategy_name": strategy_name,
        "round": round_num,
        "day": day,
        "fill_model": cfg.get("fill_model", "unknown"),
        "queue_power": cfg.get("queue_power", 3.0),
        "backtest_config": cfg,
        "capture_detail": capture_detail,
        "orderbook_levels": orderbook_levels if capture_detail else 0,
        "git_hash": _git_hash(),
        "timestamp": datetime.now().isoformat(),
        "total_pnl": total_pnl,
        "num_events": len(event_log.events),
        "num_fills": sum(len(ev.fills) for ev in event_log.events),
    }

    # Events dataframe (always, wall_mid appended)
    df = event_log.to_dataframe()
    df = _attach_wall_mid(df, event_log)
    try:
        df.to_parquet(run_dir / "events.parquet", index=False)
    except Exception:
        df.to_csv(run_dir / "events.csv", index=False)

    # Optional per-tick artifacts (opt-in via capture_detail)
    if capture_detail:
        ob_rows = _orderbook_rows(event_log, orderbook_levels)
        if ob_rows:
            ob_df = pd.DataFrame(ob_rows)
            try:
                ob_df.to_parquet(run_dir / "orderbook.parquet", index=False)
            except Exception:
                ob_df.to_csv(run_dir / "orderbook.csv", index=False)
        mt_rows = _market_trade_rows(event_log)
        if mt_rows:
            mt_df = pd.DataFrame(mt_rows)
            try:
                mt_df.to_parquet(run_dir / "market_trades.parquet", index=False)
            except Exception:
                mt_df.to_csv(run_dir / "market_trades.csv", index=False)

    # Fills
    fills: list[dict] = []
    for ev in event_log.events:
        for f in ev.fills:
            fills.append({
                "timestamp": ev.timestamp,
                "symbol": f.symbol,
                "price": f.price,
                "quantity": f.quantity,
                "side": f.side,
                "fill_source": f.fill_source,
            })
    _write_json_atomic(run_dir / "fills.json", fills)

    # IMC-format log for jmerle's visualizer. Failures here must NOT prevent
    # the rest of save_run from succeeding — the in-house dashboard still
    # works without this artifact.
    try:
        from src.backtester.imc_log_writer import write_imc_log
        write_imc_log(event_log, run_dir / "backtest.log", day=day)
    except Exception as e:  # noqa: BLE001 — intentional broad catch
        import sys
        print(
            f"Warning: failed to write IMC-format backtest.log ({e})",
            file=sys.stderr,
        )

    # Write meta last so run discovery only sees fully-materialized runs.
    _write_json_atomic(run_dir / "meta.json", meta)

    return run_dir


def load_run_detail(run_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the optional per-tick artifacts from a run directory.

    Returns `(orderbook_df, market_trades_df)`. When either parquet is
    missing (v1 run or `capture_detail=False`), the corresponding
    DataFrame is empty (zero rows, correct columns).
    """
    run_dir = Path(run_dir)
    ob_cols = ["timestamp", "product", "side", "level", "price", "volume"]
    mt_cols = ["timestamp", "symbol", "buyer", "seller", "price", "quantity"]

    def _load_optional(parquet: Path, csv: Path, cols: list[str]) -> pd.DataFrame:
        if parquet.exists():
            return pd.read_parquet(parquet)
        if csv.exists():
            return pd.read_csv(csv)
        return pd.DataFrame({c: pd.Series(dtype="object") for c in cols})

    ob_df = _load_optional(
        run_dir / "orderbook.parquet", run_dir / "orderbook.csv", ob_cols,
    )
    mt_df = _load_optional(
        run_dir / "market_trades.parquet", run_dir / "market_trades.csv", mt_cols,
    )
    return ob_df, mt_df


def load_run(run_dir: str | Path) -> tuple[pd.DataFrame, list[dict], dict]:
    """Load a persisted run.

    Returns:
        (events_df, fills_list, metadata_dict)

    For the optional per-tick `orderbook.parquet` and
    `market_trades.parquet`, use `load_run_detail(run_dir)` — that call
    returns empty DataFrames for runs that lack the new artifacts, so
    old runs remain compatible.
    """
    run_dir = Path(run_dir)

    # Meta
    meta_path = run_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"No meta.json in {run_dir}")
    meta = _normalize_meta_schema(json.loads(meta_path.read_text()))

    # Events
    parquet_path = run_dir / "events.parquet"
    csv_path = run_dir / "events.csv"
    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        raise FileNotFoundError(f"No events.parquet or events.csv in {run_dir}")

    # Fills
    fills_path = run_dir / "fills.json"
    if not fills_path.exists():
        raise FileNotFoundError(f"No fills.json in {run_dir}")
    fills = json.loads(fills_path.read_text())


    return df, fills, meta


def list_runs(results_dir: str | Path | None = None) -> list[dict]:
    """Scan results directory and return sorted run summaries (most recent first)."""
    results_dir = RESULTS_DIR if results_dir is None else Path(results_dir)
    if not results_dir.is_dir():
        return []

    runs = []
    meta_paths = sorted(
        results_dir.rglob("meta.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for meta_path in meta_paths:
        d = meta_path.parent
        events_parquet = d / "events.parquet"
        events_csv = d / "events.csv"
        fills_path = d / "fills.json"
        if not fills_path.exists() or (not events_parquet.exists() and not events_csv.exists()):
            continue
        try:
            meta = _normalize_meta_schema(json.loads(meta_path.read_text()))
            total_pnl = meta.get("total_pnl", {})
            runs.append({
                "dir": str(d),
                "name": d.name,
                "strategy": meta.get("strategy_name", "?"),
                "round": meta.get("round", "?"),
                "day": meta.get("day", "?"),
                "total_pnl": sum(total_pnl.values()),
                "pnl_by_product": total_pnl,
                "timestamp": meta.get("timestamp", ""),
                "git_hash": meta.get("git_hash", "?"),
                "num_events": meta.get("num_events", 0),
                "num_fills": meta.get("num_fills", 0),
                "fill_model": meta.get("fill_model", "unknown"),
                "schema_version": meta.get("schema_version", LEGACY_RUN_SCHEMA_VERSION),
            })
        except (FileNotFoundError, OSError, json.JSONDecodeError, KeyError):
            continue
    return runs
