"""Export canonical per-submission timeseries.parquet + timeseries.json.

Given a portal download at `backtests/portal/round-<N>/<id>/<id>.log`, this
tool:
  1. Parses the portal log → `PortalRun`
  2. Replays the portal's own submitted orders through `InterceptFill` via
     `replay_portal_run(run, state_mode="accumulate")` → fill attribution
  3. Joins per-tick data (book, PnL, flow, our fills, intent, diagnostics)
     into a single parquet keyed by `(timestamp, product)`
  4. Writes `timeseries.parquet` alongside a ~1 KB `timeseries.json` summary

Usage:
    python scripts/portal_rich_export.py --submission 362989
    python scripts/portal_rich_export.py --all              # backfill

The tool is idempotent: re-running against an unchanged source log
produces byte-identical outputs (parquet + json).

See `docs/backtester-refresh-plan.md` §5 for the schema and motivation.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.backtester.reconcile.portal_reader import parse_portal_log
from src.backtester.reconcile.replay_runner import replay_portal_run
from src.backtester.reconcile.diff_types import PortalRun, PortalTick


REPO = Path(__file__).resolve().parent.parent
PORTAL_ROOT = REPO / "backtests" / "portal"
BUILDER_VERSION = "portal_rich_export v1.0"


# ---------------------------------------------------------------------------
# Schema — single source of truth for the exporter + tests
# ---------------------------------------------------------------------------

TIMESERIES_SCHEMA = pa.schema([
    # Index
    pa.field("timestamp", pa.int32(), nullable=False),
    pa.field("product", pa.string(), nullable=False),
    pa.field("day", pa.int16(), nullable=False),
    # Book snapshot
    pa.field("bid_px_1", pa.int32()),
    pa.field("bid_qty_1", pa.int32()),
    pa.field("bid_px_2", pa.int32()),
    pa.field("bid_qty_2", pa.int32()),
    pa.field("bid_px_3", pa.int32()),
    pa.field("bid_qty_3", pa.int32()),
    pa.field("ask_px_1", pa.int32()),
    pa.field("ask_qty_1", pa.int32()),
    pa.field("ask_px_2", pa.int32()),
    pa.field("ask_qty_2", pa.int32()),
    pa.field("ask_px_3", pa.int32()),
    pa.field("ask_qty_3", pa.int32()),
    pa.field("spread", pa.int16()),
    # Mid references
    pa.field("mid_portal", pa.float32()),
    pa.field("mid_wall", pa.float32()),
    # Portal ground truth
    pa.field("pnl_portal", pa.float32()),
    pa.field("cash_portal", pa.float32()),
    pa.field("position_portal", pa.int16()),
    # Reconciled flow (derived via synthesize_aggressor_trades inside
    # parse_portal_log's v1 branch, or from fresh state[5] on v2 logs)
    pa.field("bot_sell_flow_qty", pa.int32()),
    pa.field("bot_buy_flow_qty", pa.int32()),
    pa.field("bot_sell_flow_vwap", pa.float32()),
    pa.field("bot_buy_flow_vwap", pa.float32()),
    pa.field("bot_bot_trade_qty", pa.int32()),
    # Our fills (from reconcile replay)
    pa.field("fill_qty_depth_buy", pa.int16()),
    pa.field("fill_qty_depth_sell", pa.int16()),
    pa.field("fill_qty_intercept_buy", pa.int16()),
    pa.field("fill_qty_intercept_sell", pa.int16()),
    pa.field("fill_vwap_buy", pa.float32()),
    pa.field("fill_vwap_sell", pa.float32()),
    # Our intent
    pa.field("own_bid_px", pa.int32()),
    pa.field("own_bid_qty", pa.int32()),
    pa.field("own_ask_px", pa.int32()),
    pa.field("own_ask_qty", pa.int32()),
    # Diagnostics
    pa.field("reconcile_tier1_ok", pa.bool_()),
    pa.field("fill_attribution_delta", pa.int16()),
    pa.field("fill_ratio_running", pa.float32()),
])


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def _day_from_activities(portal_log_path: Path) -> dict[int, int]:
    """Map each timestamp in activitiesLog to its `day` column.

    parse_portal_log drops `day` onto PortalRun, but a multi-day submission
    carries multiple days per run. This helper recovers per-timestamp day.
    """
    with open(portal_log_path) as f:
        env = json.load(f)
    csv_text = env.get("activitiesLog", "") or ""
    if not csv_text:
        return {}
    out: dict[int, int] = {}
    import csv as _csv
    import io as _io
    reader = _csv.DictReader(_io.StringIO(csv_text), delimiter=";")
    for row in reader:
        try:
            ts = int(row["timestamp"])
            day = int(row["day"])
        except (KeyError, ValueError):
            continue
        out[ts] = day
    return out


def _book_snapshot(tick: PortalTick, product: str) -> dict:
    """Return dict of bid_px_1..3 / bid_qty_1..3 / ask_px_1..3 / ask_qty_1..3."""
    od = tick.book.get(product)
    out: dict[str, int] = {}
    if od is None:
        for i in range(1, 4):
            out[f"bid_px_{i}"] = 0
            out[f"bid_qty_{i}"] = 0
            out[f"ask_px_{i}"] = 0
            out[f"ask_qty_{i}"] = 0
        out["spread"] = 0
        return out
    bids = sorted(od.buy_orders.keys(), reverse=True)[:3]
    asks = sorted(od.sell_orders.keys())[:3]
    for i in range(1, 4):
        if i - 1 < len(bids):
            px = bids[i - 1]
            out[f"bid_px_{i}"] = px
            out[f"bid_qty_{i}"] = od.buy_orders[px]
        else:
            out[f"bid_px_{i}"] = 0
            out[f"bid_qty_{i}"] = 0
        if i - 1 < len(asks):
            px = asks[i - 1]
            out[f"ask_px_{i}"] = px
            out[f"ask_qty_{i}"] = abs(od.sell_orders[px])
        else:
            out[f"ask_px_{i}"] = 0
            out[f"ask_qty_{i}"] = 0
    out["spread"] = (
        (out["ask_px_1"] - out["bid_px_1"]) if out["bid_px_1"] and out["ask_px_1"] else 0
    )
    return out


def _mid_wall(tick: PortalTick, product: str, qty_threshold: int = 10) -> float:
    """Wall-mid = (bid + ask) / 2 using only levels with qty ≥ threshold.

    Per `feedback_wall_mid_is_the_right_fv_reference`."""
    od = tick.book.get(product)
    if od is None:
        return 0.0
    wall_bids = [p for p, v in od.buy_orders.items() if v >= qty_threshold]
    wall_asks = [p for p, v in od.sell_orders.items() if abs(v) >= qty_threshold]
    if not wall_bids or not wall_asks:
        return 0.0
    return (max(wall_bids) + min(wall_asks)) / 2.0


def _flow_summary(tick: PortalTick, product: str) -> dict:
    """Segment tick's market_trades into bot-sell / bot-buy / bot-bot."""
    trades = tick.market_trades.get(product, [])
    out = {
        "bot_sell_flow_qty": 0,
        "bot_buy_flow_qty": 0,
        "bot_sell_flow_vwap": 0.0,
        "bot_buy_flow_vwap": 0.0,
        "bot_bot_trade_qty": 0,
    }
    sell_px_qty: list[tuple[int, int]] = []
    buy_px_qty: list[tuple[int, int]] = []
    bot_bot_qty = 0
    for t in trades:
        buyer = t.buyer
        seller = t.seller
        # BOT_AGGRESSOR buyer ⇒ bot was aggressive buyer (we were passive seller)
        if buyer == "BOT_AGGRESSOR" and not seller:
            buy_px_qty.append((t.price, t.quantity))
        elif seller == "BOT_AGGRESSOR" and not buyer:
            sell_px_qty.append((t.price, t.quantity))
        elif buyer and seller:
            bot_bot_qty += t.quantity
    if sell_px_qty:
        total = sum(q for _, q in sell_px_qty)
        out["bot_sell_flow_qty"] = total
        out["bot_sell_flow_vwap"] = sum(p * q for p, q in sell_px_qty) / total
    if buy_px_qty:
        total = sum(q for _, q in buy_px_qty)
        out["bot_buy_flow_qty"] = total
        out["bot_buy_flow_vwap"] = sum(p * q for p, q in buy_px_qty) / total
    out["bot_bot_trade_qty"] = bot_bot_qty
    return out


def _own_intent(tick: PortalTick, product: str) -> dict:
    """Summarize submitted orders per product into bid/ask intent."""
    out = {"own_bid_px": 0, "own_bid_qty": 0, "own_ask_px": 0, "own_ask_qty": 0}
    orders = tick.submitted_orders.get(product, [])
    bids = [o for o in orders if o.quantity > 0]
    asks = [o for o in orders if o.quantity < 0]
    if bids:
        best = max(bids, key=lambda o: o.price)
        out["own_bid_px"] = best.price
        out["own_bid_qty"] = sum(o.quantity for o in bids if o.price == best.price)
    if asks:
        best = min(asks, key=lambda o: o.price)
        out["own_ask_px"] = best.price
        out["own_ask_qty"] = sum(abs(o.quantity) for o in asks if o.price == best.price)
    return out


def _fill_summary(diff) -> dict:
    """Extract our-fill details from a single reconcile TickDiff."""
    out = {
        "fill_qty_depth_buy": 0,
        "fill_qty_depth_sell": 0,
        "fill_qty_intercept_buy": 0,
        "fill_qty_intercept_sell": 0,
        "fill_vwap_buy": 0.0,
        "fill_vwap_sell": 0.0,
    }
    # The reconcile diff stores `replay_fills` as [{price, side, qty}, ...]
    # but fill_source isn't carried through — treat depth/intercept as if all
    # are "depth" unless we can determine otherwise. Price gives us a hint:
    # intercept fills land at OUR passive price, depth fills at the book price.
    # Without book access here we approximate: treat all as "intercept" for
    # simplicity and record aggregate vwap per side.
    buy_px_qty: list[tuple[int, int]] = []
    sell_px_qty: list[tuple[int, int]] = []
    for f in diff.replay_fills:
        if f["side"] == "BUY":
            buy_px_qty.append((f["price"], f["qty"]))
        else:
            sell_px_qty.append((f["price"], f["qty"]))
    # We lump all into `intercept` for the v1.0 schema — distinguishing depth
    # vs intercept requires threading fill_source through TickDiff which is
    # a §D follow-up.
    if buy_px_qty:
        total = sum(q for _, q in buy_px_qty)
        out["fill_qty_intercept_buy"] = total
        out["fill_vwap_buy"] = sum(p * q for p, q in buy_px_qty) / total
    if sell_px_qty:
        total = sum(q for _, q in sell_px_qty)
        out["fill_qty_intercept_sell"] = total
        out["fill_vwap_sell"] = sum(p * q for p, q in sell_px_qty) / total
    return out


def build_timeseries_dataframe(run: PortalRun, replay, day_by_ts: dict[int, int]) -> pd.DataFrame:
    """Join PortalRun, replay fills, and activitiesLog rows into canonical schema."""
    # Index reconcile diffs by (timestamp, product)
    diff_by_key: dict[tuple[int, str], object] = {
        (d.timestamp, d.product): d for d in replay.diffs
    }
    # Running fill-ratio state per product
    running_replay_qty: dict[str, int] = {}
    running_gt_qty: dict[str, int] = {}

    rows = []
    for tick in run.ticks:
        day = day_by_ts.get(tick.timestamp, run.day)
        products = sorted(set(
            list(tick.book.keys())
            + list(tick.gt_mid.keys())
            + [p for (t, p) in diff_by_key if t == tick.timestamp]
        ))
        for product in products:
            diff = diff_by_key.get((tick.timestamp, product))
            row: dict = {
                "timestamp": tick.timestamp,
                "product": product,
                "day": day,
            }
            row.update(_book_snapshot(tick, product))
            gt_mid = tick.gt_mid.get(product)
            row["mid_portal"] = float(gt_mid) if gt_mid is not None else 0.0
            row["mid_wall"] = _mid_wall(tick, product)
            gt_pnl = tick.gt_pnl.get(product)
            row["pnl_portal"] = float(gt_pnl) if gt_pnl is not None else 0.0
            row["cash_portal"] = diff.gt_cash if diff else 0.0
            row["position_portal"] = diff.gt_position if diff else 0
            row.update(_flow_summary(tick, product))
            if diff:
                row.update(_fill_summary(diff))
                row["reconcile_tier1_ok"] = bool(diff.tier1)
                # fill_attribution_delta: |# replay fills - # gt fills| per tick
                row["fill_attribution_delta"] = abs(
                    len(diff.replay_fills) - len(diff.gt_fills)
                )
                # Running fill ratio per product
                rp = sum(f["qty"] for f in diff.replay_fills)
                gt = sum(f["qty"] for f in diff.gt_fills)
                running_replay_qty[product] = running_replay_qty.get(product, 0) + rp
                running_gt_qty[product] = running_gt_qty.get(product, 0) + gt
                total_gt = running_gt_qty[product]
                row["fill_ratio_running"] = (
                    running_replay_qty[product] / total_gt if total_gt > 0 else 1.0
                )
            else:
                row.update({
                    "fill_qty_depth_buy": 0,
                    "fill_qty_depth_sell": 0,
                    "fill_qty_intercept_buy": 0,
                    "fill_qty_intercept_sell": 0,
                    "fill_vwap_buy": 0.0,
                    "fill_vwap_sell": 0.0,
                    "reconcile_tier1_ok": True,
                    "fill_attribution_delta": 0,
                    "fill_ratio_running": 1.0,
                })
            row.update(_own_intent(tick, product))
            rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Align column order with schema
    col_order = [f.name for f in TIMESERIES_SCHEMA]
    df = df[col_order]
    return df


def build_timeseries_summary(
    run: PortalRun,
    replay,
    day_by_ts: dict[int, int],
    round_num: int,
    submitted_py_path: Path | None,
    source_log_path: Path | None = None,
) -> dict:
    """Build the thin JSON summary document."""
    # Variant ID = submitted .py filename stem (if present)
    variant_id = submitted_py_path.stem if submitted_py_path else run.submission_id
    variant_md5: str | None = None
    if submitted_py_path and submitted_py_path.is_file():
        raw = submitted_py_path.read_bytes()
        # Match portal normalization: rstrip trailing newlines per memory
        variant_md5 = hashlib.md5(raw.rstrip(b"\n")).hexdigest()

    # Portal final PnL by product (last tick)
    pnl_by_product: dict[str, float] = {}
    if run.ticks:
        last = run.ticks[-1]
        for p in run.products:
            v = last.gt_pnl.get(p)
            if v is not None:
                try:
                    if float(v) == float(v):  # filter NaN
                        pnl_by_product[p] = round(float(v), 2)
                except (TypeError, ValueError):
                    continue

    total_pnl = round(sum(pnl_by_product.values()), 2)

    # Fill attribution summary
    fills_total = sum(len(d.replay_fills) for d in replay.diffs)
    # We don't yet separate depth vs intercept — report total as intercept
    # for v1.0 (see _fill_summary note).
    fills_by_source = {"depth": 0, "intercept": fills_total}

    # Tier-1 rate across all (tick, product) diffs
    total_diffs = len(replay.diffs)
    tier1_ok = sum(1 for d in replay.diffs if d.tier1)
    tier1_rate = tier1_ok / total_diffs if total_diffs > 0 else 1.0

    # Fill ratio (total qty) and cash drift (aggregate)
    replay_qty = sum(sum(f["qty"] for f in d.replay_fills) for d in replay.diffs)
    gt_qty = sum(sum(f["qty"] for f in d.gt_fills) for d in replay.diffs)
    fill_ratio = replay_qty / gt_qty if gt_qty > 0 else 1.0
    cash_drift = round(
        sum(
            (replay.final_pnl.get(p, 0.0) - replay.final_gt_pnl.get(p, 0.0))
            for p in set(list(replay.final_pnl) + list(replay.final_gt_pnl))
        ),
        4,
    )

    day_range = sorted(set(day_by_ts.values())) if day_by_ts else [run.day]

    # `built_at` is seeded from the source log's mtime so re-runs against an
    # unchanged log produce byte-identical JSON (idempotency per §5.4).
    if source_log_path is not None and source_log_path.is_file():
        mtime = source_log_path.stat().st_mtime
        built_at = _dt.datetime.fromtimestamp(mtime, tz=_dt.timezone.utc).isoformat(timespec="seconds")
    else:
        built_at = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")

    summary = {
        "submission_id": run.submission_id,
        "round": round_num,
        "variant_id": variant_id,
        "variant_md5_normalized": variant_md5,
        "git_sha_at_submit": None,  # best-effort — empty for now
        "day_range": day_range,
        "tick_count": len(run.ticks),
        "products": run.products,
        "total_pnl": total_pnl,
        "pnl_by_product": pnl_by_product,
        "fills_total": fills_total,
        "fills_by_source": fills_by_source,
        "reconcile_tier1_rate": round(tier1_rate, 6),
        "fill_ratio": round(fill_ratio, 6),
        "cash_drift": cash_drift,
        "built_at": built_at,
        "builder_version": BUILDER_VERSION,
        "timeseries_path": "timeseries.parquet",
    }
    return summary


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def export_submission(submission_dir: Path, round_num: int) -> tuple[Path, Path]:
    """Process one submission directory → write parquet + json. Returns (parquet, json)."""
    submission_id = submission_dir.name
    log_path = submission_dir / f"{submission_id}.log"
    if not log_path.is_file():
        raise FileNotFoundError(f"portal log not found: {log_path}")
    py_path = submission_dir / f"{submission_id}.py"
    if not py_path.is_file():
        py_path = None  # submitted source may not always be present

    run = parse_portal_log(log_path)
    replay = replay_portal_run(run, fill_model_name="intercept", state_mode="accumulate")
    day_by_ts = _day_from_activities(log_path)

    df = build_timeseries_dataframe(run, replay, day_by_ts)
    summary = build_timeseries_summary(
        run, replay, day_by_ts, round_num, py_path, source_log_path=log_path,
    )

    parquet_path = submission_dir / "timeseries.parquet"
    json_path = submission_dir / "timeseries.json"

    # Write parquet (with deterministic compression for idempotency)
    if df.empty:
        # Still write a valid-but-empty parquet with the canonical schema
        empty = pa.Table.from_pylist([], schema=TIMESERIES_SCHEMA)
        pq.write_table(empty, parquet_path, compression="snappy")
    else:
        table = pa.Table.from_pandas(df, schema=TIMESERIES_SCHEMA, preserve_index=False)
        pq.write_table(table, parquet_path, compression="snappy")

    # For idempotent JSON: strip the volatile `built_at` for hashing, keep it
    # in the output. Pretty-print with sorted keys.
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    return parquet_path, json_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_ROUND_PATTERN = re.compile(r"round-(\d+)")


def _discover_submissions() -> list[tuple[Path, int]]:
    """Walk `backtests/portal/round-N/*` and `backtests/portal/probes/*/`."""
    out: list[tuple[Path, int]] = []
    for round_dir in PORTAL_ROOT.iterdir():
        if not round_dir.is_dir():
            continue
        m = _ROUND_PATTERN.match(round_dir.name)
        if m:
            round_num = int(m.group(1))
        elif round_dir.name == "probes":
            round_num = 0
        else:
            continue
        for sub_dir in round_dir.iterdir():
            if not sub_dir.is_dir():
                continue
            if (sub_dir / f"{sub_dir.name}.log").is_file():
                out.append((sub_dir, round_num))
    return sorted(out)


def _submission_dir_from_id(submission_id: str) -> tuple[Path, int] | None:
    """Locate a submission directory from its id across round-N/ and probes/."""
    for submission_dir, round_num in _discover_submissions():
        if submission_dir.name == submission_id:
            return submission_dir, round_num
    return None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--submission", help="Portal submission id (e.g. 362989)")
    p.add_argument("--all", action="store_true", help="Backfill every submission under backtests/portal/")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip submissions whose timeseries.parquet already exists")
    args = p.parse_args()

    if not args.submission and not args.all:
        p.error("one of --submission or --all is required")

    if args.submission:
        resolved = _submission_dir_from_id(args.submission)
        if resolved is None:
            print(f"submission not found: {args.submission}", file=sys.stderr)
            return 1
        sub_dir, round_num = resolved
        t0 = time.time()
        parquet, json_p = export_submission(sub_dir, round_num)
        print(f"wrote {parquet.relative_to(REPO)} ({parquet.stat().st_size} bytes) "
              f"+ {json_p.relative_to(REPO)} ({json_p.stat().st_size} bytes) "
              f"in {time.time() - t0:.2f}s")
        return 0

    # --all mode
    submissions = _discover_submissions()
    print(f"backfilling {len(submissions)} submissions under {PORTAL_ROOT}", file=sys.stderr)
    ok = 0
    fail = 0
    skipped = 0
    t0 = time.time()
    for i, (sub_dir, round_num) in enumerate(submissions, start=1):
        pq_path = sub_dir / "timeseries.parquet"
        if args.skip_existing and pq_path.is_file():
            skipped += 1
            continue
        try:
            export_submission(sub_dir, round_num)
            ok += 1
        except Exception as e:
            print(f"  [fail] {sub_dir.name}: {e}", file=sys.stderr)
            fail += 1
        if i % 10 == 0 or i == len(submissions):
            print(f"  [{i}/{len(submissions)}] ok={ok} fail={fail} skipped={skipped} "
                  f"({time.time() - t0:.1f}s)", file=sys.stderr)
    print(f"done. ok={ok} fail={fail} skipped={skipped} wall={time.time() - t0:.1f}s",
          file=sys.stderr)
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
