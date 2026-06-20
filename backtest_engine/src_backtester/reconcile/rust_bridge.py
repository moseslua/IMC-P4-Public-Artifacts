"""Bridge between the Python reconciliation harness and the vendored Rust
backtester.

The Rust backtester natively loads Prosperity portal download logs via
`load_submission_log_dataset` (vendor/rust_backtester/src/model.rs). That means
no dataset reconstruction is needed — we just:

1. Invoke the Rust binary with the portal log as both `--dataset` and (via env
   var) the replay trader's source of submitted orders.
2. Parse Rust's `trades.csv` output into per-tick fills.
3. Feed those fills into the existing 5-tier diff logic, reusing the Python
   replay runner's cash/position bookkeeping.

No Rust-specific code lives outside this module.
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import time
from pathlib import Path

from src.backtester.event_log import Fill
from src.backtester.reconcile.diff_types import (
    PortalRun, ReplayResult, RunMetadata, TickDiff,
)
from src.backtester.reconcile.mid_rules import portal_mid


# Default paths relative to repo root
REPO_ROOT = Path(__file__).resolve().parents[3]
RUST_BINARY = REPO_ROOT / "vendor/rust_backtester/target/release/rust_backtester"
RUST_TRADER = REPO_ROOT / "vendor/rust_backtester/traders/portal_replay_trader.py"
RUST_LIBPYTHON_DIR = Path(
    os.environ.get("CONDA_PREFIX", "/home/denniswu28/miniforge3/envs/prosperity")
) / "lib"


def run_rust_backtester(
    portal_log_path: str | Path,
    out_dir: str | Path,
    run_id: str | None = None,
) -> Path:
    """Invoke the Rust binary; return the run directory containing trades.csv etc.

    Raises RuntimeError if the binary is missing or the run fails.
    """
    portal_log = Path(portal_log_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not RUST_BINARY.is_file():
        raise RuntimeError(
            f"Rust backtester binary not found at {RUST_BINARY}. "
            f"Build with: cd {RUST_BINARY.parents[2]} && cargo build --release"
        )
    if not RUST_TRADER.is_file():
        raise RuntimeError(f"Replay trader missing at {RUST_TRADER}")

    rid = run_id or f"reconcile_{portal_log.stem}_{int(time.time())}"
    env = dict(os.environ)
    env["PORTAL_REPLAY_LOG"] = str(portal_log)
    # pyo3 needs libpython discoverable
    ld_path = str(RUST_LIBPYTHON_DIR)
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{ld_path}:{existing}" if existing else ld_path

    cmd = [
        str(RUST_BINARY),
        "--trader", str(RUST_TRADER),
        "--dataset", str(portal_log),
        "--output-root", str(out_dir),
        "--run-id", rid,
        "--persist",
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Rust backtester failed (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\n"
            f"STDERR:\n{proc.stderr}"
        )
    run_dir = out_dir / rid
    if not (run_dir / "trades.csv").is_file():
        raise RuntimeError(f"Rust run did not produce trades.csv in {run_dir}")
    return run_dir


def load_rust_fills_by_ts(
    rust_run_dir: str | Path,
) -> dict[int, list[Fill]]:
    """Parse `trades.csv` from a Rust run into a `{timestamp: [Fill, ...]}` map.

    Rust's trades.csv contains SUBMISSION-side fills only (our produced fills);
    we translate them into the harness's `Fill` shape with side derived from
    buyer/seller.
    """
    run_dir = Path(rust_run_dir)
    trades_path = run_dir / "trades.csv"
    out: dict[int, list[Fill]] = {}
    with open(trades_path, newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            ts = int(row["timestamp"])
            buyer = (row.get("buyer") or "").strip()
            seller = (row.get("seller") or "").strip()
            # Only SUBMISSION trades are "our" fills
            if buyer != "SUBMISSION" and seller != "SUBMISSION":
                continue
            side = "BUY" if buyer == "SUBMISSION" else "SELL"
            fill = Fill(
                symbol=row["symbol"],
                price=int(row["price"]),
                quantity=int(row["quantity"]),
                side=side,
                fill_source="rust",
            )
            out.setdefault(ts, []).append(fill)
    return out


def build_rust_replay_result(
    run: PortalRun,
    fills_by_ts: dict[int, list[Fill]],
    submission_id: str | None = None,
    wall_seconds: float = 0.0,
) -> ReplayResult:
    """Build a `ReplayResult` from pre-computed Rust fills, reusing the same
    5-tier diff semantics as the Python replay runner in oracle mode.
    """
    # Lazy import to avoid circular-ish coupling
    from src.backtester.reconcile.replay_runner import (
        _apply_gt_fills, _multiset_equal, _fill_tuple, _trade_tuple,
        _symdiff, _floats_equal,
    )

    position: dict[str, int] = {p: 0 for p in run.products}
    cash: dict[str, float] = {p: 0.0 for p in run.products}
    gt_cash: dict[str, float] = {p: 0.0 for p in run.products}
    diffs: list[TickDiff] = []

    for tick in run.ticks:
        # Oracle mode: reset to portal's pre-tick position each tick
        position = {p: tick.position_before.get(p, 0) for p in run.products}

        fills = fills_by_ts.get(tick.timestamp, [])
        new_position = dict(position)
        for f in fills:
            sign = 1 if f.side == "BUY" else -1
            new_position[f.symbol] = new_position.get(f.symbol, 0) + sign * f.quantity

        tick_cash_delta: dict[str, float] = {}
        for f in fills:
            signed = -f.price * f.quantity if f.side == "BUY" else f.price * f.quantity
            cash[f.symbol] = cash.get(f.symbol, 0.0) + signed
            tick_cash_delta[f.symbol] = tick_cash_delta.get(f.symbol, 0.0) + signed

        gt_position = _apply_gt_fills(tick.position_before, tick.gt_fills)
        gt_cash_delta: dict[str, float] = {}
        for t in tick.gt_fills:
            sign = -1 if t.buyer == "SUBMISSION" else 1
            signed = sign * t.price * t.quantity
            gt_cash[t.symbol] = gt_cash.get(t.symbol, 0.0) + signed
            gt_cash_delta[t.symbol] = gt_cash_delta.get(t.symbol, 0.0) + signed

        products_seen = sorted(
            set(tick.book.keys())
            | set(tick.gt_mid.keys())
            | set(tick.submitted_orders.keys())
        )
        gt_by_prod: dict[str, list] = {}
        for t in tick.gt_fills:
            gt_by_prod.setdefault(t.symbol, []).append(t)
        replay_by_prod: dict[str, list[Fill]] = {}
        for f in fills:
            replay_by_prod.setdefault(f.symbol, []).append(f)

        for product in products_seen:
            replay_fills = [_fill_tuple(f) for f in replay_by_prod.get(product, [])]
            gt_fills = [_trade_tuple(t) for t in gt_by_prod.get(product, [])]
            fill_symdiff = _symdiff(replay_fills, gt_fills)

            rp_pos = new_position.get(product, position.get(product, 0))
            gt_pos = gt_position.get(product, tick.position_before.get(product, 0))

            rp_cash = cash.get(product, 0.0)
            cur_gt_cash = gt_cash.get(product, 0.0)
            gt_mid = tick.gt_mid.get(product)
            gt_pnl = tick.gt_pnl.get(product)
            rp_mid = portal_mid(tick.book.get(product))
            rp_pnl = rp_cash + (rp_pos * rp_mid if rp_mid is not None else 0.0)
            rp_delta = tick_cash_delta.get(product, 0.0)
            gt_delta = gt_cash_delta.get(product, 0.0)

            tier1 = _multiset_equal(replay_fills, gt_fills)
            tier2 = rp_pos == gt_pos
            tier3 = int(round(rp_delta)) == int(round(gt_delta))
            if rp_mid is None and gt_mid == 0.0:
                tier4 = True
            else:
                tier4 = _floats_equal(rp_mid, gt_mid, eps=1e-9)
            tier5 = _floats_equal(rp_pnl, gt_pnl, eps=1e-6)

            first_fail = next(
                (i for i, ok in enumerate([tier1, tier2, tier3, tier4, tier5], start=1) if not ok),
                None,
            )

            diffs.append(TickDiff(
                timestamp=tick.timestamp, product=product,
                replay_fills=replay_fills, gt_fills=gt_fills, fill_symdiff=fill_symdiff,
                replay_position=rp_pos, gt_position=gt_pos,
                replay_cash=rp_cash, gt_cash=cur_gt_cash,
                replay_mid=rp_mid, gt_mid=gt_mid,
                replay_pnl=rp_pnl, gt_pnl=gt_pnl,
                tier1=tier1, tier2=tier2, tier3=tier3, tier4=tier4, tier5=tier5,
                first_fail_tier=first_fail,
            ))

    meta = RunMetadata(
        submission_id=submission_id or run.submission_id,
        fill_model="rust",
        position_limit_rule="cancel_all",  # Rust's built-in semantics
        parsed_ticks=len(run.ticks),
        wall_seconds=wall_seconds,
        state_mode="oracle",
    )
    # Final PnL from last tick
    final_gt_pnl: dict[str, float] = {}
    final_pnl: dict[str, float] = {}
    if run.ticks:
        last = run.ticks[-1]
        for p in run.products:
            gt_pnl = last.gt_pnl.get(p)
            if gt_pnl is not None and gt_pnl == gt_pnl:  # not NaN
                final_gt_pnl[p] = gt_pnl
            rp_mid = portal_mid(last.book.get(p))
            pos = position.get(p, 0)
            rp_cash = cash.get(p, 0.0)
            final_pnl[p] = rp_cash + (pos * rp_mid if rp_mid is not None else 0.0)
    return ReplayResult(
        meta=meta, diffs=diffs,
        final_position=dict(position), final_cash=dict(cash),
        final_pnl=final_pnl, final_gt_pnl=final_gt_pnl,
    )


def replay_portal_run_rust(
    run: PortalRun,
    portal_log_path: str | Path,
    rust_out_dir: str | Path | None = None,
) -> ReplayResult:
    """Run a Rust reconciliation end-to-end: invoke binary, parse, diff."""
    start = time.perf_counter()
    staging = Path(rust_out_dir) if rust_out_dir else REPO_ROOT / "vendor/rust_backtester/runs"
    run_dir = run_rust_backtester(portal_log_path, staging, run_id=f"rust_{run.submission_id}")
    fills_by_ts = load_rust_fills_by_ts(run_dir)
    result = build_rust_replay_result(
        run, fills_by_ts,
        submission_id=run.submission_id,
        wall_seconds=time.perf_counter() - start,
    )
    return result
