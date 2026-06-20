"""Replay new strategies against portal submission logs.

Reuses `BacktestEngine` by extracting each portal log's `activitiesLog`
and `tradeHistory` into on-disk CSVs matching `data/raw/round-N/`
convention, then instantiating the engine pointed at the temp directory.

SUBMISSION-involving rows in `tradeHistory` are promoted to synthetic
``BOT_AGGRESSOR`` rows at CSV-extract time (via `synthesize_aggressor_trades`)
so a new variant can re-intercept the aggressor flow that was intercepted
by the shipped run. This is the Mechanism-B fix — additive counterfactuals
become trustworthy; subtractive counterfactuals ("what if we quoted less")
remain unreliable because bot re-routing isn't simulated.
"""

from __future__ import annotations

import io
import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


# --------------------------------------------------------------------------
# Types
# --------------------------------------------------------------------------

@dataclass
class StrategyReplayResult:
    """Result of replaying a new strategy against a portal log's book/flow.

    Counterfactual scope: post-§B, `extract_portal_log` promotes SUBMISSION
    rows to synthetic BOT_AGGRESSOR so this replay is TRUSTWORTHY FOR
    ADDITIVE VARIANTS ONLY — variants that intercept more flow, or quote
    tighter than shipped. SUBTRACTIVE VARIANTS (e.g. removing a passive
    level the shipped run used) are NOT accurately modeled: the aggressor
    bot would have been re-routed to another bot, but the synthetic
    BOT_AGGRESSOR row is still present at the shipped price, so the new
    variant appears to "not-intercept" correctly while reality would have
    had the flow land elsewhere. Treat subtractive deltas as upper bounds,
    not ground truth.
    """
    log_id: str
    total_pnl: float
    product_pnls: dict[str, float]
    day_breakdown: list[tuple[int, int, dict[str, float]]]  # (round, day, {product: pnl})
    wall_time_seconds: float


@dataclass
class PairedStats:
    mean_delta: float
    sd_delta: float
    paired_SE: float
    ci_low: float
    ci_high: float
    t: float
    min_delta: float
    max_delta: float
    n: int


# --------------------------------------------------------------------------
# Portal-log extraction
# --------------------------------------------------------------------------

def extract_portal_log(log_path: Path, out_dir: Path) -> list[tuple[int, int]]:
    """Write prices + trades CSVs per (round, day) present in the log.

    Returns the sorted list of (round, day) pairs extracted.
    """
    log_path = Path(log_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with log_path.open() as f:
        payload = json.load(f)

    activities_csv = payload.get("activitiesLog", "")
    if not activities_csv:
        raise ValueError(f"portal log {log_path} has empty activitiesLog")

    prices_df = pd.read_csv(io.StringIO(activities_csv), sep=";")
    if "day" not in prices_df.columns or "timestamp" not in prices_df.columns:
        raise ValueError(f"portal log {log_path} activitiesLog missing required columns")

    # Prosperity 4 has one round per log; day values in CSV identify the day.
    # We infer round from the on-disk location of the log (performance/<id>/<id>.log)
    # isn't reliable, so we take the round from the first row's CSV if present,
    # else assume round=2 (current competition round). Extract per day separately.
    # NOTE: activitiesLog rows for Prosperity 4 carry day values like 1 or 2 — the
    # round number itself is not in the CSV. We store under "round_2" by default.
    round_num = payload.get("round", 2)

    # Lazy import to avoid circular deps during package import.
    from src.backtester.trade_xform import synthesize_aggressor_trades

    days = sorted(int(d) for d in prices_df["day"].unique())
    trade_history = payload.get("tradeHistory", []) or []
    # Promote SUBMISSION-involving rows to synthetic BOT_AGGRESSOR so that
    # a new variant can re-intercept the aggressor flow. Bot-bot rows pass
    # through unchanged. Self-SUBMISSION rows (rare) are dropped.
    trade_history = synthesize_aggressor_trades(trade_history)

    # The tradeHistory list doesn't have a `day` field — timestamps are absolute
    # within the day. To split we need the day boundary from the prices CSV.
    # Prosperity log format: each day covers ts 0..999900; trades belong to the
    # day whose row they fall into. We assume trades carry a `day` field OR we
    # partition by ts assuming one day per log. The cleanest handling is to
    # emit one trades CSV per day even if empty.
    extracted: list[tuple[int, int]] = []
    for d in days:
        day_prices = prices_df[prices_df["day"] == d]
        prices_path = out_dir / f"prices_round_{round_num}_day_{d}.csv"
        day_prices.to_csv(prices_path, sep=";", index=False)

        # Partition trades by day via the `day` key if present; else assign all
        # to the single day if only one day is present, else split by ts ranges.
        if trade_history and "day" in trade_history[0]:
            day_trades = [t for t in trade_history if int(t.get("day", d)) == d]
        elif len(days) == 1:
            day_trades = trade_history
        else:
            # Fallback: assign by timestamp ranges within the day.
            ts_lo = day_prices["timestamp"].min()
            ts_hi = day_prices["timestamp"].max()
            day_trades = [
                t for t in trade_history
                if ts_lo <= int(t.get("timestamp", -1)) <= ts_hi
            ]

        trades_path = out_dir / f"trades_round_{round_num}_day_{d}.csv"
        if day_trades:
            tr_df = pd.DataFrame(day_trades)
            # Reorder columns to match canonical schema where possible.
            preferred = ["timestamp", "buyer", "seller", "symbol",
                         "currency", "price", "quantity"]
            cols = [c for c in preferred if c in tr_df.columns] + [
                c for c in tr_df.columns if c not in preferred
            ]
            tr_df = tr_df[cols]
            tr_df.to_csv(trades_path, sep=";", index=False)
        else:
            # Write empty CSV with the canonical header so DataLoader doesn't crash.
            header = "timestamp;buyer;seller;symbol;currency;price;quantity\n"
            trades_path.write_text(header)

        extracted.append((round_num, int(d)))

    return extracted


# --------------------------------------------------------------------------
# Single-variant replay via BacktestEngine
# --------------------------------------------------------------------------

# Per-process extracted-log cache — keyed by log_id, points to a Path that is
# stable for the sweep's lifetime. Cleaned up by the caller via TempDirRegistry.
_EXTRACT_CACHE: dict[str, Path] = {}
_REGISTRY: list[tempfile.TemporaryDirectory] = []


def _extracted_dir(log_id: str, log_path: Path) -> Path:
    """Return (caching) the extracted-dir path for this log."""
    if log_id in _EXTRACT_CACHE:
        return _EXTRACT_CACHE[log_id]
    td = tempfile.TemporaryDirectory(prefix=f"sweep-replay-{log_id}-")
    _REGISTRY.append(td)
    dir_path = Path(td.name)
    extract_portal_log(log_path, dir_path)
    _EXTRACT_CACHE[log_id] = dir_path
    return dir_path


def clear_extract_cache() -> None:
    """Drop all cached temp dirs (TemporaryDirectory cleans up on GC)."""
    _EXTRACT_CACHE.clear()
    _REGISTRY.clear()


def _resolve_log_path(log_id: str, performance_root: Path) -> Path:
    """Accept either a raw id or an existing path; resolve to /<id>/<id>.log."""
    p = Path(log_id)
    if p.is_file():
        return p
    return performance_root / log_id / f"{log_id}.log"


def replay_variant(
    trader_module_name: str,
    log_id: str,
    performance_root: Path | None = None,
) -> StrategyReplayResult:
    """Replay `trader_module_name.Trader()` against portal log `log_id`."""
    # Lazy import to avoid circular dependencies during package import.
    import importlib
    from src.backtester.engine import BacktestEngine
    from src.backtester.event_log import BacktestConfig

    performance_root = performance_root or Path("performance")
    log_path = _resolve_log_path(log_id, performance_root)
    if not log_path.is_file():
        raise FileNotFoundError(f"portal log not found: {log_path}")

    extracted_dir = _extracted_dir(log_id, log_path)

    module = importlib.import_module(trader_module_name)
    importlib.reload(module)

    engine = BacktestEngine(
        BacktestConfig(data_dir=str(extracted_dir), fill_model="intercept")
    )

    t0 = time.time()
    day_breakdown: list[tuple[int, int, dict[str, float]]] = []
    total_by_product: dict[str, float] = {}

    # Discover available (round, day) pairs from the extracted dir
    import re
    pat = re.compile(r"prices_round_(\d+)_day_(-?\d+)\.csv")
    pairs: list[tuple[int, int]] = []
    for f in extracted_dir.iterdir():
        m = pat.match(f.name)
        if m:
            pairs.append((int(m.group(1)), int(m.group(2))))
    pairs.sort()

    for r, d in pairs:
        trader = module.Trader()
        import io as _io
        from contextlib import redirect_stdout
        buf = _io.StringIO()
        with redirect_stdout(buf):
            log = engine.run(trader, round_num=r, day=d)
        final = log.events[-1].pnl if log.events else {}
        day_pnls = {k: float(v) for k, v in final.items()}
        day_breakdown.append((r, d, day_pnls))
        for product, pnl in day_pnls.items():
            total_by_product[product] = total_by_product.get(product, 0.0) + pnl

    wall = time.time() - t0
    return StrategyReplayResult(
        log_id=log_id,
        total_pnl=sum(total_by_product.values()),
        product_pnls=total_by_product,
        day_breakdown=day_breakdown,
        wall_time_seconds=wall,
    )


# --------------------------------------------------------------------------
# Paired-A/B statistics
# --------------------------------------------------------------------------

def compute_paired_stats(variant_pnls: list[float], baseline_pnls: list[float]) -> PairedStats:
    """Paired-sample delta statistics."""
    import math

    if len(variant_pnls) != len(baseline_pnls):
        raise ValueError("variant and baseline pnl lists must have equal length")
    deltas = [v - b for v, b in zip(variant_pnls, baseline_pnls)]
    n = len(deltas)

    if n == 0:
        nan = float("nan")
        return PairedStats(nan, nan, nan, nan, nan, nan, nan, nan, 0)

    mean_delta = sum(deltas) / n
    if n >= 2:
        var = sum((d - mean_delta) ** 2 for d in deltas) / n  # ddof=0
        sd_delta = math.sqrt(var)
    else:
        sd_delta = float("nan")

    if sd_delta == 0 or not math.isfinite(sd_delta) or n < 2:
        paired_SE = float("nan")
        t = float("nan")
    else:
        paired_SE = sd_delta / math.sqrt(n)
        t = mean_delta / paired_SE if paired_SE > 0 else float("nan")

    ci_low = mean_delta - 1.96 * paired_SE if math.isfinite(paired_SE) else float("nan")
    ci_high = mean_delta + 1.96 * paired_SE if math.isfinite(paired_SE) else float("nan")

    return PairedStats(
        mean_delta=mean_delta,
        sd_delta=sd_delta,
        paired_SE=paired_SE,
        ci_low=ci_low,
        ci_high=ci_high,
        t=t,
        min_delta=min(deltas),
        max_delta=max(deltas),
        n=n,
    )


# --------------------------------------------------------------------------
# Ship-gate verdict
# --------------------------------------------------------------------------

def verdict(
    stats: PairedStats,
    ship_t: float = 3.0,
    ship_min_loss: float = 300.0,
) -> tuple[str, str]:
    """Return (verdict, reason).

    Verdict one of: "SHIP", "MARGINAL", "NO-SHIP".
    """
    import math

    if not math.isfinite(stats.mean_delta):
        return "MARGINAL", "mean_delta is NaN"
    if stats.mean_delta <= 0:
        return "NO-SHIP", f"mean_delta={stats.mean_delta:.1f} <= 0"
    if not math.isfinite(stats.t) or stats.n < 2:
        return "MARGINAL", f"insufficient logs (n={stats.n})"
    if stats.t <= ship_t:
        return "MARGINAL", f"t={stats.t:.2f} <= {ship_t}"
    if stats.min_delta < -ship_min_loss:
        return "NO-SHIP", f"min_delta={stats.min_delta:.1f} < -{ship_min_loss}"
    return "SHIP", f"t={stats.t:.2f}, mean={stats.mean_delta:+.1f}, min={stats.min_delta:+.1f}"
