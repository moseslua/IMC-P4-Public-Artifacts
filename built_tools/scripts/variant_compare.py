"""Variant-compare leaderboard harness.

One-shot command: take one or more variant names (or a glob) and
produce a markdown + CSV + HTML leaderboard comparing each against a
baseline. Resolves local runs from `backtests/local/<variant>/` via
the shared `_variant_lib.find_cached_local_run`, runs missing ones
on-demand (default), and (when present) annotates each row with the
portal PnL pulled from `backtests/portal/<round>/<id>/probe_summary.json`.

Usage:
    # Compare two variants against the default baseline
    python scripts/variant_compare.py combined_candidate_a combined_candidate_b

    # Glob across a family
    python scripts/variant_compare.py 'combined_candidate_*'

    # Custom baseline + multi-day
    python scripts/variant_compare.py \\
        --baseline combined_probe_baseline \
        --days 2:-1,2:0,2:1 \\
        combined_candidate_a

    # Read-only mode: skip variants that aren't cached
    python scripts/variant_compare.py --no-run-missing combined_*

Governed by: openspec/specs/variant-compare-harness/.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts._variant_lib import (  # noqa: E402
    find_cached_local_run,
    resolve_portal_traces_for_variant,
)

STRATEGIES_GEN = _REPO_ROOT / "strategies" / "generated"
OUT_ROOT = _REPO_ROOT / "backtests" / "derived" / "variant-compare"
DEFAULT_BASELINE = "combined_baseline"
DEFAULT_DAYS = "2:0"


def _display_path(p: Path) -> str:
    """Render a path relative to the repo root when possible, else absolute."""
    try:
        return str(p.relative_to(_REPO_ROOT))
    except ValueError:
        return str(p)


def _git_hash() -> str:
    """Mirror src.persistence._git_hash — short hash + `-dirty` suffix."""
    try:
        h = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, text=True, cwd=_REPO_ROOT,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    try:
        dirty = subprocess.call(
            ["git", "diff", "--quiet"],
            stderr=subprocess.DEVNULL, cwd=_REPO_ROOT,
        )
        if dirty != 0:
            h += "-dirty"
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    return h


def _parse_days(spec: str) -> list[tuple[int, int]]:
    """Parse `2:0,2:1,1:-1` → `[(2,0),(2,1),(1,-1)]`."""
    pairs: list[tuple[int, int]] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        r, d = tok.split(":")
        pairs.append((int(r), int(d)))
    return pairs


def _expand_variants(patterns: list[str]) -> list[str]:
    """Expand globs or literal names against `strategies/generated/*.py`."""
    out: list[str] = []
    seen: set[str] = set()
    for pat in patterns:
        if "*" in pat or "?" in pat:
            matches = sorted(STRATEGIES_GEN.glob(f"{pat}.py"))
            if not matches:
                raise SystemExit(f"error: glob '{pat}' matched no files in {STRATEGIES_GEN}/")
            for m in matches:
                name = m.stem
                if name not in seen:
                    seen.add(name)
                    out.append(name)
        else:
            # literal name; strip `.py` if provided
            name = pat[:-3] if pat.endswith(".py") else pat
            if name not in seen:
                seen.add(name)
                out.append(name)
    return out


def _run_local_backtest(
    variant_id: str, days: list[tuple[int, int]],
    capture_detail: bool = False,
) -> list[Path]:
    """Run the strategy across requested (round, day) pairs; return run dirs."""
    from src.backtester.engine import BacktestEngine
    from src.backtester.event_log import BacktestConfig
    from src.persistence import save_run

    strategy_path = STRATEGIES_GEN / f"{variant_id}.py"
    if not strategy_path.is_file():
        # Could also live at strategies/ root or under archive/
        for alt in (
            _REPO_ROOT / "strategies" / f"{variant_id}.py",
            *_REPO_ROOT.glob(f"strategies/archive/**/{variant_id}.py"),
        ):
            if alt.is_file():
                strategy_path = alt
                break
        else:
            raise FileNotFoundError(f"strategy not found for variant {variant_id}")

    # Import Trader from the strategy file
    import importlib.util
    spec = importlib.util.spec_from_file_location(variant_id, strategy_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {strategy_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    trader_cls = getattr(mod, "Trader")

    run_dirs: list[Path] = []
    for round_num, day in days:
        # Map (round, day) → tutorial-data for R0, data/raw/round-<N> for
        # R1+. Falls back to the default tutorial-data dir for rounds we
        # don't have explicit data roots for.
        per_round_dir = _REPO_ROOT / "data" / "raw" / f"round-{round_num}"
        data_dir = str(per_round_dir) if per_round_dir.is_dir() else "tutorial-data"
        config = BacktestConfig(fill_model="intercept", data_dir=data_dir)
        logging.info("running %s on R%dD%d (data=%s) ...",
                     variant_id, round_num, day, data_dir)
        engine = BacktestEngine(config)
        event_log = engine.run(trader_cls(), round_num, day)
        if not event_log.events:
            logging.warning("no events for %s R%dD%d", variant_id, round_num, day)
            continue
        run_dir = save_run(
            event_log,
            strategy_path=str(strategy_path),
            strategy_name=variant_id,
            round_num=round_num,
            day=day,
            config={"fill_model": config.fill_model},
            capture_detail=capture_detail,
        )
        run_dirs.append(run_dir)
    return run_dirs


def _gather_variant_row(
    variant_id: str, days: list[tuple[int, int]], run_missing: bool,
    capture_detail: bool = False,
) -> dict[str, Any] | None:
    """Collect a single row of the leaderboard for one variant.

    Returns None when the variant has no data and run_missing is False.
    """
    git_hash = _git_hash()
    local_runs: list[Path] = []
    need_run = False
    for round_num, day in days:
        # Caching per (round, day): we re-use a cached run only if its meta
        # matches the requested (round, day).
        cache = find_cached_local_run(variant_id, git_hash)
        if cache is not None:
            try:
                meta = json.loads((cache / "meta.json").read_text())
            except (json.JSONDecodeError, OSError):
                meta = {}
            if meta.get("round") == round_num and meta.get("day") == day:
                local_runs.append(cache)
                continue
        need_run = True

    if need_run:
        if not run_missing:
            logging.warning("skipping %s: cache incomplete and --no-run-missing", variant_id)
            return None
        logging.info("cache miss for %s; running local backtest across %s", variant_id, days)
        try:
            local_runs = _run_local_backtest(variant_id, days, capture_detail=capture_detail)
        except Exception as e:  # noqa: BLE001
            logging.error("failed to run %s: %s", variant_id, e)
            return None

    if not local_runs:
        return None

    # Aggregate across local runs
    per_day_pnl: dict[str, float] = {}
    per_product_pnl: dict[str, float] = {}
    num_fills = 0
    git_hashes: set[str] = set()
    for run_dir in local_runs:
        try:
            meta = json.loads((run_dir / "meta.json").read_text())
        except (json.JSONDecodeError, OSError):
            continue
        day_key = f"R{meta.get('round')}D{meta.get('day')}"
        total_pnl = meta.get("total_pnl", {})
        per_day_pnl[day_key] = sum(total_pnl.values())
        for p, v in total_pnl.items():
            per_product_pnl[p] = per_product_pnl.get(p, 0.0) + v
        num_fills += meta.get("num_fills", 0)
        if meta.get("git_hash"):
            git_hashes.add(meta["git_hash"])

    # Portal PnL aggregate
    portal_pnl: float | None = None
    for trace_dir in resolve_portal_traces_for_variant(variant_id):
        probe = trace_dir / "probe_summary.json"
        if not probe.is_file():
            continue
        try:
            summary = json.loads(probe.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        # probe_summary format varies; try common keys
        v = (summary.get("total_pnl")
             or summary.get("pnl")
             or summary.get("totalPnl"))
        if isinstance(v, (int, float)):
            portal_pnl = (portal_pnl or 0.0) + float(v)

    return {
        "variant": variant_id,
        "total_pnl": sum(per_day_pnl.values()),
        "per_day_pnl": per_day_pnl,
        "per_product_pnl": per_product_pnl,
        "num_fills": num_fills,
        "git_hash": ",".join(sorted(git_hashes)) or "unknown",
        "portal_pnl": portal_pnl,
        "run_dirs": [str(p) for p in local_runs],
    }


def _write_leaderboard_md(
    out_dir: Path, rows: list[dict], baseline_id: str,
) -> Path:
    path = out_dir / "leaderboard.md"
    baseline_pnl = next((r["total_pnl"] for r in rows if r["variant"] == baseline_id), 0.0)

    # Sort: baseline pinned first, others by delta descending
    non_baseline = [r for r in rows if r["variant"] != baseline_id]
    non_baseline.sort(key=lambda r: r["total_pnl"] - baseline_pnl, reverse=True)
    baseline_row = next((r for r in rows if r["variant"] == baseline_id), None)
    ordered = ([baseline_row] if baseline_row else []) + non_baseline

    lines = [
        "# Variant compare leaderboard",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} · "
        f"baseline: `{baseline_id}`",
        "",
        "| variant | total_pnl | delta_vs_baseline | portal_pnl | per_day_pnl | per_product_pnl | num_fills | git_hash |",
        "| --- | ---: | ---: | ---: | --- | --- | ---: | --- |",
    ]
    for r in ordered:
        delta = r["total_pnl"] - baseline_pnl
        portal = f"{r['portal_pnl']:+.2f}" if r["portal_pnl"] is not None else "—"
        lines.append(
            f"| `{r['variant']}` "
            f"| {r['total_pnl']:+.2f} "
            f"| {delta:+.2f} "
            f"| {portal} "
            f"| `{json.dumps(r['per_day_pnl'])}` "
            f"| `{json.dumps(r['per_product_pnl'])}` "
            f"| {r['num_fills']} "
            f"| `{r['git_hash']}` |"
        )
    path.write_text("\n".join(lines) + "\n")
    return path


def _write_leaderboard_csv(
    out_dir: Path, rows: list[dict], baseline_id: str,
) -> Path:
    path = out_dir / "leaderboard.csv"
    baseline_pnl = next((r["total_pnl"] for r in rows if r["variant"] == baseline_id), 0.0)
    non_baseline = [r for r in rows if r["variant"] != baseline_id]
    non_baseline.sort(key=lambda r: r["total_pnl"] - baseline_pnl, reverse=True)
    baseline_row = next((r for r in rows if r["variant"] == baseline_id), None)
    ordered = ([baseline_row] if baseline_row else []) + non_baseline

    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "variant", "total_pnl", "delta_vs_baseline", "portal_pnl",
            "per_day_pnl", "per_product_pnl", "num_fills", "git_hash",
        ])
        for r in ordered:
            delta = r["total_pnl"] - baseline_pnl
            w.writerow([
                r["variant"],
                f"{r['total_pnl']:.4f}",
                f"{delta:+.4f}",
                f"{r['portal_pnl']:.4f}" if r["portal_pnl"] is not None else "",
                json.dumps(r["per_day_pnl"]),
                json.dumps(r["per_product_pnl"]),
                r["num_fills"],
                r["git_hash"],
            ])
    return path


def _write_pnl_curves(out_dir: Path, rows: list[dict]) -> Path | None:
    """Plotly overlay of cumulative PnL from each variant's events.parquet."""
    try:
        import pandas as pd
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        logging.warning("plotly/pandas not available; skipping pnl_curves.html")
        return None

    # Collect series: {(day_key, variant): Series}
    series: dict[tuple[str, str], pd.Series] = {}
    day_keys: list[str] = []
    for r in rows:
        for run_rel in r.get("run_dirs", []):
            run_dir = Path(run_rel)
            meta_path = run_dir / "meta.json"
            if not meta_path.is_file():
                continue
            meta = json.loads(meta_path.read_text())
            day_key = f"R{meta.get('round')}D{meta.get('day')}"
            if day_key not in day_keys:
                day_keys.append(day_key)
            parquet = run_dir / "events.parquet"
            csv_path = run_dir / "events.csv"
            if parquet.is_file():
                df = pd.read_parquet(parquet)
            elif csv_path.is_file():
                df = pd.read_csv(csv_path)
            else:
                continue
            if "timestamp" not in df.columns or "pnl" not in df.columns:
                continue
            # Sum pnl across products per timestamp
            by_ts = df.groupby("timestamp")["pnl"].sum().sort_index()
            series[(day_key, r["variant"])] = by_ts

    if not series:
        logging.warning("no events.parquet data to plot")
        return None

    fig = make_subplots(rows=1, cols=len(day_keys),
                        subplot_titles=day_keys, shared_yaxes=True)
    variants = sorted({k[1] for k in series})
    palette = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
        "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    ]
    for i, day_key in enumerate(day_keys, start=1):
        for j, v in enumerate(variants):
            s = series.get((day_key, v))
            if s is None:
                continue
            fig.add_trace(
                go.Scatter(
                    x=s.index, y=s.values, mode="lines",
                    name=v, legendgroup=v,
                    line=dict(color=palette[j % len(palette)]),
                    showlegend=(i == 1),
                ),
                row=1, col=i,
            )
    fig.update_layout(
        title_text="Cumulative PnL by variant, faceted by (round, day)",
        height=500, width=max(400, 320 * len(day_keys)),
    )
    out = out_dir / "pnl_curves.html"
    fig.write_html(str(out))
    return out


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s: %(message)s",
    )
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("variants", nargs="+",
                    help="Variant names (e.g. combined_candidate_a) or globs "
                        "(e.g. combined_candidate_*).")
    p.add_argument("--baseline", default=DEFAULT_BASELINE,
                   help=f"Baseline variant ID (default: {DEFAULT_BASELINE}).")
    p.add_argument("--days", default=DEFAULT_DAYS,
                    help=f"Comma-separated round:day pairs (compat default: {DEFAULT_DAYS}).")
    p.add_argument("--run-missing", dest="run_missing",
                   action="store_true", default=True,
                   help="Run local backtest on cache miss (default: True).")
    p.add_argument("--no-run-missing", dest="run_missing", action="store_false",
                   help="Skip uncached variants instead of running.")
    p.add_argument("--out-dir", default=None,
                   help="Output directory (default: backtests/derived/variant-compare/<ts>/).")
    p.add_argument("--capture-detail", action="store_true",
                   help="Persist orderbook.parquet + market_trades.parquet on "
                        "on-demand runs (default: False, for sweep leanness). "
                        "Enable when generating runs for the v2 dashboard.")
    args = p.parse_args(argv)

    try:
        days = _parse_days(args.days)
    except ValueError as e:
        print(f"error: bad --days value ({e})", file=sys.stderr)
        return 2
    if not days:
        print("error: --days must specify at least one round:day pair", file=sys.stderr)
        return 2

    try:
        variants = _expand_variants(args.variants)
    except SystemExit:
        raise
    if args.baseline not in variants:
        variants.insert(0, args.baseline)

    out_dir = (Path(args.out_dir) if args.out_dir
               else OUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.info("writing leaderboard to %s", _display_path(out_dir))

    rows: list[dict] = []
    for v in variants:
        row = _gather_variant_row(v, days, args.run_missing,
                                  capture_detail=args.capture_detail)
        if row is not None:
            rows.append(row)

    if not rows:
        print("error: no variants produced data", file=sys.stderr)
        return 2

    md = _write_leaderboard_md(out_dir, rows, args.baseline)
    csv_path = _write_leaderboard_csv(out_dir, rows, args.baseline)
    html = _write_pnl_curves(out_dir, rows)

    print(f"\nwrote {_display_path(md)}")
    print(f"wrote {_display_path(csv_path)}")
    if html:
        print(f"wrote {_display_path(html)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
