"""Replay a `--submit` strategy and a `--shipped` baseline against each
portal zip with `run_id > --cutoff`, producing paired per-zip PnL deltas.

For every matching zip in performance/:
  1. Extract <id>.log (portal's JSON with activitiesLog + tradeHistory)
  2. Convert to local CSVs via extract_portal_log() — which post-§B promotes
     SUBMISSION rows to synthetic BOT_AGGRESSOR so interception counterfactuals
     are trustworthy for ADDITIVE changes.
  3. Run both strategies per (round, day) extracted
  4. Record per-product final PnL, deltas, and aggregate distribution

IMPORTANT — counterfactual scope (post-§B):
    The synthesize_aggressor_trades transform makes this tool trustworthy
    for *additive* variants (new variant intercepts MORE flow at similar or
    tighter price levels). For *subtractive* variants (new variant removes
    quoting at a price the shipped run used), the aggressor bot that hit us
    would have been re-routed to another bot — we can't simulate that. The
    reported delta in that regime is an *upper bound* on lift, not a ground
    truth.

Defaults remain pinned to the last Round 2 comparison pair for backward
compatibility only. For current-round use, pass explicit `--shipped`,
`--submit`, `--cutoff`, and `--products` values.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.backtester.engine import BacktestEngine
from src.backtester.event_log import BacktestConfig
from src.backtester.reconcile.portal_replay import extract_portal_log


REPO = Path(__file__).resolve().parent.parent
PERF_DEFAULT = REPO / "performance"

# Back-compat Round 2 defaults — override via CLI for current-round usage.
DEFAULT_CUTOFF = 270794
DEFAULT_SHIPPED = REPO / "strategies" / "r2_shipped_moses.py"
DEFAULT_SUBMIT = REPO / "strategies" / "r2_best_unshipped_wall_fv.py"
DEFAULT_PRODUCTS = ["ASH_COATED_OSMIUM", "INTARIAN_PEPPER_ROOT"]


def load_trader(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem + str(id(path)), path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m.Trader()


def final_pnl(log, product: str) -> float:
    if not log.events:
        return 0.0
    last = log.events[-1].pnl
    return float(last.get(product, 0.0))


def replay_one_zip(
    zip_path: Path,
    strategy_paths: list[Path],
    products: list[str],
) -> dict[str, dict[str, float]] | None:
    """Return {strategy_stem: {product: pnl, ..., total, days}} or None on failure."""
    try:
        with zipfile.ZipFile(zip_path) as z:
            log_names = [n for n in z.namelist() if n.endswith(".log")]
            if not log_names:
                return None
            log_content = z.read(log_names[0])
    except Exception as e:
        print(f"[err] {zip_path.name}: unzip {e}", file=sys.stderr)
        return None

    with tempfile.TemporaryDirectory(prefix=f"replay-{zip_path.stem}-") as td:
        log_file = Path(td) / "portal.log"
        log_file.write_bytes(log_content)
        extracted = Path(td) / "extracted"
        try:
            pairs = extract_portal_log(log_file, extracted)
        except Exception as e:
            print(f"[err] {zip_path.name}: extract {e}", file=sys.stderr)
            return None

        if not pairs:
            return None

        out: dict[str, dict[str, float]] = {}
        for strat in strategy_paths:
            per_product: dict[str, float] = {p: 0.0 for p in products}
            days = 0
            real = sys.stdout
            try:
                for (r, d) in pairs:
                    trader = load_trader(strat)
                    sys.stdout = io.StringIO()
                    engine = BacktestEngine(
                        BacktestConfig(fill_model="intercept", data_dir=str(extracted))
                    )
                    log = engine.run(trader, round_num=r, day=d)
                    sys.stdout = real
                    for p in products:
                        per_product[p] += final_pnl(log, p)
                    days += 1
            except Exception as e:
                sys.stdout = real
                print(f"[err] {zip_path.name} / {strat.name}: {e}", file=sys.stderr)
                return None
            entry: dict[str, float] = dict(per_product)
            entry["total"] = sum(per_product.values())
            entry["days"] = float(days)
            out[strat.stem] = entry
        return out


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--shipped", type=Path, default=DEFAULT_SHIPPED,
                   help=f"Baseline (shipped) strategy path (compat default: {DEFAULT_SHIPPED.name}).")
    p.add_argument("--submit", type=Path, default=DEFAULT_SUBMIT,
                   help=f"Variant (submit) strategy path (compat default: {DEFAULT_SUBMIT.name}).")
    p.add_argument("--cutoff", type=int, default=DEFAULT_CUTOFF,
                   help=f"Replay only zips with run_id > cutoff (compat default: {DEFAULT_CUTOFF}).")
    p.add_argument("--products", nargs="+", default=DEFAULT_PRODUCTS,
                   help=f"Product symbols to report (compat default: {' '.join(DEFAULT_PRODUCTS)}).")
    p.add_argument("--perf-dir", type=Path, default=PERF_DEFAULT,
                   help=f"directory containing portal zips (default: {PERF_DEFAULT})")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    zips = sorted(args.perf_dir.glob("*.zip"))
    target_zips = []
    for z in zips:
        try:
            if int(z.stem) > args.cutoff:
                target_zips.append(z)
        except ValueError:
            continue
    print(f"[start] {len(target_zips)} zips with id > {args.cutoff}", file=sys.stderr)
    print(f"[config] shipped={args.shipped.name}  submit={args.submit.name}  "
          f"products={args.products}", file=sys.stderr)

    t0 = time.time()
    results: list[tuple[str, dict]] = []
    for i, zp in enumerate(target_zips, start=1):
        r = replay_one_zip(zp, [args.shipped, args.submit], args.products)
        if r is None:
            continue
        results.append((zp.stem, r))
        if i % 5 == 0 or i == len(target_zips):
            print(f"[progress] {i}/{len(target_zips)} zips ({time.time() - t0:.0f}s)",
                  file=sys.stderr)

    print(f"\n=== Portal-log replay: {len(results)} zips processed ===\n")
    header_cols = ["run_id", "days"]
    for p in args.products:
        # Short label: first 3 letters of the product symbol (OSM / PEP / etc.)
        short = p.split("_")[-1][:3].upper() if "_" in p else p[:3].upper()
        header_cols.extend([f"sh {short}", f"su {short}"])
    for p in args.products:
        short = p.split("_")[-1][:3].upper() if "_" in p else p[:3].upper()
        header_cols.append(f"Δ{short}")
    header_cols.append("ΔTOT")
    print(" ".join(f"{c:>10}" for c in header_cols))
    print("-" * (11 * len(header_cols)))

    per_product_deltas: dict[str, list[float]] = {p: [] for p in args.products}
    deltas_tot: list[float] = []
    for rid, r in results:
        sh = r[args.shipped.stem]
        su = r[args.submit.stem]
        row_cells = [rid, f"{int(sh['days'])}"]
        for p in args.products:
            row_cells.extend([f"{sh[p]:+.0f}", f"{su[p]:+.0f}"])
        d_tot = 0.0
        for p in args.products:
            d = su[p] - sh[p]
            per_product_deltas[p].append(d)
            row_cells.append(f"{d:+.0f}")
            d_tot += d
        deltas_tot.append(d_tot)
        row_cells.append(f"{d_tot:+.0f}")
        print(" ".join(f"{c:>10}" for c in row_cells))

    n = len(deltas_tot)
    print("-" * (11 * len(header_cols)))
    print()
    if n >= 2:
        print(f"=== Distribution (n={n}) ===")
        for p in args.products:
            d = per_product_deltas[p]
            print(f"Δ{p}: mean=${mean(d):+.1f}  std=${stdev(d):.1f}  "
                  f"min=${min(d):+.1f}  max=${max(d):+.1f}")
        print(f"ΔTOTAL: mean=${mean(deltas_tot):+.1f}  std=${stdev(deltas_tot):.1f}  "
              f"min=${min(deltas_tot):+.1f}  max=${max(deltas_tot):+.1f}")
        pos = sum(1 for d in deltas_tot if d > 0)
        print(f"\nZips where SUBMIT > shipped: {pos}/{n} ({100*pos/n:.0f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
