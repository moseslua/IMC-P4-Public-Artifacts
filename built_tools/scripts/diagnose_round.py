"""Auto-detect products in a round's data directory and run the full
Round-1-style diagnostic workflow on each one.

Usage:
    python scripts/diagnose_round.py --round 2
    python scripts/diagnose_round.py --round 2 --day 0

Behaviour:
    1. Scan `data/raw/round-<N>/` for `prices_round_<N>_day_*.csv`
    2. Read the `product` column across all days, collect unique product names
    3. For each product × day, call `scripts/analyze_product.py` (existing)
       to produce `reports/round-<N>/<product-kebab>_day_<d>.md`
    4. Run `scripts/plot_trade_properties.py --all --product <P>` to produce
       `reports/round-<N>/trade-properties/<product-kebab>_*.html` + summary
    5. For pairs of products whose names look basket-like (contain 'BASKET',
       'PICNIC', 'SUITCASE', etc.) OR whose mean price differs by > 10×,
       propose a premium analysis via src/analyzer/basket.py.
    6. Write `reports/round-<N>/summary.md` consolidating findings per product.

Zero config — designed to be run the moment a new round's data drops.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path
from collections import defaultdict

REPO_ROOT = Path(__file__).resolve().parent.parent


def discover_products(data_dir: Path, round_num: int) -> tuple[list[str], list[int]]:
    """Return (product_names, day_numbers) by scanning CSVs."""
    products = set()
    days = []
    pattern = f"prices_round_{round_num}_day_*.csv"
    for csv_path in sorted(data_dir.glob(pattern)):
        # Extract day from filename: prices_round_N_day_<d>.csv
        stem = csv_path.stem
        try:
            day = int(stem.rsplit("_", 1)[-1])
        except ValueError:
            continue
        days.append(day)
        with open(csv_path) as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                p = row.get("product")
                if p:
                    products.add(p)
                # Don't need to scan every row — first ~10 usually cover all products.
                if len(products) > 20:
                    break
    return sorted(products), sorted(set(days))


def run_product_diagnostic(round_num: int, day: int, product: str) -> None:
    """Invoke scripts/analyze_product.py for one (product, day).

    Note: analyze_product.py expects --data-dir to be the parent directory;
    it appends round-<N>/ internally.
    """
    kebab = product.lower().replace("_", "-")
    out_path = REPO_ROOT / "reports" / f"round-{round_num}" / f"{kebab}_day_{day}.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "analyze_product.py"),
        "--round", str(round_num),
        "--day", str(day),
        "--data-dir", "data/raw",
        "--product", product,
        "--out", str(out_path),
    ]
    subprocess.run(cmd, cwd=REPO_ROOT, check=False)


def run_trade_properties(round_num: int, product: str) -> None:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "plot_trade_properties.py"),
        "--round", str(round_num),
        "--product", product,
        "--all",
    ]
    subprocess.run(cmd, cwd=REPO_ROOT, check=False)


def detect_basket_candidates(
    data_dir: Path, round_num: int, products: list[str], days: list[int]
) -> list[str]:
    """Heuristic: products whose name hints at a basket, OR whose mean mid
    is much larger than others (suggesting a weighted-sum relationship)."""
    basket_keywords = ("BASKET", "PICNIC", "SUITCASE", "BUNDLE", "KIT")
    candidates = [p for p in products if any(k in p.upper() for k in basket_keywords)]
    if candidates:
        return candidates

    # Fallback: compute mean mid per product; flag any that's > 5× the median.
    sum_mid: dict[str, float] = defaultdict(float)
    n_mid: dict[str, int] = defaultdict(int)
    for day in days:
        csv_path = data_dir / f"prices_round_{round_num}_day_{day}.csv"
        if not csv_path.exists():
            continue
        with open(csv_path) as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                p = row.get("product")
                bp = row.get("bid_price_1", "")
                ap = row.get("ask_price_1", "")
                if not (p and bp and ap):
                    continue
                try:
                    sum_mid[p] += (int(float(bp)) + int(float(ap))) / 2.0
                    n_mid[p] += 1
                except ValueError:
                    continue
    means = {p: sum_mid[p] / n_mid[p] for p in sum_mid if n_mid[p] > 0}
    if not means:
        return []
    vals = sorted(means.values())
    median = vals[len(vals) // 2]
    return [p for p, m in means.items() if median > 0 and m > 5 * median]


def write_summary(round_num: int, products: list[str], days: list[int],
                  baskets: list[str]) -> None:
    out_dir = REPO_ROOT / "reports" / f"round-{round_num}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.md"
    lines: list[str] = []
    lines.append(f"# Round-{round_num} — product diagnostic rollup")
    lines.append("")
    lines.append(
        f"Auto-generated by `scripts/diagnose_round.py` from "
        f"`data/raw/round-{round_num}/`. "
        f"Days scanned: `{days}`. Products detected: `{products}`."
    )
    lines.append("")
    lines.append("## Per-product per-day diagnostics")
    lines.append("")
    for product in products:
        kebab = product.lower().replace("_", "-")
        lines.append(f"### {product}")
        lines.append("")
        for day in days:
            path = f"reports/round-{round_num}/{kebab}_day_{day}.md"
            lines.append(f"- Day {day}: [`{path}`](./{kebab}_day_{day}.md)")
        tp_summary = f"reports/round-{round_num}/trade-properties/{kebab}_summary.md"
        lines.append(f"- Trade properties: [`{tp_summary}`](./trade-properties/{kebab}_summary.md)")
        lines.append("")

    if baskets:
        lines.append("## Basket candidates (auto-flagged)")
        lines.append("")
        for b in baskets:
            lines.append(f"- `{b}` — likely a composite product. Run premium analysis via `src/analyzer/basket.py`.")
        lines.append("")

    lines.append("## Suggested next steps")
    lines.append("")
    lines.append("1. Read each per-day diagnostic for archetype classification (static / drift / MR).")
    lines.append(
        "2. If basket candidates exist, build a `Basket` spec in "
        "`src/analyzer/basket.py` and compute `premium_series` for each day."
    )
    lines.append(
        "3. Identify which products are mean-reverting (use `compute_acf` + "
        "`variance_ratio_test`) vs trending (linear fit slope / daily std)."
    )
    lines.append(
        "4. Draft an openspec change (e.g. `round-2-onboarding`) with the "
        "archetype assignments and strategy-selection plan."
    )
    lines.append(
        "5. Copy a handler from `strategies/handlers/_new_product_template.py` "
        "into `strategies/round1_combined_submit.py` for each new product."
    )
    summary_path.write_text("\n".join(lines) + "\n")
    print(f"wrote {summary_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--day", type=int, default=None,
                        help="Restrict diagnostics to one day (default: all days)")
    parser.add_argument("--skip-trade-properties", action="store_true",
                        help="Skip the heavier Plotly HTML generation step")
    args = parser.parse_args()

    data_dir = REPO_ROOT / "data" / "raw" / f"round-{args.round}"
    if not data_dir.exists():
        print(f"ERROR: {data_dir} not found. Drop Round-{args.round} CSVs there first.",
              file=sys.stderr)
        return 1

    products, days = discover_products(data_dir, args.round)
    if not products:
        print(f"ERROR: no products found in {data_dir}", file=sys.stderr)
        return 1

    target_days = [args.day] if args.day is not None else days
    print(f"Round {args.round}: found {len(products)} products × {len(target_days)} days")
    print(f"  products: {products}")
    print(f"  days: {target_days}")
    print()

    baskets = detect_basket_candidates(data_dir, args.round, products, target_days)
    if baskets:
        print(f"  basket candidates: {baskets}")
        print()

    for product in products:
        for day in target_days:
            print(f"  analyze {product} day {day} ...", flush=True)
            run_product_diagnostic(args.round, day, product)
        if not args.skip_trade_properties:
            print(f"  trade-properties {product} ...", flush=True)
            run_trade_properties(args.round, product)

    write_summary(args.round, products, target_days, baskets)
    return 0


if __name__ == "__main__":
    sys.exit(main())
