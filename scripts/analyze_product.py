"""Fast product diagnostic for new Prosperity rounds.

Loads price/trade CSVs and produces a per-product report:
- Spread distribution, book level structure
- Autocorrelation, variance ratio (mean-reversion detection)
- OBI predictive power
- Bot flow patterns
- Fair value method recommendation

Usage:
    python scripts/analyze_product.py --round 0 --day -1
    python scripts/analyze_product.py --round 1 --day 0 --data-dir data/raw/round-1
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def load_prices(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f, delimiter=";"))


def load_trades(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f, delimiter=";"))


def analyze_product(product: str, rows: list[dict], trades: list[dict]) -> dict:
    """Compute all diagnostics for a single product."""
    report: dict = {"product": product}

    # --- Book structure ---
    mids = []
    spreads = []
    n_levels_bid = []
    n_levels_ask = []
    l1_vol_bid = []
    l2_vol_bid = []
    l1_vol_ask = []
    l2_vol_ask = []

    for r in rows:
        bp1 = r.get("bid_price_1", "")
        ap1 = r.get("ask_price_1", "")
        if not bp1 or not ap1:
            continue

        b1 = int(float(bp1))
        a1 = int(float(ap1))
        mids.append((b1 + a1) / 2.0)
        spreads.append(a1 - b1)
        l1_vol_bid.append(int(float(r.get("bid_volume_1", 0) or 0)))
        l1_vol_ask.append(int(float(r.get("ask_volume_1", 0) or 0)))

        nlb, nla = 1, 1
        bv2, av2 = 0, 0
        if r.get("bid_price_2", ""):
            nlb = 2
            bv2 = int(float(r.get("bid_volume_2", 0) or 0))
        if r.get("ask_price_2", ""):
            nla = 2
            av2 = int(float(r.get("ask_volume_2", 0) or 0))
        if r.get("bid_price_3", ""):
            nlb = 3
        if r.get("ask_price_3", ""):
            nla = 3

        n_levels_bid.append(nlb)
        n_levels_ask.append(nla)
        l2_vol_bid.append(bv2)
        l2_vol_ask.append(av2)

    if not mids:
        report["error"] = "No valid price data"
        return report

    n = len(mids)

    # --- Spread distribution ---
    spread_dist = Counter(spreads)
    report["spread_mean"] = sum(spreads) / n
    report["spread_dist"] = dict(sorted(spread_dist.items()))

    # --- Price range ---
    report["mid_min"] = min(mids)
    report["mid_max"] = max(mids)
    report["mid_range"] = max(mids) - min(mids)

    # --- Static detection ---
    mid_counter = Counter(mids)
    most_common_mid, most_common_count = mid_counter.most_common(1)[0]
    report["static_pct"] = most_common_count / n
    report["is_static"] = report["static_pct"] > 0.95

    # --- Autocorrelation ---
    returns = [mids[i + 1] - mids[i] for i in range(n - 1)]
    mean_ret = sum(returns) / len(returns)
    var_ret = sum((r - mean_ret) ** 2 for r in returns) / len(returns)

    ac = {}
    for lag in range(1, 11):
        if lag >= len(returns):
            break
        cov = sum((returns[i] - mean_ret) * (returns[i + lag] - mean_ret)
                  for i in range(len(returns) - lag)) / (len(returns) - lag)
        ac[lag] = cov / var_ret if var_ret > 0 else 0
    report["autocorrelation"] = ac

    # --- Variance ratio ---
    vr = {}
    for k in [2, 5, 10]:
        if k >= n:
            break
        k_returns = [mids[i + k] - mids[i] for i in range(n - k)]
        var_k = sum(r ** 2 for r in k_returns) / len(k_returns)
        vr[k] = var_k / (k * var_ret) if var_ret > 0 else 0
    report["variance_ratio"] = vr

    # --- OBI predictive power ---
    obi_ret_pairs = []
    for i in range(n - 1):
        r = rows[i]
        bv1 = int(float(r.get("bid_volume_1", 0) or 0))
        av1 = int(float(r.get("ask_volume_1", 0) or 0))
        bv2 = int(float(r.get("bid_volume_2", 0) or 0))
        av2 = int(float(r.get("ask_volume_2", 0) or 0))
        total_bid = bv1 + bv2
        total_ask = av1 + av2
        if total_bid + total_ask == 0:
            continue
        obi = (total_bid - total_ask) / (total_bid + total_ask)
        ret = mids[i + 1] - mids[i] if i + 1 < len(mids) else 0
        obi_ret_pairs.append((obi, ret))

    if len(obi_ret_pairs) > 10:
        n_obi = len(obi_ret_pairs)
        m_obi = sum(p[0] for p in obi_ret_pairs) / n_obi
        m_ret2 = sum(p[1] for p in obi_ret_pairs) / n_obi
        cov = sum((p[0] - m_obi) * (p[1] - m_ret2) for p in obi_ret_pairs) / n_obi
        v_obi = sum((p[0] - m_obi) ** 2 for p in obi_ret_pairs) / n_obi
        v_ret2 = sum((p[1] - m_ret2) ** 2 for p in obi_ret_pairs) / n_obi
        report["obi_corr"] = cov / (v_obi ** 0.5 * v_ret2 ** 0.5) if v_obi > 0 and v_ret2 > 0 else 0
    else:
        report["obi_corr"] = None

    # --- Book level structure ---
    report["avg_bid_levels"] = sum(n_levels_bid) / n
    report["avg_ask_levels"] = sum(n_levels_ask) / n
    report["avg_l1_bid_vol"] = sum(l1_vol_bid) / n
    report["avg_l2_bid_vol"] = sum(l2_vol_bid) / n if l2_vol_bid else 0
    report["avg_l1_ask_vol"] = sum(l1_vol_ask) / n
    report["avg_l2_ask_vol"] = sum(l2_vol_ask) / n if l2_vol_ask else 0
    report["l2_dominant"] = report["avg_l2_bid_vol"] > report["avg_l1_bid_vol"] * 1.5

    # --- Bot trade flow ---
    product_trades = [t for t in trades if t.get("symbol") == product]
    report["total_trades"] = len(product_trades)
    if product_trades:
        qtys = [int(t["quantity"]) for t in product_trades]
        report["trade_avg_qty"] = sum(qtys) / len(qtys)
        report["trade_max_qty"] = max(qtys)

        # Flow by distance from mid
        flow_offsets = []
        mid_by_ts = {int(rows[i].get("timestamp", 0)): mids[i] for i in range(len(mids))}
        for t in product_trades:
            ts = int(t["timestamp"])
            mid = mid_by_ts.get(ts)
            if mid is not None:
                flow_offsets.append(abs(float(t["price"]) - mid))
        if flow_offsets:
            report["flow_avg_offset"] = sum(flow_offsets) / len(flow_offsets)

    # --- FV recommendation ---
    if report["is_static"]:
        report["fv_recommendation"] = f"fixed at {most_common_mid}"
    elif report.get("l2_dominant"):
        report["fv_recommendation"] = "L2 wall_mid"
    else:
        report["fv_recommendation"] = "simple mid"

    # --- Strategy recommendation ---
    ac1 = ac.get(1, 0)
    if report["is_static"]:
        report["strategy"] = "penny-improve MM + take at FV (EMERALDS-type)"
    elif ac1 < -0.2:
        report["strategy"] = "penny-improve MM with raw mid/L2 wall_mid (mean-reverting)"
    else:
        report["strategy"] = "penny-improve MM with EMA smoothing (trending/random walk)"

    return report


def print_report(report: dict, file=None) -> None:
    """Pretty-print a product diagnostic report.

    If `file` is given, writes there instead of stdout. Output is
    deterministic for a given report dict (inputs processed in insertion
    order; dict/Counter iteration is insertion-ordered in Py3.7+).
    """
    def out(s: str = "") -> None:
        print(s, file=file)

    p = report["product"]
    out(f"\n{'=' * 60}")
    out(f"  PRODUCT: {p}")
    out(f"{'=' * 60}")

    if "error" in report:
        out(f"  ERROR: {report['error']}")
        return

    # Type classification
    if report["is_static"]:
        ptype = f"STATIC (mid={report['mid_min']:.0f}, {report['static_pct']*100:.0f}% constant)"
    else:
        ac1 = report["autocorrelation"].get(1, 0)
        vr10 = report["variance_ratio"].get(10, 0)
        if ac1 < -0.2:
            ptype = f"DYNAMIC mean-reverting (AC1={ac1:.3f}, VR10={vr10:.3f})"
        elif ac1 > 0.1:
            ptype = f"DYNAMIC trending (AC1={ac1:.3f}, VR10={vr10:.3f})"
        else:
            ptype = f"DYNAMIC random-walk (AC1={ac1:.3f}, VR10={vr10:.3f})"

    out(f"  Type: {ptype}")
    out(f"  Price range: {report['mid_min']:.0f} — {report['mid_max']:.0f} (range={report['mid_range']:.0f})")
    out(f"  Spread: mean={report['spread_mean']:.1f}, dist={report['spread_dist']}")
    out(f"  Autocorrelation: {report['autocorrelation']}")
    out(f"  Variance ratio: {report['variance_ratio']}")

    # Book structure
    out(f"  Book levels: bid={report['avg_bid_levels']:.1f}, ask={report['avg_ask_levels']:.1f}")
    out(f"  L1 vol: bid={report['avg_l1_bid_vol']:.0f}, ask={report['avg_l1_ask_vol']:.0f}")
    out(f"  L2 vol: bid={report['avg_l2_bid_vol']:.0f}, ask={report['avg_l2_ask_vol']:.0f} {'(DOMINANT)' if report.get('l2_dominant') else ''}")

    # Signals
    if report.get("obi_corr") is not None:
        strength = "STRONG" if abs(report["obi_corr"]) > 0.3 else "weak" if abs(report["obi_corr"]) > 0.1 else "none"
        out(f"  OBI → return: {report['obi_corr']:.3f} ({strength})")

    # Flow
    if report.get("total_trades"):
        out(f"  Bot trades: {report['total_trades']}, avg_qty={report.get('trade_avg_qty', 0):.1f}, max={report.get('trade_max_qty', 0)}")
        if report.get("flow_avg_offset"):
            out(f"  Flow avg offset from mid: {report['flow_avg_offset']:.1f} ticks")

    # Recommendations
    out(f"\n  FV method: {report['fv_recommendation']}")
    out(f"  Strategy:  {report['strategy']}")


def main():
    parser = argparse.ArgumentParser(description="Product diagnostic for Prosperity rounds")
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--day", type=int, required=True)
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument(
        "--product",
        default=None,
        help="Only analyze this product (e.g. ASH_COATED_OSMIUM). Default: all products.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Write report to this file instead of stdout.",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir) / f"round-{args.round}"
    price_file = data_dir / f"prices_round_{args.round}_day_{args.day}.csv"
    trade_file = data_dir / f"trades_round_{args.round}_day_{args.day}.csv"

    if not price_file.exists():
        print(f"Error: {price_file} not found")
        sys.exit(1)

    prices = load_prices(price_file)
    trades = load_trades(trade_file) if trade_file.exists() else []

    # Group by product
    products = sorted(set(r["product"] for r in prices if r.get("product")))
    if args.product is not None:
        if args.product not in products:
            print(f"Error: product {args.product!r} not found in {price_file}; "
                  f"available: {products}")
            sys.exit(1)
        products = [args.product]

    out_fh = open(args.out, "w") if args.out else None
    try:
        def w(s: str = "") -> None:
            print(s, file=out_fh)

        w(f"# Round {args.round} Day {args.day} — Product Diagnostic")
        w()
        w(f"- Source prices: `{price_file}`")
        w(f"- Source trades: `{trade_file if trade_file.exists() else '(none)'}`")
        w(f"- Price rows: {len(prices)}; trade rows: {len(trades)}")
        if args.product is None:
            w(f"- Products analyzed: {products}")
        else:
            w(f"- Product filter: {args.product}")
        w()
        w("```")

        for product in products:
            prod_rows = [r for r in prices if r["product"] == product]
            report = analyze_product(product, prod_rows, trades)
            print_report(report, file=out_fh)

        w("```")
    finally:
        if out_fh is not None:
            out_fh.close()


if __name__ == "__main__":
    main()
