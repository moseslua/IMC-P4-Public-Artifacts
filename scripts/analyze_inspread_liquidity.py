"""In-spread liquidity + trade-flow analysis for INTARIAN_PEPPER_ROOT.

Per the round-1 onboarding finding, PEPPER_ROOT has a deterministic linear
drift dominated by hold PnL. Before committing the strategy's
INVENTORY_BASELINE, we need to know how much spread PnL is actually
available from in-spread (PASSIVE) liquidity events — i.e., what fraction
of the 80-position-limit we should leave free for opportunistic takes
versus planted long for drift carry.

This script reuses src/analyzer/detectors.py::classify_aggressive_trades
to label each trade as AGG_BUY / AGG_SELL / PASSIVE, then computes:

  - Histograms (PASSIVE depth, PASSIVE quantity, prevailing spread)
  - Time-series (trade count by side, trade volume by side, per 10k-ts window)
  - Quantitative summary (n_passive, mean/median/p90 depth, volume totals,
    estimated spread-PnL ceiling, estimated penny-jump throughput)

Output: one self-contained HTML report per day, plus a cross-day summary.md.
The HTML report embeds plotly figures inline (no external deps).

CLI:
    python scripts/analyze_inspread_liquidity.py \
        --round 1 --day -2 --product INTARIAN_PEPPER_ROOT \
        --out reports/round-1/inspread-analysis/intarian-pepper-root_day_-2.html
    python scripts/analyze_inspread_liquidity.py --all  # runs all 3 days + summary
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analyzer.detectors import classify_aggressive_trades  # noqa: E402
from src.core.loader import DataLoader  # noqa: E402

DEFAULT_PRODUCT = "INTARIAN_PEPPER_ROOT"
DEFAULT_DATA_DIR = "data/raw"
WINDOW = 10_000  # 100 buckets per 1,000,000-ts day


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def _enrich_passive_with_depth(
    classified: list[dict], prices_df: pd.DataFrame, product: str
) -> pd.DataFrame:
    """Take classify_aggressive_trades' output, enrich PASSIVE rows with
    depth-into-spread (min ticks from either side of the L1 quote) and
    enrich AGG rows with cross-distance from the touched side."""
    pdf = (
        prices_df[prices_df["product"] == product]
        .set_index("timestamp")[["bid_price_1", "ask_price_1"]]
    )
    rows = []
    for t in classified:
        ts = t["timestamp"]
        if ts not in pdf.index:
            continue
        bid1 = pdf.at[ts, "bid_price_1"]
        ask1 = pdf.at[ts, "ask_price_1"]
        if pd.isna(bid1) or pd.isna(ask1):
            continue
        spread = float(ask1) - float(bid1)
        price = t["price"]
        if t["side"] == "PASSIVE":
            depth = min(price - float(bid1), float(ask1) - price)
            cross_dist = 0.0
        elif t["side"] == "AGG_BUY":
            depth = 0.0
            cross_dist = price - float(ask1)
        else:  # AGG_SELL
            depth = 0.0
            cross_dist = float(bid1) - price
        rows.append({
            "timestamp": ts,
            "price": price,
            "quantity": t["quantity"],
            "side": t["side"],
            "mid": t["mid"],
            "bid1": float(bid1),
            "ask1": float(ask1),
            "spread": spread,
            "depth_in_ticks": depth,
            "cross_distance": cross_dist,
        })
    return pd.DataFrame(rows)


def _summarize(enriched: pd.DataFrame, day: int) -> dict:
    """Compute per-day quantitative summary."""
    if enriched.empty:
        return {"day": day, "n_total": 0}

    by_side = enriched.groupby("side")
    counts = by_side.size().to_dict()
    volumes = by_side["quantity"].sum().to_dict()
    passive = enriched[enriched["side"] == "PASSIVE"]

    summary = {
        "day": day,
        "n_total": int(len(enriched)),
        "n_passive": int(counts.get("PASSIVE", 0)),
        "n_agg_buy": int(counts.get("AGG_BUY", 0)),
        "n_agg_sell": int(counts.get("AGG_SELL", 0)),
        "vol_passive": int(volumes.get("PASSIVE", 0)),
        "vol_agg_buy": int(volumes.get("AGG_BUY", 0)),
        "vol_agg_sell": int(volumes.get("AGG_SELL", 0)),
    }
    if not passive.empty:
        summary.update({
            "mean_passive_depth": float(passive["depth_in_ticks"].mean()),
            "median_passive_depth": float(passive["depth_in_ticks"].median()),
            "p90_passive_depth": float(passive["depth_in_ticks"].quantile(0.90)),
            "max_passive_depth": float(passive["depth_in_ticks"].max()),
            "mean_passive_qty": float(passive["quantity"].mean()),
            "max_passive_qty": int(passive["quantity"].max()),
            "spread_pnl_ceiling": float(
                (passive["quantity"] * passive["depth_in_ticks"]).sum()
            ),
        })
    else:
        summary.update({
            "mean_passive_depth": 0.0,
            "median_passive_depth": 0.0,
            "p90_passive_depth": 0.0,
            "max_passive_depth": 0.0,
            "mean_passive_qty": 0.0,
            "max_passive_qty": 0,
            "spread_pnl_ceiling": 0.0,
        })
    summary["median_spread"] = float(enriched["spread"].median())
    return summary


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _make_figure(enriched: pd.DataFrame, summary: dict, product: str, day: int) -> go.Figure:
    """5-panel plotly figure (one HTML)."""
    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=(
            "PASSIVE trade depth-in-spread (ticks)",
            "PASSIVE trade quantity",
            "Trade count per 10k-ts window (by side)",
            "Trade volume per 10k-ts window (by side)",
            "Prevailing L1 spread at trade times",
            "PASSIVE trade timeline (depth & quantity)",
        ),
        specs=[
            [{"type": "histogram"}, {"type": "histogram"}],
            [{"type": "scatter"}, {"type": "scatter"}],
            [{"type": "histogram"}, {"type": "scatter"}],
        ],
        vertical_spacing=0.10,
        horizontal_spacing=0.08,
    )

    passive = enriched[enriched["side"] == "PASSIVE"]

    # 1. PASSIVE depth histogram
    if not passive.empty:
        fig.add_trace(
            go.Histogram(
                x=passive["depth_in_ticks"], nbinsx=30,
                marker_color="rgba(46, 204, 113, 0.8)",
                name="PASSIVE depth", showlegend=False,
            ),
            row=1, col=1,
        )

    # 2. PASSIVE quantity histogram
    if not passive.empty:
        fig.add_trace(
            go.Histogram(
                x=passive["quantity"], nbinsx=20,
                marker_color="rgba(52, 152, 219, 0.8)",
                name="PASSIVE qty", showlegend=False,
            ),
            row=1, col=2,
        )

    # 3 + 4. Time series binned by 10k-ts window
    enriched = enriched.assign(bucket=(enriched["timestamp"] // WINDOW) * WINDOW)
    grouped = enriched.groupby(["bucket", "side"]).agg(
        count=("quantity", "size"),
        volume=("quantity", "sum"),
    ).reset_index()

    side_colors = {
        "AGG_BUY": "rgba(228, 62, 62, 0.85)",
        "AGG_SELL": "rgba(55, 83, 205, 0.85)",
        "PASSIVE": "rgba(46, 204, 113, 0.85)",
    }
    for side in ("AGG_BUY", "AGG_SELL", "PASSIVE"):
        sub = grouped[grouped["side"] == side]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["bucket"], y=sub["count"], mode="lines+markers",
                name=f"count {side}", line=dict(color=side_colors[side]),
                legendgroup=side,
            ),
            row=2, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=sub["bucket"], y=sub["volume"], mode="lines+markers",
                name=f"volume {side}", line=dict(color=side_colors[side]),
                legendgroup=side, showlegend=False,
            ),
            row=2, col=2,
        )

    # 5. Spread histogram
    fig.add_trace(
        go.Histogram(
            x=enriched["spread"], nbinsx=30,
            marker_color="rgba(149, 165, 166, 0.85)",
            name="spread", showlegend=False,
        ),
        row=3, col=1,
    )

    # 6. PASSIVE depth scatter over time, marker size = quantity
    if not passive.empty:
        fig.add_trace(
            go.Scatter(
                x=passive["timestamp"], y=passive["depth_in_ticks"],
                mode="markers",
                marker=dict(
                    size=passive["quantity"] * 1.5 + 4,
                    color="rgba(46, 204, 113, 0.7)",
                    line=dict(width=0.5, color="rgba(0,0,0,0.4)"),
                ),
                name="PASSIVE", showlegend=False,
                hovertemplate=(
                    "ts=%{x}<br>depth=%{y}<br>"
                    "<extra></extra>"
                ),
            ),
            row=3, col=2,
        )

    fig.update_layout(
        title=f"{product} — Round 1 Day {day} — In-spread liquidity & flow",
        height=1000,
        showlegend=True,
        legend=dict(orientation="h", y=-0.05),
        bargap=0.05,
    )
    fig.update_xaxes(title_text="depth (ticks)", row=1, col=1)
    fig.update_xaxes(title_text="quantity", row=1, col=2)
    fig.update_xaxes(title_text="timestamp window", row=2, col=1)
    fig.update_xaxes(title_text="timestamp window", row=2, col=2)
    fig.update_xaxes(title_text="L1 spread (ticks)", row=3, col=1)
    fig.update_xaxes(title_text="timestamp", row=3, col=2)
    fig.update_yaxes(title_text="count", row=1, col=1)
    fig.update_yaxes(title_text="count", row=1, col=2)
    fig.update_yaxes(title_text="trade count", row=2, col=1)
    fig.update_yaxes(title_text="trade volume", row=2, col=2)
    fig.update_yaxes(title_text="count", row=3, col=1)
    fig.update_yaxes(title_text="depth (ticks)", row=3, col=2)
    return fig


# ---------------------------------------------------------------------------
# Per-day driver
# ---------------------------------------------------------------------------

def analyze_day(
    round_num: int, day: int, product: str, data_dir: str, out_path: Path
) -> dict:
    loader = DataLoader(f"{data_dir}/round-{round_num}")
    prices_df, trades_df = loader.load_df(round_num, day)

    classified = classify_aggressive_trades(trades_df, prices_df, product)["trades"]
    enriched = _enrich_passive_with_depth(classified, prices_df, product)
    summary = _summarize(enriched, day)
    fig = _make_figure(enriched, summary, product, day)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Embed summary as an HTML block above the figure.
    summary_html = _render_summary_html(summary, product)
    div_id = f"{product.lower().replace('_', '-')}-day-{day}"
    fig_html = fig.to_html(full_html=False, include_plotlyjs="cdn", div_id=div_id)
    full = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{product} — Round {round_num} Day {day}</title></head>"
        f"<body style='font-family:system-ui;margin:24px;'>{summary_html}{fig_html}</body></html>"
    )
    out_path.write_text(full)
    return summary


def _render_summary_html(s: dict, product: str) -> str:
    if s.get("n_total", 0) == 0:
        return f"<h2>{product} — day {s['day']}</h2><p>No trades.</p>"
    rows = [
        ("Trades total", s["n_total"]),
        ("PASSIVE (in-spread) trades", s["n_passive"]),
        ("AGG_BUY (lift ask) trades", s["n_agg_buy"]),
        ("AGG_SELL (hit bid) trades", s["n_agg_sell"]),
        ("PASSIVE volume", s["vol_passive"]),
        ("AGG_BUY volume", s["vol_agg_buy"]),
        ("AGG_SELL volume", s["vol_agg_sell"]),
        ("PASSIVE depth — mean / median / p90 / max",
         f"{s['mean_passive_depth']:.2f} / {s['median_passive_depth']:.2f} / "
         f"{s['p90_passive_depth']:.2f} / {s['max_passive_depth']:.2f} ticks"),
        ("PASSIVE qty — mean / max", f"{s['mean_passive_qty']:.2f} / {s['max_passive_qty']}"),
        ("Median L1 spread", f"{s['median_spread']:.2f} ticks"),
        ("Spread-PnL ceiling (Σ qty×depth)", f"${s['spread_pnl_ceiling']:.0f}"),
    ]
    body = "".join(
        f"<tr><td style='padding:4px 12px;'>{k}</td><td style='padding:4px 12px;'><b>{v}</b></td></tr>"
        for k, v in rows
    )
    return (
        f"<h2>{product} — Round 1 Day {s['day']}</h2>"
        f"<table style='border-collapse:collapse;font-size:14px;'>{body}</table>"
    )


# ---------------------------------------------------------------------------
# Cross-day summary.md
# ---------------------------------------------------------------------------

def write_summary_md(summaries: list[dict], product: str, out_path: Path) -> None:
    lines = [
        f"# {product} — In-spread liquidity & trade-flow summary",
        "",
        f"Round 1, days {[s['day'] for s in summaries]}.",
        "",
        "Inputs: prices/trades CSVs under `data/raw/round-1/`.",
        "Per-day plots: see sibling `*_day_<d>.html` files.",
        "",
        "## Per-day numbers",
        "",
        "| Metric | " + " | ".join(f"Day {s['day']}" for s in summaries) + " | Mean |",
        "|---|" + "|".join(["---"] * (len(summaries) + 1)) + "|",
    ]

    def row(label: str, key: str, fmt: str = "{:.2f}") -> str:
        vals = [s.get(key, 0) for s in summaries]
        try:
            mean = sum(vals) / len(vals)
        except ZeroDivisionError:
            mean = 0
        cells = " | ".join(fmt.format(v) for v in vals)
        return f"| {label} | {cells} | {fmt.format(mean)} |"

    lines.append(row("Trades total", "n_total", "{:.0f}"))
    lines.append(row("PASSIVE count", "n_passive", "{:.0f}"))
    lines.append(row("AGG_BUY count", "n_agg_buy", "{:.0f}"))
    lines.append(row("AGG_SELL count", "n_agg_sell", "{:.0f}"))
    lines.append(row("PASSIVE volume", "vol_passive", "{:.0f}"))
    lines.append(row("AGG_BUY volume", "vol_agg_buy", "{:.0f}"))
    lines.append(row("AGG_SELL volume", "vol_agg_sell", "{:.0f}"))
    lines.append(row("PASSIVE mean depth (ticks)", "mean_passive_depth", "{:.2f}"))
    lines.append(row("PASSIVE median depth", "median_passive_depth", "{:.2f}"))
    lines.append(row("PASSIVE p90 depth", "p90_passive_depth", "{:.2f}"))
    lines.append(row("PASSIVE mean qty", "mean_passive_qty", "{:.2f}"))
    lines.append(row("Spread-PnL ceiling ($)", "spread_pnl_ceiling", "{:.0f}"))
    lines.append(row("Median L1 spread", "median_spread", "{:.2f}"))

    # Headline numbers + the inventory-baseline decision rule.
    n_days = len(summaries)
    avg_spread_ceil = sum(s.get("spread_pnl_ceiling", 0) for s in summaries) / n_days
    avg_passive_vol = sum(s.get("vol_passive", 0) for s in summaries) / n_days
    avg_agg_vol = sum(
        s.get("vol_agg_buy", 0) + s.get("vol_agg_sell", 0) for s in summaries
    ) / n_days

    # Pre-committed rule from plan section 2.5
    ceiling_per_unit_per_day = avg_spread_ceil / 80.0
    if ceiling_per_unit_per_day > 200:
        recommended = "50–60 (smaller, leave taking room)"
    else:
        recommended = "75 (max drift carry; in-spread alpha is small)"

    lines.extend([
        "",
        "## Headline numbers (cross-day mean)",
        "",
        f"- Spread-PnL ceiling per day: **${avg_spread_ceil:.0f}**",
        f"- PASSIVE volume per day: **{avg_passive_vol:.1f} units**",
        f"- AGG (BUY+SELL) volume per day: **{avg_agg_vol:.1f} units**",
        f"- Spread-PnL ceiling per unit-of-buffer per day: **${ceiling_per_unit_per_day:.2f}**",
        "",
        "## Pre-committed inventory-baseline rule (from plan §2.5)",
        "",
        "If `spread_pnl_ceiling / 80 > $200/unit/day` → smaller baseline (50–60), "
        "else → max baseline (75).",
        "",
        f"**Numeric verdict: {ceiling_per_unit_per_day:.2f} {'>' if ceiling_per_unit_per_day > 200 else '<='} 200 → recommended baseline = {recommended}.**",
        "",
        "## Plots",
        "",
    ])
    for s in summaries:
        kebab = product.lower().replace("_", "-")
        lines.append(f"- [Day {s['day']}](./{kebab}_day_{s['day']}.html)")
    lines.append("")

    out_path.write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--day", type=int, default=None,
                        help="Single day to analyze. Omit with --all to do all 3 days.")
    parser.add_argument("--product", default=DEFAULT_PRODUCT)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", default=None,
                        help="Output HTML path. Default: reports/round-1/inspread-analysis/<kebab>_day_<d>.html")
    parser.add_argument("--all", action="store_true",
                        help="Run all 3 historical days (-2, -1, 0) and write summary.md.")
    args = parser.parse_args()

    out_root = Path("reports") / f"round-{args.round}" / "inspread-analysis"
    kebab = args.product.lower().replace("_", "-")

    if args.all:
        days = [-2, -1, 0]
    elif args.day is not None:
        days = [args.day]
    else:
        parser.error("Either --day or --all must be given.")

    summaries = []
    for d in days:
        out_path = (
            Path(args.out) if (args.out and not args.all)
            else out_root / f"{kebab}_day_{d}.html"
        )
        s = analyze_day(args.round, d, args.product, args.data_dir, out_path)
        summaries.append(s)
        print(f"day {d}: wrote {out_path}; n_passive={s.get('n_passive', 0)} "
              f"spread_pnl_ceiling=${s.get('spread_pnl_ceiling', 0):.0f}")

    if len(summaries) > 1:
        summary_path = out_root / "summary.md"
        write_summary_md(summaries, args.product, summary_path)
        print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
