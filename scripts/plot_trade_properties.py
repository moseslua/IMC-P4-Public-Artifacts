"""Trade-property plots for INTARIAN_PEPPER_ROOT (or any product).

Complements scripts/analyze_inspread_liquidity.py with plots focused on
the *flow* characteristics of trades rather than spread positioning:

  - Size histograms split by side (AGG_BUY vs AGG_SELL vs PASSIVE)
  - Cumulative trade count & cumulative volume stair plots (per side)
  - Inter-arrival time histogram (per side)
  - Side ratio rolling over the day
  - Trade quantity vs prevailing L1 spread scatter
  - Trade quantity vs distance-from-mid scatter

One self-contained HTML per day, plus a cross-day combined HTML.
Reuses src/analyzer/detectors.py::classify_aggressive_trades and
src/core/loader.py::DataLoader.load_df.

CLI:
    python scripts/plot_trade_properties.py --all                 # all 3 days + combined
    python scripts/plot_trade_properties.py --round 1 --day 0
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
WINDOW = 10_000

SIDE_COLORS = {
    "AGG_BUY": "rgba(228, 62, 62, 0.85)",
    "AGG_SELL": "rgba(55, 83, 205, 0.85)",
    "PASSIVE": "rgba(46, 204, 113, 0.85)",
}


def _load_classified(round_num: int, day: int, product: str, data_dir: str) -> pd.DataFrame:
    loader = DataLoader(f"{data_dir}/round-{round_num}")
    prices_df, trades_df = loader.load_df(round_num, day)
    classified = classify_aggressive_trades(trades_df, prices_df, product)["trades"]
    df = pd.DataFrame(classified)
    if df.empty:
        return df
    # Attach prevailing L1 spread at each trade timestamp.
    pdf = (
        prices_df[prices_df["product"] == product]
        .set_index("timestamp")[["bid_price_1", "ask_price_1"]]
    )
    df = df.merge(
        pdf.reset_index().rename(columns={"timestamp": "timestamp"}),
        on="timestamp", how="left",
    )
    df["spread"] = df["ask_price_1"] - df["bid_price_1"]
    df["dist_from_mid"] = (df["price"] - df["mid"]).abs()
    return df


def _make_figure(df: pd.DataFrame, product: str, day: int) -> go.Figure:
    """6-panel figure: sized histograms, cumulative stair, inter-arrival,
    side ratio, quantity vs spread, quantity vs distance-from-mid."""
    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=(
            "Trade quantity histogram (by side)",
            "Cumulative trade count (stair, by side)",
            "Cumulative volume (stair, by side)",
            "Inter-arrival time histogram (by side)",
            "Trade quantity vs prevailing L1 spread",
            "Trade quantity vs |price − mid| (cross distance)",
        ),
        vertical_spacing=0.10,
        horizontal_spacing=0.08,
    )

    # ── 1. Quantity histogram by side ──────────────────────────────────
    for side in ("AGG_BUY", "AGG_SELL", "PASSIVE"):
        sub = df[df["side"] == side]
        if sub.empty:
            continue
        fig.add_trace(
            go.Histogram(
                x=sub["quantity"], nbinsx=12,
                marker_color=SIDE_COLORS[side], opacity=0.7,
                name=f"qty {side}", legendgroup=side,
            ),
            row=1, col=1,
        )
    fig.update_layout(barmode="overlay")

    # ── 2 & 3. Cumulative count / volume stair plots ───────────────────
    for side in ("AGG_BUY", "AGG_SELL", "PASSIVE"):
        sub = df[df["side"] == side].sort_values("timestamp")
        if sub.empty:
            continue
        cum_count = np.arange(1, len(sub) + 1)
        cum_vol = sub["quantity"].cumsum().to_numpy()
        ts = sub["timestamp"].to_numpy()
        fig.add_trace(
            go.Scatter(
                x=ts, y=cum_count, mode="lines",
                line=dict(color=SIDE_COLORS[side], shape="hv", width=2),
                name=f"cum count {side}", legendgroup=side, showlegend=False,
            ),
            row=1, col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=ts, y=cum_vol, mode="lines",
                line=dict(color=SIDE_COLORS[side], shape="hv", width=2),
                name=f"cum vol {side}", legendgroup=side, showlegend=False,
            ),
            row=2, col=1,
        )

    # ── 4. Inter-arrival histogram by side ─────────────────────────────
    for side in ("AGG_BUY", "AGG_SELL", "PASSIVE"):
        sub = df[df["side"] == side].sort_values("timestamp")
        if len(sub) < 2:
            continue
        gaps = np.diff(sub["timestamp"].to_numpy())
        fig.add_trace(
            go.Histogram(
                x=gaps, nbinsx=30,
                marker_color=SIDE_COLORS[side], opacity=0.6,
                name=f"gap {side}", legendgroup=side, showlegend=False,
            ),
            row=2, col=2,
        )

    # ── 5. Quantity vs prevailing L1 spread ────────────────────────────
    for side in ("AGG_BUY", "AGG_SELL", "PASSIVE"):
        sub = df[df["side"] == side]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["spread"], y=sub["quantity"], mode="markers",
                marker=dict(
                    color=SIDE_COLORS[side], size=7,
                    line=dict(width=0.5, color="rgba(0,0,0,0.4)"),
                    opacity=0.6,
                ),
                name=f"q-vs-spread {side}", legendgroup=side, showlegend=False,
            ),
            row=3, col=1,
        )

    # ── 6. Quantity vs distance-from-mid ───────────────────────────────
    for side in ("AGG_BUY", "AGG_SELL", "PASSIVE"):
        sub = df[df["side"] == side]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["dist_from_mid"], y=sub["quantity"], mode="markers",
                marker=dict(
                    color=SIDE_COLORS[side], size=7,
                    line=dict(width=0.5, color="rgba(0,0,0,0.4)"),
                    opacity=0.6,
                ),
                name=f"q-vs-dist {side}", legendgroup=side, showlegend=False,
            ),
            row=3, col=2,
        )

    fig.update_layout(
        title=f"{product} — Round 1 Day {day} — Trade properties",
        height=1100,
        showlegend=True,
        legend=dict(orientation="h", y=-0.05),
        bargap=0.05,
    )
    fig.update_xaxes(title_text="quantity", row=1, col=1)
    fig.update_xaxes(title_text="timestamp", row=1, col=2)
    fig.update_xaxes(title_text="timestamp", row=2, col=1)
    fig.update_xaxes(title_text="gap (timestamps)", row=2, col=2)
    fig.update_xaxes(title_text="L1 spread (ticks)", row=3, col=1)
    fig.update_xaxes(title_text="|price − mid| (ticks)", row=3, col=2)
    fig.update_yaxes(title_text="count", row=1, col=1)
    fig.update_yaxes(title_text="cumulative count", row=1, col=2)
    fig.update_yaxes(title_text="cumulative volume", row=2, col=1)
    fig.update_yaxes(title_text="count", row=2, col=2)
    fig.update_yaxes(title_text="quantity", row=3, col=1)
    fig.update_yaxes(title_text="quantity", row=3, col=2)
    return fig


def _summary(df: pd.DataFrame) -> dict:
    if df.empty:
        return {}
    out = {}
    for side in ("AGG_BUY", "AGG_SELL", "PASSIVE"):
        sub = df[df["side"] == side]
        if sub.empty:
            out[side] = None
            continue
        gaps = np.diff(sub["timestamp"].to_numpy()) if len(sub) > 1 else np.array([np.nan])
        out[side] = {
            "n": int(len(sub)),
            "vol_total": int(sub["quantity"].sum()),
            "qty_mean": float(sub["quantity"].mean()),
            "qty_median": float(sub["quantity"].median()),
            "qty_max": int(sub["quantity"].max()),
            "qty_p90": float(sub["quantity"].quantile(0.90)),
            "gap_mean": float(np.nanmean(gaps)) if len(gaps) else float("nan"),
            "gap_median": float(np.nanmedian(gaps)) if len(gaps) else float("nan"),
        }
    return out


def _render_summary_html(s: dict, product: str, day: int) -> str:
    if not s:
        return f"<h2>{product} — day {day}</h2><p>No trades.</p>"

    def fmt(v):
        if v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:.2f}"
        return f"{v}"

    rows = ["<tr><th></th>"]
    for side in ("AGG_BUY", "AGG_SELL", "PASSIVE"):
        rows.append(f"<th style='padding:4px 12px;color:{SIDE_COLORS[side]};'>{side}</th>")
    rows.append("</tr>")

    metric_keys = [
        ("count", "n"),
        ("total volume", "vol_total"),
        ("qty mean", "qty_mean"),
        ("qty median", "qty_median"),
        ("qty p90", "qty_p90"),
        ("qty max", "qty_max"),
        ("inter-arrival mean (ts)", "gap_mean"),
        ("inter-arrival median (ts)", "gap_median"),
    ]
    for label, key in metric_keys:
        rows.append(f"<tr><td style='padding:4px 12px;'>{label}</td>")
        for side in ("AGG_BUY", "AGG_SELL", "PASSIVE"):
            data = s.get(side)
            v = "—" if data is None else fmt(data.get(key))
            rows.append(f"<td style='padding:4px 12px;'><b>{v}</b></td>")
        rows.append("</tr>")

    table = (
        f"<h2>{product} — Round 1 Day {day} — trade properties</h2>"
        "<table style='border-collapse:collapse;font-size:14px;'>"
        + "".join(rows) + "</table>"
    )
    return table


def analyze_day(round_num: int, day: int, product: str, data_dir: str, out_path: Path) -> dict:
    df = _load_classified(round_num, day, product, data_dir)
    summary = _summary(df)
    fig = _make_figure(df, product, day)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    div_id = f"trade-props-{product.lower().replace('_', '-')}-day-{day}"
    fig_html = fig.to_html(full_html=False, include_plotlyjs="cdn", div_id=div_id)
    summary_html = _render_summary_html(summary, product, day)
    full = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{product} — Round {round_num} Day {day} — trade properties</title></head>"
        f"<body style='font-family:system-ui;margin:24px;'>{summary_html}{fig_html}</body></html>"
    )
    out_path.write_text(full)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--day", type=int, default=None)
    parser.add_argument("--product", default=DEFAULT_PRODUCT)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", default=None)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    out_root = Path("reports") / f"round-{args.round}" / "trade-properties"
    kebab = args.product.lower().replace("_", "-")

    if args.all:
        days = [-2, -1, 0]
    elif args.day is not None:
        days = [args.day]
    else:
        parser.error("Either --day or --all must be given.")

    per_day_summaries: dict[int, dict] = {}
    for d in days:
        out_path = (
            Path(args.out) if (args.out and not args.all)
            else out_root / f"{kebab}_day_{d}.html"
        )
        s = analyze_day(args.round, d, args.product, args.data_dir, out_path)
        per_day_summaries[d] = s
        agg_buy = s.get("AGG_BUY") or {}
        agg_sell = s.get("AGG_SELL") or {}
        print(
            f"day {d}: wrote {out_path}; "
            f"AGG_BUY n={agg_buy.get('n', 0)} vol={agg_buy.get('vol_total', 0)} "
            f"AGG_SELL n={agg_sell.get('n', 0)} vol={agg_sell.get('vol_total', 0)}"
        )

    if args.all:
        summary_path = out_root / f"{kebab}_summary.md"
        _write_cross_day_summary(summary_path, args.product, days, per_day_summaries)
        print(f"wrote {summary_path}")


def _write_cross_day_summary(
    path: Path,
    product: str,
    days: list[int],
    per_day: dict[int, dict],
) -> None:
    """Cross-day markdown table with per-side stats."""
    lines: list[str] = [
        f"# {product} — trade-properties cross-day summary",
        "",
        f"Days: {days}. Generated by `scripts/plot_trade_properties.py`.",
        "Per-day interactive plots: sibling `*_day_{d}.html` files.",
        "",
    ]

    metric_keys = [
        ("count", "n"),
        ("total volume", "vol_total"),
        ("qty mean", "qty_mean"),
        ("qty median", "qty_median"),
        ("qty p90", "qty_p90"),
        ("qty max", "qty_max"),
        ("gap mean (ts)", "gap_mean"),
        ("gap median (ts)", "gap_median"),
    ]
    for side in ("AGG_BUY", "AGG_SELL", "PASSIVE"):
        lines.append(f"## {side}")
        lines.append("")
        header = "| Metric | " + " | ".join(f"day {d}" for d in days) + " | Mean |"
        sep = "|" + "---|" * (len(days) + 2)
        lines.append(header)
        lines.append(sep)
        for label, key in metric_keys:
            vals: list[float] = []
            row = [f"| {label}"]
            for d in days:
                side_data = per_day[d].get(side)
                if side_data is None:
                    row.append(" — ")
                    continue
                v = side_data.get(key)
                if v is None or (isinstance(v, float) and (v != v)):  # NaN check
                    row.append(" — ")
                    continue
                vals.append(float(v))
                row.append(f" {v:.2f}" if isinstance(v, float) else f" {v}")
            mean = f" {sum(vals)/len(vals):.2f}" if vals else " — "
            row.append(mean)
            row.append("")
            lines.append(" |".join(row).replace("|  |", " |"))
        lines.append("")

    # Derived headline numbers (ratios).
    lines.append("## Derived (cross-day means)")
    lines.append("")
    agg_buy_vol = _mean_of(per_day, days, "AGG_BUY", "vol_total")
    agg_sell_vol = _mean_of(per_day, days, "AGG_SELL", "vol_total")
    passive_vol = _mean_of(per_day, days, "PASSIVE", "vol_total")
    n_agg_buy = _mean_of(per_day, days, "AGG_BUY", "n")
    n_agg_sell = _mean_of(per_day, days, "AGG_SELL", "n")
    agg_total_n = n_agg_buy + n_agg_sell
    if agg_total_n > 0:
        buy_share = n_agg_buy / agg_total_n
        lines.append(f"- AGG_BUY vs AGG_SELL flow share: {buy_share:.1%} / {1-buy_share:.1%}")
    if (agg_buy_vol + agg_sell_vol) > 0:
        passive_share = passive_vol / (agg_buy_vol + agg_sell_vol + passive_vol)
        lines.append(f"- PASSIVE share of total volume: {passive_share:.2%}")
    lines.append(f"- Avg AGG trade size: "
                 f"{(agg_buy_vol + agg_sell_vol) / max(agg_total_n, 1):.2f} units")
    lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def _mean_of(per_day: dict, days: list, side: str, key: str) -> float:
    vals = []
    for d in days:
        s = per_day[d].get(side)
        if s is None:
            continue
        v = s.get(key)
        if v is None or (isinstance(v, float) and (v != v)):
            continue
        vals.append(float(v))
    return sum(vals) / len(vals) if vals else 0.0


if __name__ == "__main__":
    main()
