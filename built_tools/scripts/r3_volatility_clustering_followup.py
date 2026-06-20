#!/usr/bin/env python3
"""Follow-up volatility-clustering diagnostics for R3 tail-zero and V10 evidence."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analyzer.r3.events import TAIL_ZERO_TARGET_PRODUCTS, detect_tail_zero_flow_events
from src.analyzer.r3.loaders import load_market_tape, load_trades

DEFAULT_OUT_JSON = ROOT / "reports" / "round-3" / "volatility-clustering-followup.json"
DEFAULT_OUT_MD = ROOT / "reports" / "round-3" / "volatility-clustering-followup.md"
DEFAULT_V10_ACTIONS = ROOT / "reports" / "round-3" / "v10-fullday-actions.json"


def _clean(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def _fmt(value: Any, digits: int = 3) -> str:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(out):
        return ""
    return f"{out:.{digits}f}"


def _mean(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return float(values.mean()) if not values.empty else math.nan


def _ratio(num: float, den: float) -> float:
    return num / den if math.isfinite(num) and math.isfinite(den) and abs(den) > 1e-12 else math.nan


def _future_abs_mean(abs_ret: pd.Series, horizon: int) -> pd.Series:
    source = abs_ret.shift(-1)
    return source.iloc[::-1].rolling(horizon, min_periods=max(5, horizon // 4)).mean().iloc[::-1]


def build_volatility_frame(market_tape: pd.DataFrame) -> pd.DataFrame:
    """Build trailing and forward realized-vol diagnostics by product/tick."""
    rows: list[pd.DataFrame] = []
    tape = market_tape.copy()
    for (day, product), grp in tape.groupby(["day", "product"], sort=False):
        g = grp.sort_values("timestamp").copy()
        mid = pd.to_numeric(g["mid"], errors="coerce")
        ret = mid.diff()
        abs_ret = ret.abs()
        out = g[["day", "timestamp", "product", "mid"]].copy()
        out["pre_abs_move_20"] = abs_ret.shift(1).rolling(20, min_periods=5).mean()
        out["pre_abs_move_100"] = abs_ret.shift(1).rolling(100, min_periods=20).mean()
        for horizon in (20, 100, 300):
            out[f"future_abs_move_{horizon}"] = _future_abs_mean(abs_ret, horizon)
            out[f"future_signed_return_{horizon}"] = mid.shift(-horizon) - mid
        rows.append(out)
    vol = pd.concat(rows, ignore_index=True)
    vol["pre_abs20_q33"] = vol.groupby("product")["pre_abs_move_20"].transform(lambda s: s.quantile(0.33))
    vol["pre_abs20_q66"] = vol.groupby("product")["pre_abs_move_20"].transform(lambda s: s.quantile(0.66))
    vol["pre_vol_regime"] = np.select(
        [
            vol["pre_abs_move_20"].le(vol["pre_abs20_q33"]),
            vol["pre_abs_move_20"].ge(vol["pre_abs20_q66"]),
        ],
        ["calm", "hot"],
        default="normal",
    )
    return vol.drop(columns=["pre_abs20_q33", "pre_abs20_q66"])


def _tail_zero_stats(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame(columns=["day", "timestamp", "tail_zero_linked_count", "tail_zero_tail_qty"])
    work = events[events["event_name"].eq("tail_zero_linked_flow")].copy()
    if work.empty:
        return pd.DataFrame(columns=["day", "timestamp", "tail_zero_linked_count", "tail_zero_tail_qty"])
    for col in ("tail_zero_linked_count", "tail_zero_tail_qty"):
        work[col] = pd.to_numeric(work.get(col, 0), errors="coerce").fillna(0.0)
    return (
        work.groupby(["day", "timestamp"], as_index=False)
        .agg(
            tail_zero_linked_count=("tail_zero_linked_count", "max"),
            tail_zero_tail_qty=("tail_zero_tail_qty", "sum"),
        )
        .astype({"day": "int64", "timestamp": "int64"})
    )


def summarize_tail_zero_volatility(vol: pd.DataFrame, event_stats: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    merged = vol.merge(event_stats, on=["day", "timestamp"], how="left")
    merged["tail_zero_linked_count"] = pd.to_numeric(
        merged["tail_zero_linked_count"], errors="coerce"
    ).fillna(-1)
    rows: list[dict[str, Any]] = []
    regime_rows: list[dict[str, Any]] = []
    for min_linked in (0, 4):
        signal_mask = merged["tail_zero_linked_count"].ge(min_linked)
        for product, group in merged.groupby("product", sort=False):
            signal = group[signal_mask.loc[group.index]]
            baseline = group[~signal_mask.loc[group.index]]
            if signal.empty:
                continue
            pre20_event = _mean(signal["pre_abs_move_20"])
            pre20_base = _mean(baseline["pre_abs_move_20"])
            fut100_event = _mean(signal["future_abs_move_100"])
            fut100_base = _mean(baseline["future_abs_move_100"])
            signed100_event = _mean(signal["future_signed_return_100"])
            signed300_event = _mean(signal["future_signed_return_300"])
            day_future = (
                signal.groupby("day")["future_abs_move_100"].mean().replace([np.inf, -np.inf], np.nan).dropna()
            )
            rows.append(
                {
                    "min_linked_count": int(min_linked),
                    "product": str(product),
                    "event_count": int(len(signal)),
                    "day_count": int(signal["day"].nunique()),
                    "event_pre_abs_move_20": pre20_event,
                    "baseline_pre_abs_move_20": pre20_base,
                    "pre_abs_move_20_ratio": _ratio(pre20_event, pre20_base),
                    "event_future_abs_move_100": fut100_event,
                    "baseline_future_abs_move_100": fut100_base,
                    "future_abs_move_100_ratio": _ratio(fut100_event, fut100_base),
                    "min_day_future_abs_move_100": float(day_future.min()) if not day_future.empty else math.nan,
                    "event_future_signed_return_100": signed100_event,
                    "event_future_signed_return_300": signed300_event,
                }
            )
            for regime, regime_group in signal.groupby("pre_vol_regime", sort=False):
                if regime_group.empty:
                    continue
                regime_rows.append(
                    {
                        "min_linked_count": int(min_linked),
                        "product": str(product),
                        "pre_vol_regime": str(regime),
                        "event_count": int(len(regime_group)),
                        "future_abs_move_100": _mean(regime_group["future_abs_move_100"]),
                        "future_signed_return_100": _mean(regime_group["future_signed_return_100"]),
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(regime_rows)


def load_v10_actions(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["day", "timestamp", "product", "gross_qty", "net_qty", "order_count"])
    data = json.loads(path.read_text())
    rows: list[dict[str, Any]] = []
    for day_text, products in data.items():
        for product, ts_map in products.items():
            for ts_text, orders in ts_map.items():
                qtys = [int(order[1]) for order in orders]
                rows.append(
                    {
                        "day": int(day_text),
                        "timestamp": int(ts_text),
                        "product": str(product),
                        "gross_qty": int(sum(abs(qty) for qty in qtys)),
                        "net_qty": int(sum(qtys)),
                        "order_count": int(len(qtys)),
                    }
                )
    return pd.DataFrame(rows)


def summarize_v10_action_volatility(vol: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    if actions.empty:
        return pd.DataFrame()
    merged = actions.merge(vol, on=["day", "timestamp", "product"], how="left")
    rows: list[dict[str, Any]] = []
    for product, group in merged.groupby("product", sort=False):
        base = vol[vol["product"].eq(product)]
        action_pre20 = _mean(group["pre_abs_move_20"])
        base_pre20 = _mean(base["pre_abs_move_20"])
        rows.append(
            {
                "product": str(product),
                "action_ticks": int(len(group)),
                "gross_qty": int(pd.to_numeric(group["gross_qty"], errors="coerce").fillna(0).sum()),
                "action_pre_abs_move_20": action_pre20,
                "baseline_pre_abs_move_20": base_pre20,
                "action_pre_abs_move_20_ratio": _ratio(action_pre20, base_pre20),
                "action_hot_regime_rate": float(group["pre_vol_regime"].eq("hot").mean()),
                "baseline_hot_regime_rate": float(base["pre_vol_regime"].eq("hot").mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(["gross_qty", "action_ticks"], ascending=False).reset_index(drop=True)


def summarize_tail_zero_v10_overlap(event_stats: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    if event_stats.empty or actions.empty:
        return pd.DataFrame()
    event_times = event_stats[["day", "timestamp"]].drop_duplicates()
    joined = event_times.merge(actions, on=["day", "timestamp"], how="left")
    rows: list[dict[str, Any]] = []
    total_events = int(len(event_times))
    for product, group in joined.dropna(subset=["product"]).groupby("product", sort=False):
        event_hits = int(group[["day", "timestamp"]].drop_duplicates().shape[0])
        rows.append(
            {
                "product": str(product),
                "tail_zero_events_with_same_tick_action": event_hits,
                "tail_zero_event_count": total_events,
                "same_tick_action_rate": event_hits / total_events if total_events else math.nan,
                "gross_qty_on_tail_zero_ticks": int(pd.to_numeric(group["gross_qty"], errors="coerce").fillna(0).sum()),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["same_tick_action_rate", "gross_qty_on_tail_zero_ticks"], ascending=False
    ).reset_index(drop=True)


def _records(df: pd.DataFrame, *, n: int | None = None) -> list[dict[str, Any]]:
    if df.empty:
        return []
    out = df.head(n).to_dict("records") if n is not None else df.to_dict("records")
    return [_clean(row) for row in out]


def write_markdown(payload: dict[str, Any], path: Path) -> None:
    tail_rows = pd.DataFrame(payload["tail_zero_volatility_top"])
    regime_rows = pd.DataFrame(payload["tail_zero_regime_split_top"])
    action_rows = pd.DataFrame(payload["v10_action_volatility_top"])
    overlap_rows = pd.DataFrame(payload["v10_tail_zero_overlap"])
    lines = [
        "# Round 3 Volatility-Clustering Follow-Up",
        "",
        "Sources:",
        "",
        "- `reports/round-3/tail-zero-alpha-test.md`",
        "- `reports/round-3/tail-zero-linked-flow-report.md`",
        "- `reports/round-3/tail-zero-pair-alpha-test.md`",
        "- `reports/round-3/v10-ceiling-results.md`",
        "- `codex/options/reports/round-3/v10-ceiling-results.md`",
        "",
        "## Verdict",
        "",
        "Tail-zero should be treated as a linked-flow volatility-regime tag, not as a direct entry trigger.",
        "The prior tests already rejected direct tail monetization and robust long-entry promotion, while keeping short-guard and predictive-mid diagnostics alive.",
        "The V10 ceiling result says the current encoded schedule family is locally saturated, so the next useful search should be regime selection: when to permit, size, or veto an otherwise-valid passive voucher sleeve.",
        "",
        "## Tail-Zero Volatility Clustering",
        "",
        "| min linked | product | events | pre-vol ratio | future-vol ratio | future ret 100 | future ret 300 |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in tail_rows.iterrows():
        lines.append(
            f"| {int(row['min_linked_count'])} | `{row['product']}` | {int(row['event_count'])} | "
            f"{_fmt(row['pre_abs_move_20_ratio'])} | {_fmt(row['future_abs_move_100_ratio'])} | "
            f"{_fmt(row['event_future_signed_return_100'])} | {_fmt(row['event_future_signed_return_300'])} |"
        )
    lines.extend(
        [
            "",
            "Interpretation: a ratio near `1.0` on pre-vol means the event is not merely selecting already-hot realized volatility.",
            "A future-vol ratio above `1.0` means the event is a possible volatility-cluster seed even when it is not an immediate high-vol print.",
            "",
            "## Tail-Zero By Prior Vol Regime",
            "",
            "| min linked | product | regime | events | future vol 100 | future ret 100 |",
            "| ---: | --- | --- | ---: | ---: | ---: |",
        ]
    )
    for _, row in regime_rows.iterrows():
        lines.append(
            f"| {int(row['min_linked_count'])} | `{row['product']}` | `{row['pre_vol_regime']}` | "
            f"{int(row['event_count'])} | {_fmt(row['future_abs_move_100'])} | "
            f"{_fmt(row['future_signed_return_100'])} |"
        )
    lines.extend(
        [
            "",
            "## V10 Action Schedule Versus Vol Regime",
            "",
            "| product | action ticks | gross qty | action pre-vol ratio | action hot-rate | baseline hot-rate |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in action_rows.iterrows():
        lines.append(
            f"| `{row['product']}` | {int(row['action_ticks'])} | {int(row['gross_qty'])} | "
            f"{_fmt(row['action_pre_abs_move_20_ratio'])} | {_fmt(row['action_hot_regime_rate'])} | "
            f"{_fmt(row['baseline_hot_regime_rate'])} |"
        )
    lines.extend(
        [
            "",
            "## V10 Same-Tick Tail-Zero Overlap",
            "",
            "| product | tail-zero events with action | event count | same-tick action rate | gross qty on event ticks |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in overlap_rows.iterrows():
        lines.append(
            f"| `{row['product']}` | {int(row['tail_zero_events_with_same_tick_action'])} | "
            f"{int(row['tail_zero_event_count'])} | {_fmt(row['same_tick_action_rate'])} | "
            f"{int(row['gross_qty_on_tail_zero_ticks'])} |"
        )
    lines.extend(
        [
            "",
            "## Hypotheses To Add",
            "",
            "1. `tail_zero_linked_flow` is a post-event volatility-cluster seed for the lower/deep VEV strip, especially `VEV_4000`, `VEV_4500`, `VEV_5000`, and `VEV_5100`.",
            "2. The event is more useful as a no-short and passive-permission filter than as a standalone long entry; the execution-aware tail-zero alpha report already rejects robust long-entry promotion.",
            "3. Volatility regime should gate IV/smile residual use: deep ITM `VEV_4000`/`VEV_4500` can sit near intrinsic with weak vega, so residual signals need solver-status, vega, and boundary guards.",
            "4. V10's local ceiling means more schedule packing is low-value; a new edge needs a live, ex-ante regime selector that explains when the schedule-like action family should be allowed or suppressed.",
            "5. The next test should cross tab candidate markout by `pre_vol_regime`, `tail_zero_window`, `rolling_vol_30`, `atr_30`, `volume_z_50`, and IV solver health before translating another strategy.",
            "",
            "## Execution Rule",
            "",
            "Do not promote a volatility-clustering idea from mid-return alone. Require executable bid/ask markout, all-day split stability, and a local `InterceptFill` replay with actual fills.",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="ROUND_3")
    parser.add_argument("--v10-actions", type=Path, default=DEFAULT_V10_ACTIONS)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tape = load_market_tape(args.data_dir)
    trades = load_trades(args.data_dir)
    events = detect_tail_zero_flow_events(trades)
    event_stats = _tail_zero_stats(events)
    vol = build_volatility_frame(tape)
    tail_summary, regime_summary = summarize_tail_zero_volatility(vol, event_stats)
    actions = load_v10_actions(args.v10_actions)
    action_summary = summarize_v10_action_volatility(vol, actions)
    overlap = summarize_tail_zero_v10_overlap(event_stats, actions)

    tail_top = tail_summary[
        tail_summary["product"].isin(["VEV_4000", "VEV_4500", "VEV_5000", "VEV_5100", "VELVETFRUIT_EXTRACT"])
    ].sort_values(["min_linked_count", "future_abs_move_100_ratio"], ascending=[False, False])
    regime_top = regime_summary[
        regime_summary["product"].isin(["VEV_4000", "VEV_4500", "VEV_5000", "VEV_5100"])
    ].sort_values(["min_linked_count", "product", "pre_vol_regime"], ascending=[False, True, True])

    payload = {
        "event_count": int(len(event_stats)),
        "tail_zero_volatility": _records(tail_summary),
        "tail_zero_volatility_top": _records(tail_top, n=12),
        "tail_zero_regime_split": _records(regime_summary),
        "tail_zero_regime_split_top": _records(regime_top, n=18),
        "v10_action_volatility": _records(action_summary),
        "v10_action_volatility_top": _records(action_summary, n=12),
        "v10_tail_zero_overlap": _records(overlap, n=12),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    write_markdown(payload, args.out_md)
    print(f"events={payload['event_count']}")
    print(f"wrote={args.out_json}")
    print(f"wrote={args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
