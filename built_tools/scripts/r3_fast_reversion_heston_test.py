#!/usr/bin/env python3
"""Test a fast-reversion Heston-style residual on Round 3 vouchers.

This is a research harness, not a production strategy. It treats the observed
voucher IV smile as a fast mean-reverting state: current smile coefficients are
shrunk toward a rolling long-run smile over the option's remaining TTE. The
resulting model price is tested as an executable rich/cheap signal.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analyzer.options_pricer import bs_call  # noqa: E402
from src.analyzer.r3.loaders import load_market_tape, load_option_chain_view  # noqa: E402
from src.options.r3 import R3_DAYS_PER_YEAR, R3_OPTION_PRODUCTS  # noqa: E402

DEFAULT_OUT_JSON = ROOT / "reports" / "round-3" / "fast-reversion-heston-test.json"
DEFAULT_OUT_MD = ROOT / "reports" / "round-3" / "fast-reversion-heston-test.md"
DEFAULT_HORIZONS = (50, 100, 200, 300, 500, 1000)
DEFAULT_HALF_LIVES = (10, 25, 50, 100, 250)
DEFAULT_THRESHOLDS = (1.0, 2.0, 5.0, 10.0, 20.0)
COEFF_COLS = ("heston_a", "heston_b", "heston_c")


def _clean(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (np.floating, np.integer)):
        return _clean(value.item())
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


def _finite_mean(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return float(values.mean()) if not values.empty else math.nan


def _hit_rate(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return float((values > 0).mean()) if not values.empty else math.nan


def _decay_average(kappa: float, tte: pd.Series) -> pd.Series:
    x = (kappa * pd.to_numeric(tte, errors="coerce").clip(lower=1e-12)).clip(lower=1e-12)
    return (1.0 - np.exp(-x)) / x


def _fit_current_smile(chain: pd.DataFrame, *, min_vega: float) -> pd.DataFrame:
    """Fit current quadratic IV smile coefficients per day/timestamp."""
    valid = chain[
        chain["iv"].notna()
        & chain["moneyness"].notna()
        & chain["iv_solver_status"].eq("converged")
        & pd.to_numeric(chain["vega"], errors="coerce").ge(min_vega)
    ].copy()
    rows: list[dict[str, Any]] = []
    for (day, timestamp), group in valid.groupby(["day", "timestamp"], sort=False):
        clean = group.replace([np.inf, -np.inf], np.nan).dropna(subset=["iv", "moneyness"])
        if len(clean) < 3:
            continue
        try:
            coeffs = np.polyfit(clean["moneyness"].astype(float), clean["iv"].astype(float), 2)
        except np.linalg.LinAlgError:
            continue
        pred = np.polyval(coeffs, clean["moneyness"].astype(float))
        residuals = clean["iv"].astype(float).to_numpy() - pred
        ss_res = float(np.sum(residuals**2))
        ss_tot = float(np.sum((clean["iv"].astype(float) - clean["iv"].astype(float).mean()) ** 2))
        r2 = 1.0 if ss_tot < 1e-12 and ss_res < 1e-12 else 0.0 if ss_tot < 1e-12 else 1.0 - ss_res / ss_tot
        rows.append(
            {
                "day": int(day),
                "timestamp": int(timestamp),
                "heston_a": float(coeffs[0]),
                "heston_b": float(coeffs[1]),
                "heston_c": float(coeffs[2]),
                "heston_fit_r2": float(r2),
                "heston_fit_points": int(len(clean)),
            }
        )
    return pd.DataFrame(rows)


def _add_reverted_smile(
    chain: pd.DataFrame,
    current_smile: pd.DataFrame,
    *,
    half_life_ticks: int,
    theta_span: int,
    state_span: int,
) -> pd.DataFrame:
    """Add fast-reverted IV and model price columns for one half-life."""
    if current_smile.empty:
        return pd.DataFrame()

    unique_ts = chain.groupby("day")["timestamp"].nunique()
    ticks_per_day = max(int(unique_ts.median()), 1)
    ticks_per_year = ticks_per_day * R3_DAYS_PER_YEAR
    kappa = math.log(2.0) / max(float(half_life_ticks) / float(ticks_per_year), 1e-12)

    frames: list[pd.DataFrame] = []
    for day, group in current_smile.sort_values(["day", "timestamp"]).groupby("day", sort=False):
        work = group.copy()
        for col in COEFF_COLS:
            theta = work[col].ewm(span=theta_span, adjust=False, min_periods=max(3, theta_span // 5)).mean()
            state = work[col].ewm(span=state_span, adjust=False, min_periods=1).mean()
            decay = _decay_average(kappa, pd.Series([float(chain.loc[chain["day"].eq(day), "tte"].iloc[0])] * len(work), index=work.index))
            reverted = theta + (state - theta) * decay
            work[f"{col}_theta"] = theta
            work[f"{col}_state"] = state
            work[f"{col}_reverted"] = reverted
        work["heston_half_life_ticks"] = int(half_life_ticks)
        work["heston_kappa_year"] = float(kappa)
        frames.append(work)

    smile = pd.concat(frames, ignore_index=True)
    enriched = chain.merge(
        smile[
            [
                "day",
                "timestamp",
                "heston_half_life_ticks",
                "heston_kappa_year",
                "heston_fit_r2",
                "heston_fit_points",
                *[f"{col}_reverted" for col in COEFF_COLS],
            ]
        ],
        on=["day", "timestamp"],
        how="inner",
    )
    if enriched.empty:
        return enriched

    m = pd.to_numeric(enriched["moneyness"], errors="coerce")
    iv = (
        enriched["heston_a_reverted"] * m * m
        + enriched["heston_b_reverted"] * m
        + enriched["heston_c_reverted"]
    ).clip(lower=1e-4, upper=5.0)
    enriched["heston_iv"] = iv
    model_prices: list[float] = []
    for row in enriched.itertuples(index=False):
        if not all(
            math.isfinite(float(value))
            for value in (row.underlying_mid, row.strike, row.tte, row.heston_iv)
        ):
            model_prices.append(math.nan)
            continue
        price, _ = bs_call(float(row.underlying_mid), float(row.strike), float(row.tte), float(row.heston_iv))
        model_prices.append(float(price))
    enriched["heston_model_price"] = model_prices
    enriched["heston_price_residual"] = pd.to_numeric(enriched["mid"], errors="coerce") - enriched["heston_model_price"]
    return enriched.replace([np.inf, -np.inf], np.nan)


def _build_markouts(model_rows: pd.DataFrame, *, horizons: Iterable[int]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if model_rows.empty:
        return pd.DataFrame()
    for (half_life, day, product), group in model_rows.groupby(
        ["heston_half_life_ticks", "day", "product"], sort=False
    ):
        g = group.sort_values("timestamp").reset_index(drop=True)
        ts = pd.to_numeric(g["timestamp"], errors="coerce").to_numpy(dtype="int64")
        bid = pd.to_numeric(g["best_bid"], errors="coerce").to_numpy(dtype="float64")
        ask = pd.to_numeric(g["best_ask"], errors="coerce").to_numpy(dtype="float64")
        mid = pd.to_numeric(g["mid"], errors="coerce").to_numpy(dtype="float64")
        residual = pd.to_numeric(g["heston_price_residual"], errors="coerce").to_numpy(dtype="float64")
        heston_iv = pd.to_numeric(g["heston_iv"], errors="coerce").to_numpy(dtype="float64")
        fit_r2 = pd.to_numeric(g["heston_fit_r2"], errors="coerce").to_numpy(dtype="float64")
        for horizon in horizons:
            horizon = int(horizon)
            for i, timestamp in enumerate(ts):
                future_idx = int(np.searchsorted(ts, timestamp + horizon * 100, side="left"))
                if future_idx >= len(ts):
                    continue
                vals = (bid[i], ask[i], mid[i], bid[future_idx], ask[future_idx], mid[future_idx], residual[i])
                if not all(math.isfinite(float(value)) for value in vals):
                    continue
                passive_bid1 = bid[i] + 1.0
                passive_ask1 = ask[i] - 1.0
                passive_long_feasible = passive_bid1 < ask[i]
                passive_short_feasible = passive_ask1 > bid[i]
                rows.append(
                    {
                        "heston_half_life_ticks": int(half_life),
                        "day": int(day),
                        "timestamp": int(timestamp),
                        "target_product": str(product),
                        "horizon": horizon,
                        "heston_price_residual": float(residual[i]),
                        "heston_iv": float(heston_iv[i]),
                        "heston_fit_r2": float(fit_r2[i]),
                        "current_mid": float(mid[i]),
                        "current_best_bid": float(bid[i]),
                        "current_best_ask": float(ask[i]),
                        "future_mid_return": float(mid[future_idx] - mid[i]),
                        "passive_bid1_feasible": bool(passive_long_feasible),
                        "passive_ask1_feasible": bool(passive_short_feasible),
                        "buy_ask_exit_bid": float(bid[future_idx] - ask[i]),
                        "passive_bid1_exit_bid": float(bid[future_idx] - passive_bid1)
                        if passive_long_feasible
                        else math.nan,
                        "sell_bid_exit_ask": float(bid[i] - ask[future_idx]),
                        "passive_ask1_exit_ask": float(passive_ask1 - ask[future_idx])
                        if passive_short_feasible
                        else math.nan,
                    }
                )
    return pd.DataFrame(rows)


def _score_signal(
    signal: pd.DataFrame,
    baseline: pd.DataFrame,
    *,
    side: str,
    threshold: float,
    min_samples: int,
) -> dict[str, Any] | None:
    if signal.empty:
        return None
    day_stats = (
        signal.groupby("day", as_index=False)
        .agg(
            signal_count=("timestamp", "count"),
            residual=("heston_price_residual", "mean"),
            buy_ask_exit_bid=("buy_ask_exit_bid", "mean"),
            passive_bid1_exit_bid=("passive_bid1_exit_bid", "mean"),
            sell_bid_exit_ask=("sell_bid_exit_ask", "mean"),
            passive_ask1_exit_ask=("passive_ask1_exit_ask", "mean"),
        )
        .sort_values("day")
    )
    row = {
        "side": side,
        "threshold": float(threshold),
        "signal_count": int(len(signal)),
        "baseline_count": int(len(baseline)),
        "day_count": int(signal["day"].nunique()),
        "day_metrics": day_stats.to_dict("records"),
        "event_residual": _finite_mean(signal["heston_price_residual"]),
        "event_buy_ask_exit_bid": _finite_mean(signal["buy_ask_exit_bid"]),
        "event_passive_bid1_exit_bid": _finite_mean(signal["passive_bid1_exit_bid"]),
        "event_sell_bid_exit_ask": _finite_mean(signal["sell_bid_exit_ask"]),
        "event_passive_ask1_exit_ask": _finite_mean(signal["passive_ask1_exit_ask"]),
        "baseline_buy_ask_exit_bid": _finite_mean(baseline["buy_ask_exit_bid"]),
        "baseline_sell_bid_exit_ask": _finite_mean(baseline["sell_bid_exit_ask"]),
        "buy_ask_exit_bid_hit_rate": _hit_rate(signal["buy_ask_exit_bid"]),
        "passive_bid1_exit_bid_hit_rate": _hit_rate(signal["passive_bid1_exit_bid"]),
        "sell_bid_exit_ask_hit_rate": _hit_rate(signal["sell_bid_exit_ask"]),
        "passive_ask1_exit_ask_hit_rate": _hit_rate(signal["passive_ask1_exit_ask"]),
        "passive_long_feasible_count": int(signal["passive_bid1_feasible"].sum()),
        "passive_short_feasible_count": int(signal["passive_ask1_feasible"].sum()),
    }
    row["min_day_buy_ask_exit_bid"] = float(day_stats["buy_ask_exit_bid"].min()) if not day_stats.empty else math.nan
    row["min_day_passive_bid1_exit_bid"] = (
        float(day_stats["passive_bid1_exit_bid"].min()) if not day_stats.empty else math.nan
    )
    row["min_day_sell_bid_exit_ask"] = float(day_stats["sell_bid_exit_ask"].min()) if not day_stats.empty else math.nan
    row["min_day_passive_ask1_exit_ask"] = (
        float(day_stats["passive_ask1_exit_ask"].min()) if not day_stats.empty else math.nan
    )
    enough = int(row["signal_count"]) >= min_samples and int(row["day_count"]) >= 3
    enough_passive_long = int(row["passive_long_feasible_count"]) >= min_samples and int(row["day_count"]) >= 3
    enough_passive_short = int(row["passive_short_feasible_count"]) >= min_samples and int(row["day_count"]) >= 3
    row["passed_aggressive_long"] = bool(
        side == "long"
        and enough
        and float(row["event_buy_ask_exit_bid"]) > 0
        and float(row["min_day_buy_ask_exit_bid"]) > 0
    )
    row["passed_passive_long"] = bool(
        side == "long"
        and enough_passive_long
        and float(row["event_passive_bid1_exit_bid"]) > 0
        and float(row["min_day_passive_bid1_exit_bid"]) > 0
    )
    row["passed_aggressive_short"] = bool(
        side == "short"
        and enough
        and float(row["event_sell_bid_exit_ask"]) > 0
        and float(row["min_day_sell_bid_exit_ask"]) > 0
    )
    row["passed_passive_short"] = bool(
        side == "short"
        and enough_passive_short
        and float(row["event_passive_ask1_exit_ask"]) > 0
        and float(row["min_day_passive_ask1_exit_ask"]) > 0
    )
    return row


def evaluate_model(markouts: pd.DataFrame, *, thresholds: Iterable[float], min_samples: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if markouts.empty:
        return pd.DataFrame()
    for (half_life, product, horizon), group in markouts.groupby(
        ["heston_half_life_ticks", "target_product", "horizon"], sort=False
    ):
        baseline = group.copy()
        for threshold in thresholds:
            threshold = float(threshold)
            long_signal = group[group["heston_price_residual"].le(-threshold)]
            short_signal = group[group["heston_price_residual"].ge(threshold)]
            for side, signal in (("long", long_signal), ("short", short_signal)):
                scored = _score_signal(signal, baseline, side=side, threshold=threshold, min_samples=min_samples)
                if scored is None:
                    continue
                scored.update(
                    {
                        "heston_half_life_ticks": int(half_life),
                        "target_product": str(product),
                        "horizon": int(horizon),
                    }
                )
                rows.append(scored)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        [
            "passed_passive_long",
            "passed_aggressive_long",
            "passed_passive_short",
            "passed_aggressive_short",
            "event_passive_bid1_exit_bid",
            "event_passive_ask1_exit_ask",
        ],
        ascending=[False, False, False, False, False, False],
    ).reset_index(drop=True)


def _top_rows(results: pd.DataFrame, metric: str, *, side: str, n: int = 12) -> list[dict[str, Any]]:
    if results.empty or metric not in results.columns:
        return []
    subset = results[results["side"].eq(side)].copy()
    if subset.empty:
        return []
    pass_col = "passed_passive_long" if side == "long" else "passed_passive_short"
    if pass_col in subset.columns:
        subset = subset.sort_values([pass_col, metric], ascending=[False, False])
    else:
        subset = subset.sort_values(metric, ascending=False)
    return [_clean(row) for row in subset.head(n).to_dict("records")]


def _write_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# Round 3 Fast-Reversion Heston Test",
        "",
        "## Setup",
        "",
        f"- Data: `{payload['data_dir']}`",
        f"- Half-lives tested: `{payload['half_life_ticks']}` tape ticks",
        f"- Thresholds tested: `{payload['thresholds']}` price ticks",
        f"- Horizons tested: `{payload['horizons']}` tape ticks",
        f"- Smile theta span: `{payload['theta_span']}` ticks",
        f"- Smile state span: `{payload['state_span']}` ticks",
        "",
        "## Verdict",
        "",
    ]
    pass_counts = payload["pass_counts"]
    if sum(pass_counts.values()) == 0:
        lines.append("No fast-reversion Heston residual rule passed the all-day executable gate.")
    else:
        lines.append(
            "Passed rules: "
            + ", ".join(f"`{name}={count}`" for name, count in pass_counts.items())
            + "."
        )
    lines.extend(
        [
            "",
            "The residual should be read as a candidate filter only. Promotion still requires a replayable Trader variant because the markout test does not prove fills.",
            "",
            "## Best Cheap/Long Rows",
            "",
            "| half-life | product | horizon | threshold | n | aggressive | min day aggr | passive | min day passive | hit | residual |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in payload["top_long_passive"]:
        lines.append(
            f"| {row['heston_half_life_ticks']} | `{row['target_product']}` | {row['horizon']} | "
            f"{_fmt(row['threshold'])} | {row['signal_count']} | {_fmt(row['event_buy_ask_exit_bid'])} | "
            f"{_fmt(row['min_day_buy_ask_exit_bid'])} | {_fmt(row['event_passive_bid1_exit_bid'])} | "
            f"{_fmt(row['min_day_passive_bid1_exit_bid'])} | {_fmt(row['passive_bid1_exit_bid_hit_rate'])} | "
            f"{_fmt(row['event_residual'])} |"
        )
    lines.extend(
        [
            "",
            "## Best Rich/Short Rows",
            "",
            "| half-life | product | horizon | threshold | n | aggressive | min day aggr | passive | min day passive | hit | residual |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in payload["top_short_passive"]:
        lines.append(
            f"| {row['heston_half_life_ticks']} | `{row['target_product']}` | {row['horizon']} | "
            f"{_fmt(row['threshold'])} | {row['signal_count']} | {_fmt(row['event_sell_bid_exit_ask'])} | "
            f"{_fmt(row['min_day_sell_bid_exit_ask'])} | {_fmt(row['event_passive_ask1_exit_ask'])} | "
            f"{_fmt(row['min_day_passive_ask1_exit_ask'])} | {_fmt(row['passive_ask1_exit_ask_hit_rate'])} | "
            f"{_fmt(row['event_residual'])} |"
        )
    lines.extend(
        [
            "",
            "## Gate",
            "",
            "- `passed_aggressive_long`: residual says cheap, buy current ask, exit future bid; mean and every day must be positive.",
            "- `passed_passive_long`: residual says cheap, post bid+1 inside spread, exit future bid; feasible count, mean, and every day must be positive.",
            "- `passed_aggressive_short`: residual says rich, sell current bid, exit future ask; mean and every day must be positive.",
            "- `passed_passive_short`: residual says rich, post ask-1 inside spread, exit future ask; feasible count, mean, and every day must be positive.",
            "",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def _parse_numbers(raw: str, cast: type = int) -> tuple:
    return tuple(cast(part.strip()) for part in raw.split(",") if part.strip())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="ROUND_3")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    parser.add_argument("--horizons", default=",".join(str(v) for v in DEFAULT_HORIZONS))
    parser.add_argument("--half-lives", default=",".join(str(v) for v in DEFAULT_HALF_LIVES))
    parser.add_argument("--thresholds", default=",".join(str(v) for v in DEFAULT_THRESHOLDS))
    parser.add_argument("--theta-span", type=int, default=500)
    parser.add_argument("--state-span", type=int, default=25)
    parser.add_argument("--min-vega", type=float, default=5.0)
    parser.add_argument("--min-samples", type=int, default=30)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    horizons = _parse_numbers(args.horizons, int)
    half_lives = _parse_numbers(args.half_lives, int)
    thresholds = _parse_numbers(args.thresholds, float)

    tape = load_market_tape(args.data_dir)
    chain = load_option_chain_view(args.data_dir, market_tape=tape, fit_smile=False)
    chain = chain[chain["product"].isin(R3_OPTION_PRODUCTS)].copy()
    current_smile = _fit_current_smile(chain, min_vega=args.min_vega)

    model_frames = [
        _add_reverted_smile(
            chain,
            current_smile,
            half_life_ticks=half_life,
            theta_span=args.theta_span,
            state_span=args.state_span,
        )
        for half_life in half_lives
    ]
    model_rows = pd.concat([frame for frame in model_frames if not frame.empty], ignore_index=True)
    markouts = _build_markouts(model_rows, horizons=horizons)
    results = evaluate_model(markouts, thresholds=thresholds, min_samples=args.min_samples)

    pass_counts = {
        "aggressive_long": int(results["passed_aggressive_long"].sum()) if not results.empty else 0,
        "passive_long": int(results["passed_passive_long"].sum()) if not results.empty else 0,
        "aggressive_short": int(results["passed_aggressive_short"].sum()) if not results.empty else 0,
        "passive_short": int(results["passed_passive_short"].sum()) if not results.empty else 0,
    }
    payload = {
        "data_dir": args.data_dir,
        "horizons": list(horizons),
        "half_life_ticks": list(half_lives),
        "thresholds": list(thresholds),
        "theta_span": int(args.theta_span),
        "state_span": int(args.state_span),
        "min_vega": float(args.min_vega),
        "min_samples": int(args.min_samples),
        "chain_rows": int(len(chain)),
        "current_smile_rows": int(len(current_smile)),
        "model_rows": int(len(model_rows)),
        "markout_rows": int(len(markouts)),
        "result_rows": int(len(results)),
        "pass_counts": pass_counts,
        "top_long_passive": _top_rows(results, "event_passive_bid1_exit_bid", side="long"),
        "top_long_aggressive": _top_rows(results, "event_buy_ask_exit_bid", side="long"),
        "top_short_passive": _top_rows(results, "event_passive_ask1_exit_ask", side="short"),
        "top_short_aggressive": _top_rows(results, "event_sell_bid_exit_ask", side="short"),
        "results": [_clean(row) for row in results.to_dict("records")],
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    _write_markdown(payload, args.out_md)
    print(f"chain_rows={payload['chain_rows']} current_smile_rows={payload['current_smile_rows']}")
    print(f"model_rows={payload['model_rows']} markout_rows={payload['markout_rows']}")
    print(f"passes={pass_counts}")
    print(f"wrote={args.out_json}")
    print(f"wrote={args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
