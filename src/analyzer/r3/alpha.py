"""Round 3 alpha diagnostics for event-conditioned research signals."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import pandas as pd

from src.analyzer.r3.events import TAIL_ZERO_TARGET_PRODUCTS

DEFAULT_ALPHA_HORIZONS: tuple[int, ...] = (10, 20, 50, 100, 200, 300, 500)
DEFAULT_LINKED_COUNT_THRESHOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)


def _tail_zero_event_stats(events: pd.DataFrame) -> pd.DataFrame:
    columns = ["day", "timestamp", "tail_zero_linked_count", "tail_zero_tail_qty"]
    if events.empty:
        return pd.DataFrame(columns=columns)
    work = events[events["event_name"].eq("tail_zero_linked_flow")].copy()
    if work.empty:
        return pd.DataFrame(columns=columns)
    for col in ("tail_zero_linked_count", "tail_zero_tail_qty"):
        if col not in work.columns:
            work[col] = 0
        work[col] = pd.to_numeric(work[col], errors="coerce").fillna(0)
    return (
        work.groupby(["day", "timestamp"], as_index=False)
        .agg(
            tail_zero_linked_count=("tail_zero_linked_count", "max"),
            tail_zero_tail_qty=("tail_zero_tail_qty", "sum"),
        )
        .astype({"day": "int64", "timestamp": "int64"})
    )


def _finite_mean(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return float(values.mean()) if not values.empty else math.nan


def _hit_rate(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return float((values > 0).mean()) if not values.empty else math.nan


def build_tail_zero_markouts(
    market_tape: pd.DataFrame,
    events: pd.DataFrame,
    *,
    option_chain: pd.DataFrame | None = None,
    horizons: Iterable[int] = DEFAULT_ALPHA_HORIZONS,
    target_products: Iterable[str] = TAIL_ZERO_TARGET_PRODUCTS,
) -> pd.DataFrame:
    """Build per-timestamp markouts for tail-zero alpha evaluation.

    Horizons are expressed in exchange ticks, where one public tape tick is 100
    timestamp units.  All columns are current or forward markouts; callers must
    group only on current event membership.
    """
    event_stats = _tail_zero_event_stats(events)
    target_set = set(target_products)
    tape = market_tape[market_tape["product"].isin(target_set)].copy()
    if tape.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for (day_value, product), grp in tape.groupby(["day", "product"], sort=False):
        g = grp.sort_values("timestamp").reset_index(drop=True)
        timestamps = pd.to_numeric(g["timestamp"], errors="coerce").to_numpy(dtype="int64")
        mid = pd.to_numeric(g["mid"], errors="coerce").to_numpy(dtype="float64")
        bid = pd.to_numeric(g["best_bid"], errors="coerce").to_numpy(dtype="float64")
        ask = pd.to_numeric(g["best_ask"], errors="coerce").to_numpy(dtype="float64")
        day = int(day_value)
        for horizon in horizons:
            horizon = int(horizon)
            for i, timestamp in enumerate(timestamps):
                future_idx = int(np.searchsorted(timestamps, timestamp + horizon * 100, side="left"))
                if future_idx >= len(timestamps):
                    continue
                current_values = (mid[i], bid[i], ask[i], mid[future_idx], bid[future_idx], ask[future_idx])
                if not all(math.isfinite(float(value)) for value in current_values):
                    continue
                passive_bid1 = bid[i] + 1.0
                short_ask1 = ask[i] - 1.0
                passive_feasible = passive_bid1 < ask[i]
                short_feasible = short_ask1 > bid[i]
                rows.append(
                    {
                        "day": day,
                        "timestamp": int(timestamp),
                        "target_product": str(product),
                        "horizon": horizon,
                        "current_best_bid": bid[i],
                        "current_best_ask": ask[i],
                        "future_mid_return": mid[future_idx] - mid[i],
                        "passive_bid1": passive_bid1,
                        "short_ask1": short_ask1,
                        "buy_ask_exit_bid": bid[future_idx] - ask[i],
                        "buy_ask_exit_mid": mid[future_idx] - ask[i],
                        "passive_bid1_exit_bid": bid[future_idx] - passive_bid1 if passive_feasible else math.nan,
                        "passive_bid1_exit_mid": mid[future_idx] - passive_bid1 if passive_feasible else math.nan,
                        "passive_bid1_feasible": passive_feasible,
                        "short_ask1_exit_mid": short_ask1 - mid[future_idx] if short_feasible else math.nan,
                        "short_ask1_exit_ask": short_ask1 - ask[future_idx] if short_feasible else math.nan,
                        "short_ask1_feasible": short_feasible,
                    }
                )
    markouts = pd.DataFrame(rows)
    if markouts.empty:
        return markouts
    markouts = markouts.merge(event_stats, on=["day", "timestamp"], how="left")
    markouts["tail_zero_linked_count"] = (
        pd.to_numeric(markouts["tail_zero_linked_count"], errors="coerce").fillna(-1).astype("int64")
    )
    markouts["tail_zero_tail_qty"] = pd.to_numeric(markouts["tail_zero_tail_qty"], errors="coerce").fillna(0.0)
    if option_chain is not None and not option_chain.empty:
        opt_cols = [
            "day",
            "timestamp",
            "product",
            "underlying_mid",
            "strike",
            "intrinsic",
            "parity_edge",
            "smile_residual",
            "fit_quality",
            "iv_solver_status",
        ]
        present = [col for col in opt_cols if col in option_chain.columns]
        chain = option_chain[present].rename(columns={"product": "target_product"})
        markouts = markouts.merge(chain, on=["day", "timestamp", "target_product"], how="left")
        for col in ("underlying_mid", "strike", "intrinsic", "smile_residual", "fit_quality"):
            if col not in markouts.columns:
                markouts[col] = math.nan
            markouts[col] = pd.to_numeric(markouts[col], errors="coerce")
        markouts["passive_intrinsic_edge"] = markouts["intrinsic"] - markouts["passive_bid1"]
        markouts["ask_intrinsic_edge"] = markouts["intrinsic"] - markouts["current_best_ask"]
        markouts["passive_parity_edge"] = (
            markouts["passive_bid1"] + markouts["strike"] - markouts["underlying_mid"]
        )
        markouts["short_parity_edge"] = (
            markouts["short_ask1"] + markouts["strike"] - markouts["underlying_mid"]
        )
    return markouts.sort_values(["target_product", "horizon", "day", "timestamp"]).reset_index(drop=True)


def evaluate_tail_zero_alpha(
    market_tape: pd.DataFrame,
    events: pd.DataFrame,
    *,
    horizons: Iterable[int] = DEFAULT_ALPHA_HORIZONS,
    target_products: Iterable[str] = TAIL_ZERO_TARGET_PRODUCTS,
    linked_count_thresholds: Iterable[int] = DEFAULT_LINKED_COUNT_THRESHOLDS,
    min_samples: int = 20,
) -> pd.DataFrame:
    """Score tail-zero predictive and execution alpha by threshold/product/horizon."""
    markouts = build_tail_zero_markouts(
        market_tape,
        events,
        horizons=horizons,
        target_products=target_products,
    )
    if markouts.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    metric_cols = (
        "future_mid_return",
        "buy_ask_exit_bid",
        "buy_ask_exit_mid",
        "passive_bid1_exit_bid",
        "passive_bid1_exit_mid",
        "short_ask1_exit_mid",
        "short_ask1_exit_ask",
    )
    for min_linked in linked_count_thresholds:
        min_linked = int(min_linked)
        work = markouts.copy()
        work["is_signal"] = work["tail_zero_linked_count"].ge(min_linked)
        for (target, horizon), group in work.groupby(["target_product", "horizon"], sort=False):
            signal = group[group["is_signal"]]
            baseline = group[~group["is_signal"]]
            if signal.empty:
                continue
            event_count = int(len(signal))
            baseline_count = int(len(baseline))
            day_stats = (
                signal.groupby("day", as_index=False)
                .agg(
                    event_count=("timestamp", "count"),
                    future_mid_return=("future_mid_return", "mean"),
                    passive_bid1_exit_bid=("passive_bid1_exit_bid", "mean"),
                    short_ask1_exit_mid=("short_ask1_exit_mid", "mean"),
                    buy_ask_exit_bid=("buy_ask_exit_bid", "mean"),
                )
                .sort_values("day")
            )
            row: dict[str, object] = {
                "min_linked_count": min_linked,
                "target_product": str(target),
                "horizon": int(horizon),
                "event_count": event_count,
                "baseline_count": baseline_count,
                "day_count": int(signal["day"].nunique()),
                "passive_bid1_feasible_count": int(signal["passive_bid1_feasible"].sum()),
                "passive_bid1_feasible_rate": float(signal["passive_bid1_feasible"].mean()),
                "short_ask1_feasible_count": int(signal["short_ask1_feasible"].sum()),
                "short_ask1_feasible_rate": float(signal["short_ask1_feasible"].mean()),
                "day_metrics": day_stats.to_dict("records"),
            }
            for metric in metric_cols:
                event_mean = _finite_mean(signal[metric])
                baseline_mean = _finite_mean(baseline[metric])
                row[f"event_{metric}"] = event_mean
                row[f"baseline_{metric}"] = baseline_mean
                row[f"{metric}_alpha"] = event_mean - baseline_mean if math.isfinite(event_mean) and math.isfinite(baseline_mean) else math.nan
                row[f"{metric}_hit_rate"] = _hit_rate(signal[metric])
            row["min_day_future_mid_return"] = _finite_mean(day_stats["future_mid_return"]) if day_stats.empty else float(day_stats["future_mid_return"].min())
            row["min_day_passive_bid1_exit_bid"] = (
                _finite_mean(day_stats["passive_bid1_exit_bid"])
                if day_stats.empty
                else float(day_stats["passive_bid1_exit_bid"].min())
            )
            row["max_day_short_ask1_exit_mid"] = (
                _finite_mean(day_stats["short_ask1_exit_mid"])
                if day_stats.empty
                else float(day_stats["short_ask1_exit_mid"].max())
            )
            row["min_day_buy_ask_exit_bid"] = (
                _finite_mean(day_stats["buy_ask_exit_bid"])
                if day_stats.empty
                else float(day_stats["buy_ask_exit_bid"].min())
            )
            enough = event_count >= min_samples and int(row["day_count"]) >= 3
            enough_passive = (
                int(row["passive_bid1_feasible_count"]) >= min_samples and int(row["day_count"]) >= 3
            )
            enough_short = int(row["short_ask1_feasible_count"]) >= min_samples and int(row["day_count"]) >= 3
            row["passed_predictive_mid"] = bool(
                enough
                and float(row["event_future_mid_return"]) > float(row["baseline_future_mid_return"])
                and float(row["min_day_future_mid_return"]) > 0
            )
            row["passed_tradeable_passive_long"] = bool(
                enough_passive
                and float(row["event_passive_bid1_exit_bid"]) > 0
                and float(row["min_day_passive_bid1_exit_bid"]) > 0
            )
            row["passed_aggressive_long"] = bool(
                enough
                and float(row["event_buy_ask_exit_bid"]) > 0
                and float(row["min_day_buy_ask_exit_bid"]) > 0
            )
            row["passed_short_guard"] = bool(
                enough_short
                and float(row["event_short_ask1_exit_mid"]) < 0
                and float(row["max_day_short_ask1_exit_mid"]) < 0
            )
            row["short_guard_avoided_mid_loss"] = -float(row["event_short_ask1_exit_mid"])
            rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["passed_tradeable_passive_long", "passed_short_guard", "short_guard_avoided_mid_loss"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def _score_rule_group(
    signal: pd.DataFrame,
    baseline: pd.DataFrame,
    *,
    rule_name: str,
    rule_family: str,
    target: str,
    horizon: int,
    min_samples: int,
) -> dict[str, object] | None:
    if signal.empty:
        return None
    day_stats = (
        signal.groupby("day", as_index=False)
        .agg(
            signal_count=("timestamp", "count"),
            future_mid_return=("future_mid_return", "mean"),
            passive_bid1_exit_bid=("passive_bid1_exit_bid", "mean"),
            short_ask1_exit_mid=("short_ask1_exit_mid", "mean"),
            buy_ask_exit_bid=("buy_ask_exit_bid", "mean"),
            passive_intrinsic_edge=("passive_intrinsic_edge", "mean"),
            smile_residual=("smile_residual", "mean"),
        )
        .sort_values("day")
    )
    row: dict[str, object] = {
        "rule_name": rule_name,
        "rule_family": rule_family,
        "target_product": str(target),
        "horizon": int(horizon),
        "signal_count": int(len(signal)),
        "baseline_count": int(len(baseline)),
        "day_count": int(signal["day"].nunique()),
        "day_metrics": day_stats.to_dict("records"),
        "event_future_mid_return": _finite_mean(signal["future_mid_return"]),
        "baseline_future_mid_return": _finite_mean(baseline["future_mid_return"]),
        "event_passive_bid1_exit_bid": _finite_mean(signal["passive_bid1_exit_bid"]),
        "baseline_passive_bid1_exit_bid": _finite_mean(baseline["passive_bid1_exit_bid"]),
        "event_buy_ask_exit_bid": _finite_mean(signal["buy_ask_exit_bid"]),
        "event_short_ask1_exit_mid": _finite_mean(signal["short_ask1_exit_mid"]),
        "event_passive_intrinsic_edge": _finite_mean(signal.get("passive_intrinsic_edge", pd.Series(dtype=float))),
        "event_smile_residual": _finite_mean(signal.get("smile_residual", pd.Series(dtype=float))),
        "passive_bid1_exit_bid_hit_rate": _hit_rate(signal["passive_bid1_exit_bid"]),
        "short_ask1_exit_mid_hit_rate": _hit_rate(signal["short_ask1_exit_mid"]),
    }
    row["future_mid_return_alpha"] = (
        float(row["event_future_mid_return"]) - float(row["baseline_future_mid_return"])
        if math.isfinite(float(row["event_future_mid_return"])) and math.isfinite(float(row["baseline_future_mid_return"]))
        else math.nan
    )
    row["passive_bid1_exit_bid_alpha"] = (
        float(row["event_passive_bid1_exit_bid"]) - float(row["baseline_passive_bid1_exit_bid"])
        if math.isfinite(float(row["event_passive_bid1_exit_bid"]))
        and math.isfinite(float(row["baseline_passive_bid1_exit_bid"]))
        else math.nan
    )
    row["min_day_passive_bid1_exit_bid"] = (
        float(day_stats["passive_bid1_exit_bid"].min()) if not day_stats.empty else math.nan
    )
    row["max_day_short_ask1_exit_mid"] = (
        float(day_stats["short_ask1_exit_mid"].max()) if not day_stats.empty else math.nan
    )
    row["min_day_future_mid_return"] = float(day_stats["future_mid_return"].min()) if not day_stats.empty else math.nan
    enough = int(row["signal_count"]) >= min_samples and int(row["day_count"]) >= 3
    row["passed_tradeable_passive_long"] = bool(
        rule_family == "long_filter"
        and enough
        and float(row["event_passive_bid1_exit_bid"]) > 0
        and float(row["min_day_passive_bid1_exit_bid"]) > 0
    )
    row["passed_short_guard"] = bool(
        rule_family == "short_guard"
        and enough
        and float(row["event_short_ask1_exit_mid"]) < 0
        and float(row["max_day_short_ask1_exit_mid"]) < 0
    )
    row["short_guard_avoided_mid_loss"] = -float(row["event_short_ask1_exit_mid"])
    return row


def evaluate_tail_zero_paired_alpha(
    market_tape: pd.DataFrame,
    events: pd.DataFrame,
    option_chain: pd.DataFrame,
    *,
    horizons: Iterable[int] = DEFAULT_ALPHA_HORIZONS,
    target_products: Iterable[str] = TAIL_ZERO_TARGET_PRODUCTS,
    linked_count_thresholds: Iterable[int] = (2, 3),
    min_samples: int = 20,
) -> pd.DataFrame:
    """Score tail-zero paired with fair-value and rich-short filters."""
    markouts = build_tail_zero_markouts(
        market_tape,
        events,
        option_chain=option_chain,
        horizons=horizons,
        target_products=target_products,
    )
    if markouts.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for min_linked in linked_count_thresholds:
        linked_mask = markouts["tail_zero_linked_count"].ge(int(min_linked))
        for (target, horizon), group in markouts.groupby(["target_product", "horizon"], sort=False):
            target = str(target)
            baseline = group[~linked_mask.loc[group.index]]
            tail = group[linked_mask.loc[group.index]]
            if tail.empty:
                continue
            rules: list[tuple[str, str, pd.Series]] = []
            if target in {"VEV_4000", "VEV_4500"}:
                for edge in (0.0, 2.0, 5.0):
                    rules.append(
                        (
                            f"tail_l{min_linked}_parity_cheap_intrinsic_ge_{int(edge)}",
                            "long_filter",
                            tail["passive_bid1_feasible"] & tail["passive_intrinsic_edge"].ge(edge),
                        )
                    )
                for edge in (0.0, 2.0, 5.0):
                    rules.append(
                        (
                            f"tail_l{min_linked}_parity_rich_short_edge_ge_{int(edge)}",
                            "short_guard",
                            tail["short_ask1_feasible"] & tail["short_parity_edge"].ge(edge),
                        )
                    )
            if target in {"VEV_5000", "VEV_5100", "VEV_5200"}:
                fit_ok = tail["fit_quality"].ge(0.75)
                for threshold in (-0.005, -0.01, -0.02):
                    rules.append(
                        (
                            f"tail_l{min_linked}_smile_cheap_resid_le_{abs(threshold):.3f}",
                            "long_filter",
                            tail["passive_bid1_feasible"] & fit_ok & tail["smile_residual"].le(threshold),
                        )
                    )
                for threshold in (0.005, 0.01, 0.02):
                    rules.append(
                        (
                            f"tail_l{min_linked}_smile_rich_short_resid_ge_{threshold:.3f}",
                            "short_guard",
                            tail["short_ask1_feasible"] & fit_ok & tail["smile_residual"].ge(threshold),
                        )
                    )
            for rule_name, rule_family, rule_mask in rules:
                signal = tail[rule_mask.fillna(False)]
                scored = _score_rule_group(
                    signal,
                    baseline,
                    rule_name=rule_name,
                    rule_family=rule_family,
                    target=target,
                    horizon=int(horizon),
                    min_samples=min_samples,
                )
                if scored is not None:
                    rows.append(scored)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        ["passed_tradeable_passive_long", "passed_short_guard", "short_guard_avoided_mid_loss"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
