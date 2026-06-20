"""Candidate-rule schema and conservative generation helpers."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

import pandas as pd

from src.analyzer.r3.schemas import CREATED_BY_VERSION, canonical_json, validate_candidate_spec


def make_candidate_id(payload: Mapping[str, Any]) -> str:
    base = canonical_json(payload)
    return "r3cand_" + hashlib.sha1(base.encode("utf-8")).hexdigest()[:12]


def candidate_from_event_score(
    *,
    event_name: str,
    target_product: str,
    horizon: int,
    mean_markout: float,
    sample_count: int,
    parent_event_ids: list[str],
    parent_study_ids: list[str],
    per_day_metrics: list[dict[str, Any]],
    leave_one_day_out: list[dict[str, Any]],
    hit_rate: float,
    executable_ratio: float,
    baseline_edge: float,
    regime_distribution: dict[str, dict[str, int]],
    feature_conditions: dict[str, Any],
) -> dict[str, Any]:
    """Create a conservative rule-spec candidate from an event-study score."""
    family = "event_conditioned_quote"
    execution_style = "inside_spread_quote" if mean_markout > 0 else "no_trade_filter"
    min_day_mean = min(float(day["mean_markout"]) for day in per_day_metrics) if per_day_metrics else 0.0
    payload = {
        "candidate_family": family,
        "event_name": event_name,
        "target_product": target_product,
        "horizon": int(horizon),
        "mean_markout": float(mean_markout),
        "min_day_mean": float(min_day_mean),
    }
    feature_set = ["event_name", "strength", "spread", "depth_bid", "depth_ask"]
    for feature in ("spread_regime", "vol_regime", "time_bucket", "order_book_imbalance", "strike_bucket", "iv_solver_status", "moneyness"):
        if feature in feature_conditions:
            feature_set.append(feature)
    spec = {
        "candidate_id": make_candidate_id(payload),
        "candidate_family": family,
        "products": [target_product],
        "entry_predicate": {
            "event_name": event_name,
            "min_strength": 1.0,
            "mean_markout_gt": 0.0,
            "regime_hints": feature_conditions,
        },
        "exit_predicate": {"horizon_ticks": int(horizon), "or_inventory_reverts": True},
        "features_used": feature_set,
        "live_availability_proof": {
            "event_name": "derived from current/same-timestamp book or fresh trade facts",
            "strength": "derived without future labels",
            "spread": "current order book",
            "depth_bid": "current order book",
            "depth_ask": "current order book",
            "spread_regime": "trailing rolling spread statistics only",
            "vol_regime": "trailing rolling volatility only",
            "time_bucket": "current timestamp bucket",
            "order_book_imbalance": "current order book",
            "strike_bucket": "static product metadata",
            "iv_solver_status": "current option quote plus current underlying only",
            "moneyness": "current option strike and current underlying only",
        },
        "event_filters": {"event_name": event_name},
        "execution_style": execution_style,
        "risk_caps": {"max_abs_position": 20, "max_order_size": 5},
        "position_limits": {"use_r3_limits": True},
        "disabled_when": [
            "iv_solver_status == failed",
            "spread is null",
            "timestamp_only_rule",
            "insufficient_live_liquidity",
            "leave_one_day_out_failed",
        ],
        "evaluator": "event_study_then_intercept_backtest",
        "validation_windows": [day["day_split"] for day in per_day_metrics],
        "metrics": {
            "mean_markout": float(mean_markout),
            "min_leave_one_day_mean_markout": float(min_day_mean),
            "baseline_edge": float(baseline_edge),
            "hit_rate": float(hit_rate),
            "executable_ratio": float(executable_ratio),
            "sample_count": int(sample_count),
            "horizon": int(horizon),
            "passed_leave_one_day_out": bool(leave_one_day_out and all(row["passed"] for row in leave_one_day_out)),
            "per_day": per_day_metrics,
            "leave_one_day_out": leave_one_day_out,
            "regime_distribution": regime_distribution,
        },
        "parent_event_ids": parent_event_ids,
        "parent_study_ids": parent_study_ids,
        "anti_leak_checks": {
            "uses_future_columns": False,
            "timestamp_only_rule": False,
            "requires_manual_review_before_trader_code": True,
        },
        "created_by_version": CREATED_BY_VERSION,
    }
    validate_candidate_spec(spec)
    return spec


def _mode_if_dominant(series: pd.Series, *, threshold: float = 0.55) -> Any:
    clean = series.dropna()
    clean = clean[clean.astype(str).str.lower() != "nan"]
    if clean.empty:
        return None
    counts = clean.astype(str).value_counts()
    top_value = counts.index[0]
    if float(counts.iloc[0]) / float(counts.sum()) >= threshold:
        return top_value
    return None


def _finite_or_zero(value: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return 0.0
    return out if pd.notna(out) else 0.0


def _regime_distribution(group: pd.DataFrame) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for col in ("spread_regime", "vol_regime", "time_bucket", "strike_bucket", "iv_solver_status"):
        if col not in group.columns:
            continue
        counts = group[col].dropna().astype(str).value_counts()
        if not counts.empty:
            out[col] = {str(k): int(v) for k, v in counts.items()}
    return out


def _feature_conditions(group: pd.DataFrame) -> dict[str, Any]:
    conditions: dict[str, Any] = {}
    for col in ("spread_regime", "vol_regime", "time_bucket", "strike_bucket", "iv_solver_status"):
        if col not in group.columns:
            continue
        value = _mode_if_dominant(group[col])
        if value is not None:
            conditions[col] = value
    for col in ("order_book_imbalance", "moneyness"):
        if col not in group.columns:
            continue
        numeric = pd.to_numeric(group[col], errors="coerce").dropna()
        if not numeric.empty:
            conditions[f"{col}_median"] = float(numeric.median())
    return conditions


def generate_candidates_from_studies(
    events: pd.DataFrame,
    studies: pd.DataFrame,
    *,
    min_sample_count: int = 5,
) -> list[dict[str, Any]]:
    """Generate specs only for positive groups that survive day splits."""
    if events.empty or studies.empty:
        return []
    event_cols = ["event_id", "event_name", "event_family"]
    if "primary_product" in events.columns:
        event_cols.append("primary_product")
    merged = studies.merge(events[event_cols], on="event_id", how="left")
    merged["markout_mid"] = pd.to_numeric(merged["markout_mid"], errors="coerce")
    merged["future_return"] = pd.to_numeric(merged.get("future_return"), errors="coerce")
    merged["baseline_random_mean"] = pd.to_numeric(merged.get("baseline_random_mean"), errors="coerce")
    merged = merged.dropna(subset=["event_name", "target_product", "horizon", "markout_mid"])
    specs: list[dict[str, Any]] = []
    for (event_name, target_product, horizon), group in merged.groupby(
        ["event_name", "target_product", "horizon"],
        sort=False,
    ):
        sample_count = int(group["markout_mid"].count())
        if sample_count < min_sample_count:
            continue
        mean_markout = float(group["markout_mid"].mean())
        if mean_markout <= 0:
            continue
        day_group = (
            group.groupby("day_split", as_index=False)
            .agg(
                sample_count=("markout_mid", "count"),
                mean_markout=("markout_mid", "mean"),
                hit_rate=("future_return", lambda s: float((s > 0).mean()) if len(s) else 0.0),
            )
            .sort_values("day_split")
        )
        if len(day_group) < 2:
            continue
        per_day = [
            {
                "day_split": str(row.day_split),
                "sample_count": int(row.sample_count),
                "mean_markout": float(row.mean_markout),
                "hit_rate": float(row.hit_rate),
            }
            for row in day_group.itertuples(index=False)
        ]
        leave_one_day_out: list[dict[str, Any]] = []
        for day_split in sorted(group["day_split"].dropna().astype(str).unique()):
            train = group[group["day_split"].astype(str) != day_split]
            holdout = group[group["day_split"].astype(str) == day_split]
            train_mean = float(train["markout_mid"].mean()) if not train.empty else 0.0
            holdout_mean = float(holdout["markout_mid"].mean()) if not holdout.empty else 0.0
            leave_one_day_out.append(
                {
                    "holdout_day_split": day_split,
                    "train_sample_count": int(train["markout_mid"].count()),
                    "holdout_sample_count": int(holdout["markout_mid"].count()),
                    "train_mean_markout": train_mean,
                    "holdout_mean_markout": holdout_mean,
                    "passed": bool(train_mean > 0.0 and holdout_mean > 0.0),
                }
            )
        if not leave_one_day_out or not all(row["passed"] for row in leave_one_day_out):
            continue
        event_ids = sorted(set(map(str, group["event_id"])))[:50]
        parent_study_ids = sorted(
            {
                f"{event_id}:{target_product}:h{int(horizon)}"
                for event_id in group["event_id"].astype(str)
            }
        )[:50]
        baseline_edge = _finite_or_zero(mean_markout - group["baseline_random_mean"].mean())
        hit_rate = float((group["future_return"] > 0).mean())
        executable_ratio = float(pd.Series(group.get("executable_at_event", False)).astype(bool).mean())
        specs.append(
            candidate_from_event_score(
                event_name=str(event_name),
                target_product=str(target_product),
                horizon=int(horizon),
                mean_markout=mean_markout,
                sample_count=sample_count,
                parent_event_ids=event_ids,
                parent_study_ids=parent_study_ids,
                per_day_metrics=per_day,
                leave_one_day_out=leave_one_day_out,
                hit_rate=hit_rate,
                executable_ratio=executable_ratio,
                baseline_edge=baseline_edge,
                regime_distribution=_regime_distribution(group),
                feature_conditions=_feature_conditions(group),
            )
        )
    return specs
