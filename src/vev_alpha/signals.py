"""Stateful signal modules for the Round 4 VEV middle ladder."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from src.vev_alpha.config import PRIMARY_VEVS, TRADE_FOCUS, VevAlphaConfig


@dataclass(frozen=True, slots=True)
class SignalDecision:
    """Target-position decision emitted for one synchronized tick."""

    day: int
    timestamp: int
    targets: dict[str, int]
    module_targets: dict[str, dict[str, int]]
    scores: dict[str, float]
    reasons: list[str]
    quality_pass: bool


@dataclass(slots=True)
class _ModuleState:
    active: bool = False
    direction: int = 0
    age: int = 0
    targets: dict[str, int] = field(default_factory=dict)

    def clear(self) -> None:
        self.active = False
        self.direction = 0
        self.age = 0
        self.targets = {}


class VevSignalEngine:
    """Combines trend, residual butterfly, migration, and spot-spread modules."""

    def __init__(self, config: VevAlphaConfig | None = None) -> None:
        self.config = config or VevAlphaConfig()
        self._day: int | None = None
        self._trend = _ModuleState()
        self._butterfly = _ModuleState()
        self._manifold = _ModuleState()
        self._gkw = _ModuleState()

    def reset(self) -> None:
        self._day = None
        self._trend.clear()
        self._butterfly.clear()
        self._manifold.clear()
        self._gkw.clear()

    def decide(self, row: pd.Series) -> SignalDecision:
        day = int(row["day"])
        timestamp = int(row["timestamp"])
        if self._day != day:
            self._day = day
            self._trend.clear()
            self._butterfly.clear()
            self._manifold.clear()
            self._gkw.clear()

        quality_pass = bool(row.get("core_quality_pass", False)) and not bool(
            row.get("segment_break", False)
        )
        module_targets: dict[str, dict[str, int]] = {}
        reasons: list[str] = []

        trend_score = _finite(row.get("mid_trend_z"))
        butterfly_z = _finite(row.get("fly_residual_z"))
        migration_z = _finite(row.get("migration_z"))
        prob_z = _finite(row.get("prob_curvature_z"))
        spot_z = _finite(row.get("spot_spread_lead_signal"))
        manifold_deviation = _finite(row.get("manifold_deviation"))
        manifold_deviation_z = _finite(row.get("manifold_deviation_z"))
        manifold_curvature_z = _finite(row.get("manifold_curvature_residual_z"))
        manifold_probability_z = _finite(row.get("manifold_probability_residual_z"))
        manifold_migration_z = _finite(row.get("manifold_migration_residual_z"))
        gkw_fast_z = _finite(row.get("gkw_fast_z"))
        gkw_direction = _finite(row.get("gkw_trade_direction"))
        gkw_martingale_pass = bool(row.get("gkw_martingale_pass", False))
        gkw_regime_gate = bool(row.get("gkw_regime_gate", False))
        gkw_extreme_dislocation = bool(row.get("gkw_extreme_dislocation", False))
        hydro_support = _finite(row.get(f"hydro_fade_support_h{self.config.hydrogel_primary_horizon}"))
        hydro_support_threshold = _finite(row.get("hydro_support_threshold"))
        hydro_strong_threshold = _finite(row.get("hydro_strong_threshold"))

        if quality_pass:
            gkw_targets, gkw_reason = self._gkw_targets(
                row,
                gkw_fast_z,
                gkw_direction,
                gkw_martingale_pass,
                gkw_regime_gate,
                gkw_extreme_dislocation,
            )
            if gkw_targets:
                module_targets["gkw_curvature"] = gkw_targets
                reasons.append(gkw_reason)
            else:
                manifold_targets, manifold_reason = self._manifold_targets(
                    row,
                    manifold_deviation_z,
                    manifold_curvature_z,
                    manifold_probability_z,
                    manifold_migration_z,
                    trend_score,
                    spot_z,
                )
                if manifold_targets:
                    module_targets["manifold"] = manifold_targets
                    reasons.append(manifold_reason)

                trend_targets, trend_reason = self._trend_targets(row, trend_score)
                if trend_targets:
                    module_targets["trend"] = trend_targets
                    reasons.append(trend_reason)

                butterfly_targets, butterfly_reason = self._butterfly_targets(
                    row,
                    butterfly_z,
                    trend_score,
                    spot_z,
                )
                if butterfly_targets:
                    module_targets["butterfly"] = butterfly_targets
                    reasons.append(butterfly_reason)

            has_core_signal = bool(module_targets)
            migration_targets, migration_reason = self._migration_tilt(
                row,
                migration_z,
                has_core_signal,
            )
            if migration_targets:
                module_targets["migration"] = migration_targets
                reasons.append(migration_reason)
        else:
            reasons.append("quality_gate_failed")

        targets = _combine_targets(module_targets, self.config.position_limits)
        scores = {
            "trend_z": trend_score,
            "butterfly_z": butterfly_z,
            "butterfly_alpha": -butterfly_z if math.isfinite(butterfly_z) else 0.0,
            "migration_z": migration_z,
            "prob_curvature_z": prob_z,
            "spot_spread_z": spot_z,
            "manifold_deviation": manifold_deviation,
            "manifold_deviation_z": manifold_deviation_z,
            "manifold_curvature_z": manifold_curvature_z,
            "manifold_probability_z": manifold_probability_z,
            "manifold_migration_z": manifold_migration_z,
            "gkw_fast_z": gkw_fast_z,
            "gkw_trade_direction": gkw_direction,
            "gkw_martingale_pass": 1.0 if gkw_martingale_pass else 0.0,
            "gkw_regime_gate": 1.0 if gkw_regime_gate else 0.0,
            "gkw_extreme_dislocation": 1.0 if gkw_extreme_dislocation else 0.0,
            "hydro_fade_support": hydro_support,
            "hydro_support_threshold": hydro_support_threshold,
            "hydro_strong_threshold": hydro_strong_threshold,
            "alpha_score": self._combined_score(
                trend_score,
                butterfly_z,
                migration_z,
                prob_z,
                spot_z,
            ),
        }
        return SignalDecision(
            day=day,
            timestamp=timestamp,
            targets=targets,
            module_targets=module_targets,
            scores=scores,
            reasons=reasons,
            quality_pass=quality_pass,
        )

    def _gkw_targets(
        self,
        row: pd.Series,
        fast_z: float,
        direction_value: float,
        martingale_pass: bool,
        regime_gate: bool,
        extreme_dislocation: bool,
    ) -> tuple[dict[str, int], str]:
        cfg = self.config
        abs_z = abs(fast_z) if math.isfinite(fast_z) else 0.0
        support_col = f"hydro_fade_support_h{cfg.hydrogel_primary_horizon}"
        hydro_support = _finite(row.get(support_col))
        support_threshold = _finite(row.get("hydro_support_threshold"))
        strong_threshold = _finite(row.get("hydro_strong_threshold"))
        hydro_state = str(row.get("hydro_fade_support_state", ""))
        hydro_supports = hydro_state == "supports_fade" or (
            math.isfinite(hydro_support)
            and math.isfinite(support_threshold)
            and hydro_support > support_threshold
        )
        hydro_warns = hydro_state == "warns_continuation" or (
            math.isfinite(hydro_support)
            and math.isfinite(support_threshold)
            and hydro_support < -support_threshold
        )
        hydro_strong = (
            math.isfinite(hydro_support)
            and math.isfinite(strong_threshold)
            and hydro_support > strong_threshold
        )

        if self._gkw.active:
            self._gkw.age += 1
            reverted = math.isfinite(fast_z) and abs(fast_z) <= cfg.gkw_exit_z
            hydro_flipped = hydro_warns and self._gkw.age >= cfg.min_holding_ticks
            worsened = (
                math.isfinite(fast_z)
                and abs(fast_z) >= cfg.gkw_stop_z
                and _same_sign(fast_z, self._gkw.direction)
            )
            time_stop = self._gkw.age >= cfg.max_holding_ticks
            regime_break = bool(row.get("gkw_slow_against_trade", False))
            can_exit = self._gkw.age >= cfg.min_holding_ticks
            if (reverted or worsened or time_stop or regime_break or hydro_flipped) and can_exit:
                self._gkw.clear()
                reason = "gkw_exit_hydro_flip" if hydro_flipped else "gkw_exit"
                return {product: 0 for product in PRIMARY_VEVS}, reason
            return dict(self._gkw.targets), "gkw_hold"

        direction = int(direction_value) if math.isfinite(direction_value) else 0
        if direction == 0 and math.isfinite(fast_z):
            if fast_z > cfg.gkw_entry_z or (hydro_supports and fast_z > cfg.hydrogel_probe_entry_z):
                direction = 1
            elif fast_z < -cfg.gkw_entry_z or (hydro_supports and fast_z < -cfg.hydrogel_probe_entry_z):
                direction = -1
        if direction not in (-1, 1):
            return {}, ""
        hydro_early_permission = hydro_supports and abs_z >= cfg.hydrogel_probe_entry_z
        entry_permission = martingale_pass or extreme_dislocation or hydro_early_permission
        regime_ok = regime_gate or (
            hydro_early_permission and not bool(row.get("gkw_slow_against_trade", False))
        )
        if not entry_permission or not regime_ok:
            return {}, "gkw_skip_martingale_or_regime"
        if hydro_warns and not extreme_dislocation and abs_z < cfg.hydrogel_aggressive_entry_z:
            return {}, "gkw_skip_hydro_continuation_warning"
        execution_gate = bool(row.get("gkw_execution_gate", False))
        hydro_execution_ok = hydro_supports and not self._micro_strongly_against_center(row, direction)
        if not execution_gate and not extreme_dislocation and not hydro_execution_ok:
            return {}, "gkw_skip_execution_gate"
        if not execution_gate and not hydro_execution_ok and not self._micro_confirms_center(row, direction):
            return {}, "gkw_skip_micro_unconfirmed"

        size_multiplier = 1.0 if martingale_pass else 0.5
        if hydro_strong and abs_z >= cfg.hydrogel_aggressive_entry_z:
            size_multiplier = max(size_multiplier, 1.25)
        elif hydro_supports and abs_z >= cfg.hydrogel_normal_entry_z:
            size_multiplier = max(size_multiplier, 0.75)
        elif hydro_supports:
            size_multiplier = max(size_multiplier, 0.5)
        if hydro_warns:
            size_multiplier = min(size_multiplier, 0.5)
        targets = self._gkw_optimized_targets(row, direction, size_multiplier)
        if not targets:
            targets = self._gkw_fallback_targets(direction, size_multiplier)
        self._gkw.active = True
        self._gkw.direction = direction
        self._gkw.age = 0
        self._gkw.targets = targets
        if hydro_strong:
            gate = "hydro_strong"
        elif hydro_supports and not martingale_pass and not extreme_dislocation:
            gate = "hydro_probe"
        elif hydro_warns:
            gate = "hydro_reduced"
        else:
            gate = "martingale" if martingale_pass else "extreme"
        return dict(targets), f"gkw_entry:{direction:+d}:{gate}:z={fast_z:.2f}"

    def _gkw_optimized_targets(
        self,
        row: pd.Series,
        direction: int,
        size_multiplier: float,
    ) -> dict[str, int]:
        weights = []
        for product in PRIMARY_VEVS:
            weight = _finite(row.get(f"opt_weight_{product}"))
            if not math.isfinite(weight):
                return {}
            weights.append(weight)
        scale = float(self.config.gkw_unit) * 6.0 * size_multiplier
        raw_targets = {
            product: int(round(-direction * scale * weight))
            for product, weight in zip(PRIMARY_VEVS, weights)
        }
        targets = {product: qty for product, qty in raw_targets.items() if qty}
        core_abs = sum(abs(targets.get(product, 0)) for product in TRADE_FOCUS)
        return targets if core_abs > 0 else {}

    def _gkw_fallback_targets(self, direction: int, size_multiplier: float) -> dict[str, int]:
        size = max(1, int(round(self.config.gkw_unit * size_multiplier)))
        if direction > 0:
            return {"VEV_5200": -size, "VEV_5300": 2 * size, "VEV_5400": -size}
        return {"VEV_5200": size, "VEV_5300": -2 * size, "VEV_5400": size}

    def _trend_targets(self, row: pd.Series, trend_score: float) -> tuple[dict[str, int], str]:
        cfg = self.config
        alignment = bool(row.get("mid_alignment", False))
        alignment_sign = (
            int(math.copysign(1, _finite(row.get("mid_alignment_sign"))))
            if alignment
            else 0
        )
        if self._trend.active:
            self._trend.age += 1
            exit_now = (
                abs(trend_score) <= cfg.trend_exit_z
                or not alignment
                or self._trend.age >= cfg.max_holding_ticks
                or alignment_sign != self._trend.direction
            )
            if exit_now and self._trend.age >= cfg.min_holding_ticks:
                self._trend.clear()
                return {product: 0 for product in TRADE_FOCUS}, "trend_exit"
            return dict(self._trend.targets), "trend_hold"

        if not alignment or not math.isfinite(trend_score) or abs(trend_score) < cfg.trend_entry_z:
            return {}, ""
        direction = 1 if trend_score > 0 else -1
        if alignment_sign != direction:
            return {}, ""
        targets = {product: direction * cfg.trend_unit for product in TRADE_FOCUS}
        self._trend.active = True
        self._trend.direction = direction
        self._trend.age = 0
        self._trend.targets = targets
        return dict(targets), f"trend_entry:{direction:+d}:z={trend_score:.2f}"

    def _manifold_targets(
        self,
        row: pd.Series,
        deviation_z: float,
        curvature_z: float,
        probability_z: float,
        migration_z: float,
        trend_score: float,
        spot_z: float,
    ) -> tuple[dict[str, int], str]:
        cfg = self.config
        if self._manifold.active:
            self._manifold.age += 1
            reverted = math.isfinite(deviation_z) and deviation_z <= cfg.manifold_exit_z
            time_stop = self._manifold.age >= cfg.max_holding_ticks
            can_exit = self._manifold.age >= cfg.min_holding_ticks
            if (reverted or time_stop) and can_exit:
                self._manifold.clear()
                return {"VEV_5200": 0, "VEV_5300": 0, "VEV_5400": 0}, "manifold_exit"
            return dict(self._manifold.targets), "manifold_hold"

        if not math.isfinite(deviation_z) or deviation_z < cfg.manifold_entry_z:
            return {}, ""

        curvature_abs = abs(curvature_z) if math.isfinite(curvature_z) else 0.0
        probability_abs = abs(probability_z) if math.isfinite(probability_z) else 0.0
        migration_abs = abs(migration_z) if math.isfinite(migration_z) else 0.0
        is_curvature_break = curvature_abs >= cfg.manifold_component_entry_z and (
            curvature_abs >= max(probability_abs, migration_abs)
        )
        regime_transition = bool(row.get("manifold_regime_transition", False))
        if is_curvature_break and not regime_transition:
            direction = 1 if curvature_z > 0 else -1
            if not self._micro_confirms_center(row, direction):
                return {}, "manifold_skip_micro_unconfirmed"
            size = cfg.manifold_unit
            if direction > 0:
                targets = {"VEV_5200": -size, "VEV_5300": 2 * size, "VEV_5400": -size}
            else:
                targets = {"VEV_5200": size, "VEV_5300": -2 * size, "VEV_5400": size}
            self._manifold.active = True
            self._manifold.direction = direction
            self._manifold.age = 0
            self._manifold.targets = targets
            return dict(targets), f"manifold_curvature:{direction:+d}:z={deviation_z:.2f}"

        trend_direction = self._manifold_trend_direction(row, trend_score, spot_z)
        if trend_direction == 0 or not self._micro_confirms_core(row, trend_direction):
            return {}, "manifold_skip_no_direction"
        targets = {product: trend_direction * cfg.manifold_trend_unit for product in TRADE_FOCUS}
        self._manifold.active = True
        self._manifold.direction = trend_direction
        self._manifold.age = 0
        self._manifold.targets = targets
        return dict(targets), f"manifold_trend:{trend_direction:+d}:z={deviation_z:.2f}"

    def _micro_confirms_center(self, row: pd.Series, direction: int) -> bool:
        threshold = self.config.manifold_confirm_threshold
        votes = [
            _direction_vote(_finite(row.get("VEV_5300_microprice_imbalance")), threshold=threshold),
            _direction_vote(_finite(row.get("VEV_5300_order_book_imbalance")), threshold=threshold),
            _direction_vote(_finite(row.get("core_microprice_imbalance")), threshold=threshold),
            _direction_vote(_finite(row.get("core_order_book_imbalance")), threshold=threshold),
        ]
        return any(vote == direction for vote in votes)

    def _micro_strongly_against_center(self, row: pd.Series, direction: int) -> bool:
        votes = [
            _direction_vote(_finite(row.get("VEV_5300_microprice_imbalance")), threshold=0.35),
            _direction_vote(_finite(row.get("VEV_5300_order_book_imbalance")), threshold=0.35),
            _direction_vote(_finite(row.get("core_microprice_imbalance")), threshold=0.35),
            _direction_vote(_finite(row.get("core_order_book_imbalance")), threshold=0.35),
        ]
        return any(vote == -direction for vote in votes)

    def _micro_confirms_core(self, row: pd.Series, direction: int) -> bool:
        threshold = self.config.manifold_confirm_threshold
        votes = [
            _direction_vote(_finite(row.get("core_microprice_imbalance")), threshold=threshold),
            _direction_vote(_finite(row.get("core_order_book_imbalance")), threshold=threshold),
        ]
        return any(vote == direction for vote in votes)

    def _manifold_trend_direction(
        self,
        row: pd.Series,
        trend_score: float,
        spot_z: float,
    ) -> int:
        votes = [
            _direction_vote(trend_score, threshold=self.config.trend_exit_z),
            _direction_vote(spot_z, threshold=self.config.manifold_component_entry_z),
            _direction_vote(_finite(row.get("mid_slope"))),
            _direction_vote(_finite(row.get("spot_spread_slope"))),
        ]
        total = sum(votes)
        if abs(total) < 2:
            return 0
        return 1 if total > 0 else -1

    def _butterfly_targets(
        self,
        row: pd.Series,
        butterfly_z: float,
        trend_score: float,
        spot_z: float,
    ) -> tuple[dict[str, int], str]:
        cfg = self.config
        if self._butterfly.active:
            self._butterfly.age += 1
            worsened = abs(butterfly_z) >= cfg.residual_stop_z and _same_sign(
                butterfly_z,
                self._butterfly.direction,
            )
            reverted = abs(butterfly_z) <= cfg.residual_exit_z
            time_stop = self._butterfly.age >= cfg.max_holding_ticks
            trend_invalidates = (
                math.isfinite(trend_score)
                and abs(trend_score) > cfg.trend_entry_z
                and _same_sign(trend_score, self._butterfly.direction)
            )
            can_exit = self._butterfly.age >= cfg.min_holding_ticks
            if (reverted or worsened or time_stop or trend_invalidates) and can_exit:
                self._butterfly.clear()
                return {"VEV_5200": 0, "VEV_5300": 0, "VEV_5400": 0}, "butterfly_exit"
            return dict(self._butterfly.targets), "butterfly_hold"

        if not math.isfinite(butterfly_z) or abs(butterfly_z) < cfg.residual_entry_z:
            return {}, ""
        if math.isfinite(trend_score) and abs(trend_score) > cfg.trend_entry_z * 1.25:
            return {}, "butterfly_skip_strong_trend"

        size = cfg.butterfly_unit
        # Positive residual means C5300 is cheap versus wings in the user's
        # thesis: buy center, sell wings. Negative residual is the inverse.
        if butterfly_z > 0:
            direction = 1
            targets = {"VEV_5200": -size, "VEV_5300": 2 * size, "VEV_5400": -size}
        else:
            direction = -1
            targets = {"VEV_5200": size, "VEV_5300": -2 * size, "VEV_5400": size}
        confidence = 1.0
        if math.isfinite(spot_z) and not _same_sign(spot_z, -butterfly_z):
            confidence = 0.5
        targets = {product: int(round(qty * confidence)) for product, qty in targets.items()}
        targets = {product: qty for product, qty in targets.items() if qty}
        self._butterfly.active = True
        self._butterfly.direction = direction
        self._butterfly.age = 0
        self._butterfly.targets = targets
        return dict(targets), f"butterfly_entry:{direction:+d}:z={butterfly_z:.2f}"

    def _migration_tilt(
        self,
        row: pd.Series,
        migration_z: float,
        has_core_signal: bool,
    ) -> tuple[dict[str, int], str]:
        if not has_core_signal or not math.isfinite(migration_z) or abs(migration_z) < 1.0:
            return {}, ""
        unit = self.config.migration_tilt_unit
        if migration_z > 0:
            return {"VEV_5200": unit, "VEV_5400": -unit}, f"migration_down:z={migration_z:.2f}"
        return {"VEV_5200": -unit, "VEV_5400": unit}, f"migration_up:z={migration_z:.2f}"

    def _combined_score(
        self,
        trend_z: float,
        butterfly_z: float,
        migration_z: float,
        prob_z: float,
        spot_z: float,
    ) -> float:
        weights = self.config.signal_weights
        values = {
            "trend": trend_z,
            "butterfly": -butterfly_z,
            "migration": migration_z,
            "probability": prob_z,
            "spot_spread": spot_z,
        }
        score = 0.0
        for key, value in values.items():
            if math.isfinite(value):
                score += float(weights.get(key, 0.0)) * value
        return score


def _combine_targets(
    module_targets: dict[str, dict[str, int]],
    limits: dict[str, int],
) -> dict[str, int]:
    combined: dict[str, int] = {}
    for targets in module_targets.values():
        for product, qty in targets.items():
            combined[product] = combined.get(product, 0) + int(qty)
    for product, qty in list(combined.items()):
        limit = int(limits.get(product, 0))
        combined[product] = max(-limit, min(limit, qty))
    return combined


def _finite(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def _direction_vote(value: float, *, threshold: float = 0.0) -> int:
    if not math.isfinite(value) or abs(value) <= threshold:
        return 0
    return 1 if value > 0 else -1


def _same_sign(left: float, right: float) -> bool:
    if not math.isfinite(left) or not math.isfinite(right) or left == 0 or right == 0:
        return False
    return math.copysign(1.0, left) == math.copysign(1.0, right)
