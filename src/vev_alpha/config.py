"""Configuration and product metadata for the Round 4 VEV alpha engine."""

from __future__ import annotations

from dataclasses import dataclass, field

VELVET = "VELVETFRUIT_EXTRACT"
HYDROGEL = "HYDROGEL_PACK"

DEEP_ITM_VEVS: tuple[str, ...] = (
    "VEV_4000",
    "VEV_4500",
)
PRIMARY_VEVS: tuple[str, ...] = (
    "VEV_5100",
    "VEV_5200",
    "VEV_5300",
    "VEV_5400",
    "VEV_5500",
)
DIAGNOSTIC_VEVS: tuple[str, ...] = (
    *DEEP_ITM_VEVS,
    "VEV_5000",
    "VEV_6000",
    "VEV_6500",
)
VEV_PRODUCTS: tuple[str, ...] = (
    "VEV_4000",
    "VEV_4500",
    "VEV_5000",
    "VEV_5100",
    "VEV_5200",
    "VEV_5300",
    "VEV_5400",
    "VEV_5500",
    "VEV_6000",
    "VEV_6500",
)
CORE_PRODUCTS: tuple[str, ...] = (VELVET, HYDROGEL, *VEV_PRODUCTS)
TRADE_FOCUS: tuple[str, ...] = ("VEV_5200", "VEV_5300", "VEV_5400")
CONFIRMATION_VEVS: tuple[str, ...] = ("VEV_5100", "VEV_5500")
AVOID_PRIMARY: tuple[str, ...] = ("VEV_4000", "VEV_4500", "VEV_6000", "VEV_6500")
STRIKES: dict[str, int] = {product: int(product.split("_")[1]) for product in VEV_PRODUCTS}


@dataclass(frozen=True, slots=True)
class VevAlphaConfig:
    """Runtime parameters for feature, signal, risk, and backtest layers."""

    products: tuple[str, ...] = CORE_PRODUCTS
    rolling_z_window: int = 100
    residual_window: int = 200
    residual_min_periods: int = 40
    manifold_window: int = 240
    manifold_min_periods: int = 60
    manifold_ridge: float = 1e-6
    manifold_entry_z: float = 1.8
    manifold_exit_z: float = 0.4
    manifold_component_entry_z: float = 1.0
    manifold_confirm_threshold: float = 0.10
    gkw_window: int = 240
    gkw_min_periods: int = 60
    gkw_slow_ema: int = 80
    gkw_fast_z_window: int = 100
    gkw_entry_z: float = 2.0
    gkw_extreme_entry_z: float = 2.75
    gkw_exit_z: float = 0.5
    gkw_stop_z: float = 3.2
    gkw_martingale_horizon: int = 20
    gkw_martingale_window: int = 120
    gkw_min_reversion_rate: float = 0.52
    gkw_unit: int = 6
    hydrogel_shock_window: int = 80
    hydrogel_beta_horizons: tuple[int, ...] = (20, 50, 100)
    hydrogel_primary_horizon: int = 50
    hydrogel_beta_window: int = 240
    hydrogel_beta_min_periods: int = 30
    hydrogel_support_quantile: float = 0.70
    hydrogel_strong_quantile: float = 0.90
    hydrogel_probe_entry_z: float = 1.25
    hydrogel_normal_entry_z: float = 1.75
    hydrogel_aggressive_entry_z: float = 2.25
    curvature_weight_window: int = 200
    curvature_weight_min_periods: int = 50
    curvature_leverage_limit: float = 6.0
    trend_short_ema: int = 20
    trend_long_ema: int = 80
    residual_entry_z: float = 2.0
    residual_exit_z: float = 0.5
    residual_stop_z: float = 3.2
    trend_entry_z: float = 1.0
    trend_exit_z: float = 0.0
    max_holding_ticks: int = 50
    min_holding_ticks: int = 5
    max_gap_ticks: int = 5
    max_gap_timestamp: float | None = None
    stale_quote_ticks: int = 25
    max_spread_percentile: float = 80.0
    min_depth: float = 1.0
    max_trade_size: int = 15
    execution_style: str = "cross"
    passive_min_fill_ratio: float = 0.10
    passive_depth_fill_fraction: float = 0.10
    passive_requires_trade_evidence: bool = False
    butterfly_unit: int = 6
    manifold_unit: int = 4
    manifold_trend_unit: int = 2
    trend_unit: int = 4
    migration_tilt_unit: int = 2
    gross_limit: int = 120
    net_limit: int = 40
    leverage_limit: float = 6.0
    risk_aversion: float = 0.05
    signal_weights: dict[str, float] = field(
        default_factory=lambda: {
            "trend": 0.30,
            "butterfly": 0.35,
            "migration": 0.15,
            "probability": 0.10,
            "spot_spread": 0.10,
        }
    )
    manifold_target_weights: dict[str, float] = field(
        default_factory=lambda: {
            "fly_5200_5300_5400": 1.50,
            "prob_curvature_5100_5400": 1.20,
            "migration_down": 0.80,
            "surface_curvature_5300": 0.70,
        }
    )
    position_limits: dict[str, int] = field(
        default_factory=lambda: {
            VELVET: 200,
            HYDROGEL: 200,
            "VEV_5100": 90,
            "VEV_5200": 120,
            "VEV_5300": 150,
            "VEV_5400": 120,
            "VEV_5500": 75,
            "VEV_4000": 0,
            "VEV_4500": 0,
            "VEV_5000": 0,
            "VEV_6000": 0,
            "VEV_6500": 0,
        }
    )

    def gap_threshold(self, observed_timestamp_step: float | None) -> float | None:
        """Return the timestamp-gap threshold used to start a new segment."""
        if self.max_gap_timestamp is not None:
            return float(self.max_gap_timestamp)
        if observed_timestamp_step is None or observed_timestamp_step <= 0:
            return None
        return float(observed_timestamp_step) * float(self.max_gap_ticks)
