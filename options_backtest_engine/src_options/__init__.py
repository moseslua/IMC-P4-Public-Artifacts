"""Options analytics layer for the Prosperity research suite.

Wave 1 modules:
- normalizer   — clean per-tick option chain tables
- forward      — synthetic forward / cost-of-carry from put-call parity
- arb_scanner  — no-arb and parity violation flags
- smile        — parabolic smile fit + residual computation
- greeks       — portfolio greeks snapshot and path
- regime       — smile / underlying / market regime classifier
- schema       — shared dataclasses and DataFrame schemas
- artifacts    — persisted artifact builder for suite integrations
"""

from src.options.artifacts import (
    OptionProductSpec,
    OptionsArtifactBuildResult,
    build_options_artifacts,
    infer_option_specs,
    parse_option_product,
    parse_option_spec_arg,
)
from src.options.historical_backtester import (
    HistoricalOptionsBacktestConfig,
    HistoricalOptionsBacktestResult,
    IntrinsicLinkStrategy,
    SmileResidualStrategy,
    load_r3_historical_option_chain,
    make_historical_options_strategy,
    run_historical_options_backtest,
)
from src.options.r3 import (
    R3_OPTION_PRODUCTS,
    R3_OPTION_SIDE,
    R3_POSITION_LIMITS,
    R3_UNDERLYING_PRODUCT,
    r3_tte_for_day,
)
from src.options.r4 import (
    R4_OPTION_PRODUCTS,
    R4_OPTION_SIDE,
    R4_POSITION_LIMITS,
    R4_UNDERLYING_PRODUCT,
    r4_tte_for_day,
)
from src.options.schema import (
    ArbViolation,
    GreeksRow,
    Opportunity,
    OptionChainRow,
    RegimeState,
    UnusualActivity,
)

__all__ = [
    "ArbViolation",
    "GreeksRow",
    "OptionChainRow",
    "OptionProductSpec",
    "Opportunity",
    "OptionsArtifactBuildResult",
    "HistoricalOptionsBacktestConfig",
    "HistoricalOptionsBacktestResult",
    "IntrinsicLinkStrategy",
    "R3_OPTION_PRODUCTS",
    "R3_OPTION_SIDE",
    "R3_POSITION_LIMITS",
    "R3_UNDERLYING_PRODUCT",
    "R4_OPTION_PRODUCTS",
    "R4_OPTION_SIDE",
    "R4_POSITION_LIMITS",
    "R4_UNDERLYING_PRODUCT",
    "RegimeState",
    "SmileResidualStrategy",
    "UnusualActivity",
    "build_options_artifacts",
    "infer_option_specs",
    "load_r3_historical_option_chain",
    "make_historical_options_strategy",
    "parse_option_product",
    "parse_option_spec_arg",
    "r3_tte_for_day",
    "r4_tte_for_day",
    "run_historical_options_backtest",
]
