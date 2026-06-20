"""Round 3 options product metadata."""

from __future__ import annotations

R3_ROUND = 3
R3_UNDERLYING_PRODUCT = "VELVETFRUIT_EXTRACT"
R3_AUX_PRODUCT = "HYDROGEL_PACK"
R3_OPTION_PRODUCTS: tuple[str, ...] = (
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
R3_OPTION_SIDE = "C"

R3_DAYS_PER_YEAR = 250
R3_HISTORICAL_DAY0_TTE_DAYS = 8
R3_LIVE_START_TTE_DAYS = 5
R3_UNDERLYING_POSITION_LIMIT = 200
R3_OPTION_POSITION_LIMIT = 300
R3_AUX_POSITION_LIMIT = 200

R3_POSITION_LIMITS: dict[str, int] = {
    R3_UNDERLYING_PRODUCT: R3_UNDERLYING_POSITION_LIMIT,
    R3_AUX_PRODUCT: R3_AUX_POSITION_LIMIT,
    **{product: R3_OPTION_POSITION_LIMIT for product in R3_OPTION_PRODUCTS},
}


def r3_tte_for_day(day: int) -> float:
    """Return the R3 voucher time-to-expiry in years for a historical day.

    The R3 brief maps the three provided historical files to 8, 7, and 6
    calendar days to expiry. The hidden/live Round 3 simulation starts at
    5 days to expiry and is handled by strategy constants.
    """
    return max(R3_HISTORICAL_DAY0_TTE_DAYS - int(day), 0) / R3_DAYS_PER_YEAR
