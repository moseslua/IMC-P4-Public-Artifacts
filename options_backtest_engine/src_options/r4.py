"""Round 4 VEV option product metadata."""

from __future__ import annotations

R4_ROUND = 4
R4_UNDERLYING_PRODUCT = "VELVETFRUIT_EXTRACT"
R4_AUX_PRODUCT = "HYDROGEL_PACK"
R4_OPTION_PRODUCTS: tuple[str, ...] = (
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
R4_OPTION_SIDE = "C"

R4_DAYS_PER_YEAR = 250
R4_HISTORICAL_DAY1_TTE_DAYS = 7
R4_UNDERLYING_POSITION_LIMIT = 200
R4_OPTION_POSITION_LIMIT = 300
R4_AUX_POSITION_LIMIT = 200

R4_POSITION_LIMITS: dict[str, int] = {
    R4_UNDERLYING_PRODUCT: R4_UNDERLYING_POSITION_LIMIT,
    R4_AUX_PRODUCT: R4_AUX_POSITION_LIMIT,
    **{product: R4_OPTION_POSITION_LIMIT for product in R4_OPTION_PRODUCTS},
}


def r4_tte_for_day(day: int) -> float:
    """Return the Round 4 voucher time-to-expiry in years for a historical day.

    The Round 4 capsule starts on day 1 with 7 Solvenarian days to expiry, then
    decays by one day per historical file.
    """
    return max(R4_HISTORICAL_DAY1_TTE_DAYS - (int(day) - 1), 0) / R4_DAYS_PER_YEAR
