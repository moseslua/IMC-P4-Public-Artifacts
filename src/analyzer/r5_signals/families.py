"""Canonical R5 product-family registry.

50 products across 10 families (5 each). Tier assignments are initial
priors per the RALPLAN-approved plan; structural.py may reassign.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Family:
    name: str
    products: tuple[str, ...]
    tier: int  # 1, 2, or 3 — initial prior


# ── Family definitions ──────────────────────────────────────────────────────

FAMILIES: dict[str, Family] = {
    "PEBBLES": Family(
        name="PEBBLES",
        products=(
            "PEBBLES_XS", "PEBBLES_S", "PEBBLES_M",
            "PEBBLES_L", "PEBBLES_XL",
        ),
        tier=1,
    ),
    "SNACKPACK": Family(
        name="SNACKPACK",
        products=(
            "SNACKPACK_CHOCOLATE", "SNACKPACK_PISTACHIO",
            "SNACKPACK_RASPBERRY", "SNACKPACK_STRAWBERRY",
            "SNACKPACK_VANILLA",
        ),
        tier=1,
    ),
    "GALAXY_SOUNDS": Family(
        name="GALAXY_SOUNDS",
        products=(
            "GALAXY_SOUNDS_BLACK_HOLES", "GALAXY_SOUNDS_DARK_MATTER",
            "GALAXY_SOUNDS_PLANETARY_RINGS", "GALAXY_SOUNDS_SOLAR_FLAMES",
            "GALAXY_SOUNDS_SOLAR_WINDS",
        ),
        tier=2,
    ),
    "UV_VISOR": Family(
        name="UV_VISOR",
        products=(
            "UV_VISOR_AMBER", "UV_VISOR_MAGENTA",
            "UV_VISOR_ORANGE", "UV_VISOR_RED", "UV_VISOR_YELLOW",
        ),
        tier=2,
    ),
    "OXYGEN_SHAKE": Family(
        name="OXYGEN_SHAKE",
        products=(
            "OXYGEN_SHAKE_CHOCOLATE", "OXYGEN_SHAKE_EVENING_BREATH",
            "OXYGEN_SHAKE_GARLIC", "OXYGEN_SHAKE_MINT",
            "OXYGEN_SHAKE_MORNING_BREATH",
        ),
        tier=2,
    ),
    "PANEL": Family(
        name="PANEL",
        products=(
            "PANEL_1X2", "PANEL_1X4", "PANEL_2X2",
            "PANEL_2X4", "PANEL_4X4",
        ),
        tier=3,
    ),
    "ROBOT": Family(
        name="ROBOT",
        products=(
            "ROBOT_DISHES", "ROBOT_IRONING", "ROBOT_LAUNDRY",
            "ROBOT_MOPPING", "ROBOT_VACUUMING",
        ),
        tier=3,
    ),
    "SLEEP_POD": Family(
        name="SLEEP_POD",
        products=(
            "SLEEP_POD_COTTON", "SLEEP_POD_LAMB_WOOL",
            "SLEEP_POD_NYLON", "SLEEP_POD_POLYESTER",
            "SLEEP_POD_SUEDE",
        ),
        tier=3,
    ),
    "TRANSLATOR": Family(
        name="TRANSLATOR",
        products=(
            "TRANSLATOR_ASTRO_BLACK", "TRANSLATOR_ECLIPSE_CHARCOAL",
            "TRANSLATOR_GRAPHITE_MIST", "TRANSLATOR_SPACE_GRAY",
            "TRANSLATOR_VOID_BLUE",
        ),
        tier=3,
    ),
    "MICROCHIP": Family(
        name="MICROCHIP",
        products=(
            "MICROCHIP_CIRCLE", "MICROCHIP_OVAL", "MICROCHIP_RECTANGLE",
            "MICROCHIP_SQUARE", "MICROCHIP_TRIANGLE",
        ),
        tier=3,
    ),
}

ALL_PRODUCTS: tuple[str, ...] = tuple(
    p for fam in FAMILIES.values() for p in fam.products
)

PRODUCT_TO_FAMILY: dict[str, str] = {
    p: fam_name
    for fam_name, fam in FAMILIES.items()
    for p in fam.products
}


def family_of(product: str) -> str:
    """Return family name for a product, or raise KeyError."""
    return PRODUCT_TO_FAMILY[product]


def tier_of(product: str) -> int:
    """Return initial tier (1/2/3) for a product."""
    return FAMILIES[PRODUCT_TO_FAMILY[product]].tier


def products_in_tier(tier: int) -> list[str]:
    """Return all products assigned to a given tier."""
    return [p for p in ALL_PRODUCTS if tier_of(p) == tier]


def families_in_tier(tier: int) -> list[str]:
    """Return family names assigned to a given tier."""
    return [name for name, fam in FAMILIES.items() if fam.tier == tier]
