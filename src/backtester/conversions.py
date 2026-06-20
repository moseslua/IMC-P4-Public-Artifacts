"""Conversion mechanics for location-arbitrage products."""

from __future__ import annotations

from src.core.models import Observation


def process_conversion(
    conversions: int,
    symbol: str,
    position: int,
    observation: Observation,
    conversion_limit: int = 10,
) -> tuple[int, float]:
    """Process a conversion request.

    Args:
        conversions: Requested conversions (positive = sell externally, negative = buy externally).
        symbol: Product symbol.
        position: Current position in this product.
        observation: Contains ConversionObservation with external pricing.
        conversion_limit: Max conversions per timestep.

    Returns:
        (actual_conversions, conversion_pnl)
    """
    if conversions == 0:
        return 0, 0.0

    # Check if ConversionObservation exists
    conv_obs = observation.conversionObservations.get(symbol)
    if conv_obs is None:
        return 0, 0.0

    # Clamp to conversion limit
    clamped = max(-conversion_limit, min(conversion_limit, conversions))

    # Enforce direction: conversion must reduce position toward zero
    if position > 0:
        # Can only convert positive (sell externally)
        if clamped <= 0:
            return 0, 0.0
        # Clamp to actual position
        actual = min(clamped, position)
    elif position < 0:
        # Can only convert negative (buy externally)
        if clamped >= 0:
            return 0, 0.0
        # Clamp to actual position
        actual = max(clamped, position)
    else:
        # No position to convert
        return 0, 0.0

    # Calculate PnL
    if actual > 0:
        # Selling externally
        pnl = actual * (
            conv_obs.bidPrice - conv_obs.transportFees - conv_obs.exportTariff
        )
    else:
        # Buying externally
        pnl = abs(actual) * -(
            conv_obs.askPrice + conv_obs.transportFees + conv_obs.importTariff
        )

    return actual, pnl
