"""Shared helpers for unusual-activity detectors."""

from __future__ import annotations


def _severity_from_z(z: float) -> str:
    if z >= 4.0:
        return "critical"
    if z >= 2.5:
        return "warning"
    return "info"
