"""Module-level registry of detector callables.

Each detector module calls ``register(name)(fn)`` at import time so a
caller can look up detectors by class name.
"""

from __future__ import annotations

from typing import Callable

import pandas as pd

from src.analyzer.events.types import DayFrame


DetectorFn = Callable[[DayFrame], pd.DataFrame]

_REGISTRY: dict[str, DetectorFn] = {}


def register(name: str) -> Callable[[DetectorFn], DetectorFn]:
    def _wrap(fn: DetectorFn) -> DetectorFn:
        if name in _REGISTRY:
            raise ValueError(f"detector '{name}' is already registered")
        _REGISTRY[name] = fn
        return fn

    return _wrap


def get(name: str) -> DetectorFn:
    if name not in _REGISTRY:
        valid = sorted(_REGISTRY)
        raise KeyError(f"no detector named '{name}'. Valid names: {valid}")
    return _REGISTRY[name]


def names() -> list[str]:
    return sorted(_REGISTRY)


def all_detectors() -> dict[str, DetectorFn]:
    return dict(_REGISTRY)
