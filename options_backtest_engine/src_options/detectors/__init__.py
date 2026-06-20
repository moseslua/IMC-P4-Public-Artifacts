"""Unusual-activity detectors for option chains.

Each submodule exposes a ``detect(chain_df, **params) -> list[UnusualActivity]``
function.  ``detect_all`` runs every detector and returns a flat, sorted list.
"""

from __future__ import annotations

import inspect
import logging

import pandas as pd

from src.options.schema import UnusualActivity
from src.options.detectors import (
    arb_persistence,
    depth_anomaly,
    flash_event,
    flow_anomaly,
    iv_jump,
    smile_anomaly,
    strike_concentration,
    sweep_detector,
    term_dislocation,
    volume_spike,
)

__all__ = ["detect_all"]

logger = logging.getLogger(__name__)

_DETECTORS: list[tuple[str, callable]] = [
    ("volume_spike", volume_spike.detect),
    ("iv_jump", iv_jump.detect),
    ("flow_anomaly", flow_anomaly.detect),
    ("flash_event", flash_event.detect),
    ("strike_concentration", strike_concentration.detect),
    ("term_dislocation", term_dislocation.detect),
    ("smile_anomaly", smile_anomaly.detect),
    ("arb_persistence", arb_persistence.detect),
    ("depth_anomaly", depth_anomaly.detect),
    ("sweep", sweep_detector.detect),
]


def detect_all(chain_df: pd.DataFrame, **kwargs) -> list[UnusualActivity]:
    """Run all detectors and return a flat list sorted by timestamp.

    Parameters
    ----------
    chain_df:
        Normalized option chain.
    **kwargs:
        Passed through to each individual detector (filtered by accepted
        parameter names so unexpected keywords do not raise errors).

    Returns
    -------
    list[UnusualActivity]
        Sorted by ``timestamp`` ascending.
    """
    alerts: list[UnusualActivity] = []
    for _name, detect_fn in _DETECTORS:
        sig = inspect.signature(detect_fn)
        allowed = {
            p.name
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        filtered = {k: v for k, v in kwargs.items() if k in allowed}
        try:
            alerts.extend(detect_fn(chain_df, **filtered))
        except Exception as exc:
            logger.warning(
                "Detector %s failed: %s", _name, exc, exc_info=True
            )
    alerts.sort(key=lambda a: a.timestamp)
    return alerts
