"""Lenient event-detector library for OSMIUM reconnaissance.

See `openspec/changes/osmium-event-atlas/` for the motivating design.
Detectors are side-effect-registered on module import; importing this
package guarantees the full 13-class registry is populated.
"""

from __future__ import annotations

from src.analyzer.events.book import build_book_df
from src.analyzer.events.registry import all_detectors, get, names, register
from src.analyzer.events.schema import (
    EVENT_SCHEMA,
    HORIZONS,
    REQUIRED_COLUMNS,
    RETURN_COLUMNS,
    empty_events_frame,
    validate_full_schema,
    validate_required_columns,
)
from src.analyzer.events.types import TICK_TS, DayFrame

# Import detector modules for their registration side-effects.
from src.analyzer.events import extremum  # noqa: F401,E402
from src.analyzer.events import trades as _trade_detectors  # noqa: F401,E402
from src.analyzer.events import microstructure  # noqa: F401,E402
from src.analyzer.events import dynamics  # noqa: F401,E402


__all__ = [
    "TICK_TS",
    "DayFrame",
    "EVENT_SCHEMA",
    "HORIZONS",
    "REQUIRED_COLUMNS",
    "RETURN_COLUMNS",
    "all_detectors",
    "build_book_df",
    "empty_events_frame",
    "get",
    "names",
    "register",
    "validate_full_schema",
    "validate_required_columns",
]
