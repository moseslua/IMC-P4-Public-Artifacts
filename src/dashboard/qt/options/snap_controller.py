"""Central Observable for tick/strike selection."""

from __future__ import annotations

import pandas as pd
from PySide6.QtCore import QObject, Signal

from src.dashboard.qt.options.data_loader import OptionsDataLoader


class SnapController(QObject):
    """Holds the current timestamp and selected strike.

    All panels subscribe to this controller's signals so that
    timeline scrubbing or table row selection propagates everywhere
    without direct panel-to-panel wiring.
    """

    timestamp_changed = Signal(int)
    strike_changed = Signal(int)

    def __init__(self, loader: OptionsDataLoader) -> None:
        super().__init__()
        self._loader = loader
        self._current_ts: int = loader.timestamps[0] if loader.timestamps else 0
        self._current_strike: int | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def current_timestamp(self) -> int:
        return self._current_ts

    @current_timestamp.setter
    def current_timestamp(self, value: int) -> None:
        if value == self._current_ts:
            return
        self._current_ts = value
        self.timestamp_changed.emit(value)

    @property
    def current_strike(self) -> int | None:
        return self._current_strike

    @current_strike.setter
    def current_strike(self, value: int | None) -> None:
        if value == self._current_strike:
            return
        self._current_strike = value
        if value is not None:
            self.strike_changed.emit(value)

    def next_tick(self) -> None:
        """Advance one timestamp forward, wrapping at the end."""
        if not self._loader.timestamps:
            return
        idx = self._loader.timestamps.index(self._current_ts)
        next_idx = min(idx + 1, len(self._loader.timestamps) - 1)
        self.current_timestamp = self._loader.timestamps[next_idx]

    def prev_tick(self) -> None:
        """Step one timestamp backward, wrapping at the start."""
        if not self._loader.timestamps:
            return
        idx = self._loader.timestamps.index(self._current_ts)
        prev_idx = max(idx - 1, 0)
        self.current_timestamp = self._loader.timestamps[prev_idx]

    def snapshot(self) -> pd.DataFrame:
        """Convenience: current chain snapshot."""
        return self._loader.snapshot_at(self._current_ts)
