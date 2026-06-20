"""Hover crosshair + info + log-sync controller."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, Qt, Signal

if TYPE_CHECKING:
    from src.dashboard.qt.controls import InfoPane
    from src.dashboard.qt.data import RunData
    from src.dashboard.qt.panels import LogViewerDock, MainPlotPanel, PnLPanel, PositionPanel


CROSSHAIR_PEN = pg.mkPen(color="#888888", width=1, style=Qt.PenStyle.DashLine)
EVENT_HIGHLIGHT_WIDTH = 2.6


class HoverController(QObject):
    """Wires `sigMouseMoved` on the main plot to crosshair + info + log scroll."""

    timestamp_changed = Signal(int)

    def __init__(
        self,
        run_data: "RunData",
        main: "MainPlotPanel",
        pnl: "PnLPanel",
        position: "PositionPanel",
        info: "InfoPane",
        log: "LogViewerDock",
    ) -> None:
        super().__init__()
        self.run_data = run_data
        self.main = main
        self.pnl = pnl
        self.position = position
        self.info = info
        self.log = log

        # Per-plot crosshair lines
        self._crosshairs = {
            "main": (self._add_crosshair(main.plot, vertical=True),),
            "pnl": (self._add_crosshair(pnl.plot, vertical=True),),
            "position": (self._add_crosshair(position.plot, vertical=True),),
        }
        self._event_markers = {
            "main": self._add_event_marker(main.plot),
            "pnl": self._add_event_marker(pnl.plot),
            "position": self._add_event_marker(position.plot),
        }

        # Unique sorted timestamps from events_df for nearest-neighbor
        ev = run_data.events_df
        self._timestamps = (
            np.asarray(sorted(ev["timestamp"].unique()), dtype=np.int64)
            if "timestamp" in ev.columns and not ev.empty
            else np.asarray([], dtype=np.int64)
        )

        # SignalProxy rate-limits to ~60Hz to avoid callback storms
        self._proxy = pg.SignalProxy(
            main.plot.scene().sigMouseMoved,
            rateLimit=60,
            slot=self._on_main_moved,
        )

        # Link x-axes so pan/zoom stays synced across all 3 plots
        pnl.plot.setXLink(main.plot)
        position.plot.setXLink(main.plot)

    @staticmethod
    def _add_crosshair(plot: pg.PlotWidget, vertical: bool) -> pg.InfiniteLine:
        # ignoreBounds=True is critical: InfiniteLine has infinite extent
        # on one axis, which blows up autoRange if included in bounds.
        line = pg.InfiniteLine(
            angle=90 if vertical else 0,
            pen=CROSSHAIR_PEN,
            movable=False,
        )
        plot.addItem(line, ignoreBounds=True)
        return line

    def _on_main_moved(self, evt) -> None:
        if not evt:
            return
        scene_pos = evt[0]
        vb = self.main.plot.getViewBox()
        if vb is None or not self.main.plot.sceneBoundingRect().contains(scene_pos):
            return
        view_pos = vb.mapSceneToView(scene_pos)
        x = float(view_pos.x())

        # Nearest timestamp
        ts = self._nearest_ts(x)
        if ts is None:
            return

        self.jump_to_timestamp(ts)

    def jump_to_timestamp(self, ts: int) -> None:
        """Programmatically sync all panels to the nearest available timestamp."""
        nearest = self._nearest_ts(float(ts))
        if nearest is None:
            return
        self._set_timestamp(nearest)

    def highlight_event(self, ts: int, label: str, color: str) -> None:
        """Draw a persistent colored marker for the most recent event jump."""
        nearest = self._nearest_ts(float(ts))
        if nearest is None:
            return
        pen = pg.mkPen(color=color, width=EVENT_HIGHLIGHT_WIDTH)
        for marker in self._event_markers.values():
            marker.setPen(pen)
            marker.setPos(nearest)
            marker.label.setFormat(label)
            marker.label.setColor(color)
            marker.setVisible(True)

    def _set_timestamp(self, ts: int) -> None:
        # Move crosshairs on all 3 plots
        for lines in self._crosshairs.values():
            for line in lines:
                line.setPos(ts)

        # Update info + log
        self.info.update_for_timestamp(ts)
        self.log.scroll_to_timestamp(ts)
        self.timestamp_changed.emit(ts)

    def _nearest_ts(self, x: float) -> int | None:
        if self._timestamps.size == 0:
            return None
        idx = int(np.clip(np.searchsorted(self._timestamps, x), 0, self._timestamps.size - 1))
        # Also check idx-1 for true nearest
        if idx > 0 and abs(self._timestamps[idx - 1] - x) < abs(self._timestamps[idx] - x):
            idx -= 1
        return int(self._timestamps[idx])

    @staticmethod
    def _add_event_marker(plot: pg.PlotWidget) -> pg.InfiniteLine:
        line = pg.InfiniteLine(
            angle=90,
            pen=pg.mkPen("#f9a825", width=EVENT_HIGHLIGHT_WIDTH),
            movable=False,
            label="",
            labelOpts={"position": 0.96},
        )
        line.setVisible(False)
        plot.addItem(line, ignoreBounds=True)
        return line
