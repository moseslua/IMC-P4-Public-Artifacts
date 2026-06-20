"""Residual heatmap panel."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.shared.theme import apply_white_theme
from src.dashboard.qt.options.snap_controller import SnapController


class ResidualHeatmapPanel(QWidget):
    """Strike x timestamp heatmap of fitted-smile residuals."""

    def __init__(
        self,
        loader: OptionsDataLoader,
        controller: SnapController,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._loader = loader
        self._controller = controller

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.plot = pg.PlotWidget()
        apply_white_theme(self.plot, title="Residual Heatmap", left_label="strike")
        self.plot.setLabel("bottom", "timestamp", color="#111111")
        self.plot.setMouseEnabled(x=True, y=True)
        layout.addWidget(self.plot)

        self._image: pg.ImageItem | None = None
        self._vline: pg.InfiniteLine | None = None
        self._hline: pg.InfiniteLine | None = None
        self._matrix = np.empty((0, 0), dtype=float)
        self._timestamps: list[int] = []
        self._strikes: list[int] = []

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._controller.strike_changed.connect(self._on_strike_changed)
        self._rebuild()

    # -- slots ------------------------------------------------------------

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._move_timestamp_marker(timestamp)

    def _on_strike_changed(self, strike: int) -> None:
        self._move_strike_marker(strike)

    # -- internals --------------------------------------------------------

    def _rebuild(self) -> None:
        self.plot.clear()
        self._image = None
        self._vline = None
        self._hline = None

        matrix_df = self._build_matrix(self._loader.chain_df)
        if matrix_df.empty:
            return

        self._timestamps = [int(ts) for ts in matrix_df.columns.tolist()]
        self._strikes = [int(strike) for strike in matrix_df.index.tolist()]
        self._matrix = matrix_df.to_numpy(dtype=float)

        finite = self._matrix[np.isfinite(self._matrix)]
        if finite.size == 0:
            return

        level = float(np.nanmax(np.abs(finite)))
        level = max(level, 1e-9)
        image_data = np.nan_to_num(self._matrix, nan=0.0)

        cmap = pg.ColorMap(
            pos=np.array([0.0, 0.5, 1.0]),
            color=np.array(
                [
                    [67, 160, 71, 255],
                    [245, 245, 245, 255],
                    [229, 57, 53, 255],
                ],
                dtype=np.ubyte,
            ),
        )

        self._image = pg.ImageItem(axisOrder="row-major")
        self._image.setLookupTable(cmap.getLookupTable(0.0, 1.0, 256))
        self._image.setImage(image_data, autoLevels=False, levels=(-level, level))
        self._image.setRect(self._image_rect())
        self.plot.addItem(self._image)

        self._move_timestamp_marker(self._controller.current_timestamp)
        if self._controller.current_strike is not None:
            self._move_strike_marker(self._controller.current_strike)

    @staticmethod
    def _build_matrix(chain_df: pd.DataFrame) -> pd.DataFrame:
        required = {"timestamp", "strike", "smile_residual"}
        if chain_df.empty or not required <= set(chain_df.columns):
            return pd.DataFrame()
        pivot = chain_df.pivot_table(
            index="strike",
            columns="timestamp",
            values="smile_residual",
            aggfunc="mean",
        )
        return pivot.sort_index(axis=0).sort_index(axis=1)

    def _image_rect(self) -> QRectF:
        if not self._timestamps or not self._strikes:
            return QRectF(0.0, 0.0, 1.0, 1.0)
        x0 = float(min(self._timestamps))
        y0 = float(min(self._strikes))
        x_width = float(max(self._timestamps) - x0) or 1.0
        y_height = float(max(self._strikes) - y0) or 1.0
        return QRectF(x0, y0, x_width, y_height)

    def _move_timestamp_marker(self, timestamp: int) -> None:
        if self._vline is None:
            self._vline = pg.InfiniteLine(
                pos=float(timestamp),
                angle=90,
                pen=pg.mkPen("#111111", width=1, style=Qt.PenStyle.DashLine),
            )
            self.plot.addItem(self._vline)
        else:
            self._vline.setValue(float(timestamp))

    def _move_strike_marker(self, strike: int) -> None:
        if self._hline is None:
            self._hline = pg.InfiniteLine(
                pos=float(strike),
                angle=0,
                pen=pg.mkPen("#f9a825", width=1, style=Qt.PenStyle.DashLine),
            )
            self.plot.addItem(self._hline)
        else:
            self._hline.setValue(float(strike))
