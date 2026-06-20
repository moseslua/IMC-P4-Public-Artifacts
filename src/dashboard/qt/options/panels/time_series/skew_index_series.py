"""Skew index series panel — risk-reversal spread over time."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.shared.theme import apply_white_theme
from src.dashboard.qt.options.snap_controller import SnapController
from src.options.skew_tracker import track_skew


class SkewIndexSeriesPanel(QWidget):
    """Risk-reversal spread (25-delta put IV – call IV) over time."""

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
        apply_white_theme(self.plot, title="Skew Index", left_label="Risk Reversal")
        self.plot.setDownsampling(auto=True, mode="peak")
        self.plot.setClipToView(True)
        layout.addWidget(self.plot)

        # track_skew requires side, moneyness and iv
        chain = loader.chain_df.copy()
        if chain.empty or "iv" not in chain.columns:
            self._series: pd.DataFrame = pd.DataFrame(
                {
                    "timestamp": pd.Series(dtype="float64"),
                    "risk_reversal_25d": pd.Series(dtype="float64"),
                    "butterfly_metric": pd.Series(dtype="float64"),
                    "skewness": pd.Series(dtype="float64"),
                }
            )
        else:
            if "underlying_mid" in chain.columns and "moneyness" not in chain.columns:
                chain["moneyness"] = chain["strike"] / chain["underlying_mid"] - 1.0
            if "side" not in chain.columns:
                if "underlying_mid" in chain.columns:
                    chain["side"] = np.where(chain["strike"] >= chain["underlying_mid"], "C", "P")
                else:
                    chain["side"] = "C"
            self._series: pd.DataFrame = track_skew(chain)

        self._curve: pg.PlotDataItem | None = None
        self._zero_line: pg.InfiniteLine | None = None
        self._vline: pg.InfiniteLine | None = None

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._refresh()

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    def _refresh(self, timestamp: int | None = None) -> None:
        self.plot.clear()

        ts = timestamp if timestamp is not None else self._controller.current_timestamp

        if self._series.empty or "risk_reversal_25d" not in self._series.columns:
            return

        x = self._series["timestamp"].to_numpy(dtype=float)
        y = self._series["risk_reversal_25d"].to_numpy(dtype=float)

        valid = ~np.isnan(y)
        if not valid.any():
            return

        self._curve = pg.PlotDataItem(
            x=x[valid],
            y=y[valid],
            pen=pg.mkPen("#1e88e5", width=2),
        )
        self.plot.addItem(self._curve)

        self._zero_line = pg.InfiniteLine(
            pos=0.0,
            angle=0,
            pen=pg.mkPen("#9e9e9e", width=1, style=Qt.PenStyle.DashLine),
        )
        self.plot.addItem(self._zero_line)

        self._vline = pg.InfiniteLine(
            pos=float(ts),
            angle=90,
            pen=pg.mkPen("#e53935", width=1, style=Qt.PenStyle.DashLine),
        )
        self.plot.addItem(self._vline)
