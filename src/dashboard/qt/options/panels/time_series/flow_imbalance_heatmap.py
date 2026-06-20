"""Flow imbalance panel — bid/ask pressure per strike."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.shared.theme import apply_white_theme
from src.dashboard.qt.options.snap_controller import SnapController


class FlowImbalanceHeatmapPanel(QWidget):
    """Bar chart of bid/ask imbalance per strike for the current timestamp.

    Color: green = bid-heavy, red = ask-heavy, grey = balanced.
    """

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
        apply_white_theme(self.plot, title="Flow Imbalance", left_label="Imbalance")
        self.plot.setDownsampling(auto=True, mode="peak")
        self.plot.setClipToView(True)
        layout.addWidget(self.plot)

        self._bars: pg.BarGraphItem | None = None

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._refresh()

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    def _compute_imbalance(self, snap: pd.DataFrame) -> pd.DataFrame:
        if snap.empty:
            return pd.DataFrame(
                {"strike": pd.Series(dtype="int64"), "imbalance": pd.Series(dtype="float64")}
            )

        # Prefer bid_size / ask_size if available
        if "bid_size" in snap.columns and "ask_size" in snap.columns:
            snap = snap.copy()
            denom = (snap["bid_size"] + snap["ask_size"]).replace(0, np.nan)
            snap["imbalance"] = (snap["bid_size"] - snap["ask_size"]) / denom
        elif "bid" in snap.columns and "ask" in snap.columns and "mid" in snap.columns:
            # Proxy: mid closer to bid = bid pressure (positive)
            snap = snap.copy()
            spread = (snap["ask"] - snap["bid"]).replace(0, np.nan)
            snap["imbalance"] = 1.0 - 2.0 * (snap["mid"] - snap["bid"]) / spread
        else:
            return pd.DataFrame(
                {"strike": pd.Series(dtype="int64"), "imbalance": pd.Series(dtype="float64")}
            )

        result = snap.groupby("strike")["imbalance"].mean().reset_index()
        return result.sort_values("strike").reset_index(drop=True)

    def _refresh(self, timestamp: int | None = None) -> None:
        self.plot.clear()
        self._bars = None

        ts = timestamp if timestamp is not None else self._controller.current_timestamp
        snap = self._loader.snapshot_at(ts)

        imbalance_df = self._compute_imbalance(snap)
        if imbalance_df.empty:
            return

        strikes = imbalance_df["strike"].to_numpy(dtype=float)
        imbalances = imbalance_df["imbalance"].to_numpy(dtype=float)

        width = float(np.min(np.diff(strikes)) * 0.8) if len(strikes) > 1 else 1.0

        # Group by color to avoid per-bar brush lists (compat with all pyqtgraph versions)
        pos_mask = imbalances > 0.05
        neg_mask = imbalances < -0.05
        neu_mask = ~(pos_mask | neg_mask)

        for mask, color in [(pos_mask, "#43a047"), (neg_mask, "#e53935"), (neu_mask, "#9e9e9e")]:
            if not mask.any():
                continue
            bars = pg.BarGraphItem(
                x=strikes[mask],
                height=imbalances[mask],
                width=width,
                brush=pg.mkBrush(color),
                pen=pg.mkPen(color, width=0.5),
            )
            self.plot.addItem(bars)

        # Zero line
        zero_line = pg.InfiniteLine(
            pos=0.0,
            angle=0,
            pen=pg.mkPen("#111111", width=1, style=Qt.PenStyle.DashLine),
        )
        self.plot.addItem(zero_line)
