"""Position risk panel."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.shared.theme import apply_white_theme
from src.dashboard.qt.options.snap_controller import SnapController


class PositionRiskPanel(QWidget):
    """Portfolio greek exposure by strike with a compact risk summary."""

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
        layout.setSpacing(2)

        self._summary = QLabel(self)
        self._summary.setStyleSheet("background: #f5f5f5; color: #111; padding: 4px;")
        layout.addWidget(self._summary)

        self.plot = pg.PlotWidget()
        apply_white_theme(self.plot, title="Position Risk", left_label="risk score")
        self.plot.setDownsampling(auto=True, mode="peak")
        self.plot.setClipToView(True)
        layout.addWidget(self.plot)

        self._risk_df = pd.DataFrame()
        self._bars: pg.BarGraphItem | None = None

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._controller.strike_changed.connect(self._on_strike_changed)
        self._refresh()

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    def _on_strike_changed(self, strike: int) -> None:
        self._refresh()

    def _refresh(self, timestamp: int | None = None) -> None:
        ts = timestamp if timestamp is not None else self._controller.current_timestamp
        self.plot.clear()
        self._bars = None
        self._risk_df = self._compute_risk(ts)
        if self._risk_df.empty:
            self._summary.setText(f"t={ts} | no greek exposure data")
            return

        totals = self._risk_df[["delta", "gamma", "theta", "vega"]].sum()
        max_row = self._risk_df.iloc[self._risk_df["risk_score"].abs().argmax()]
        self._summary.setText(
            f"t={ts} | Δ {totals['delta']:.3f}  Γ {totals['gamma']:.3f}  "
            f"Θ {totals['theta']:.3f}  ν {totals['vega']:.3f}  "
            f"max {int(max_row['strike'])}"
        )

        strikes = self._risk_df["strike"].to_numpy(dtype=float)
        scores = self._risk_df["risk_score"].to_numpy(dtype=float)
        width = float(np.min(np.diff(strikes)) * 0.8) if len(strikes) > 1 else 1.0

        positive = scores >= 0.0
        for mask, color in ((positive, "#1e88e5"), (~positive, "#e53935")):
            if not mask.any():
                continue
            bars = pg.BarGraphItem(
                x=strikes[mask],
                height=scores[mask],
                width=width,
                brush=pg.mkBrush(color),
                pen=pg.mkPen(color, width=0.5),
            )
            self.plot.addItem(bars)
            self._bars = bars

        current_strike = self._controller.current_strike
        if current_strike is not None:
            marker = pg.InfiniteLine(
                pos=float(current_strike),
                angle=90,
                pen=pg.mkPen("#f9a825", width=1),
            )
            self.plot.addItem(marker)

    def _compute_risk(self, timestamp: int) -> pd.DataFrame:
        greeks = self._loader.greeks_at(timestamp)
        if greeks is None or greeks.empty:
            return pd.DataFrame()
        required = {"strike", "delta", "gamma", "theta", "vega"}
        if not required <= set(greeks.columns):
            return pd.DataFrame()
        risk = (
            greeks.groupby("strike", as_index=False)[["delta", "gamma", "theta", "vega"]]
            .sum()
            .sort_values("strike")
            .reset_index(drop=True)
        )
        underlying = self._loader.underlying_price_at(timestamp) or 1.0
        risk["risk_score"] = (
            risk["delta"]
            + risk["gamma"] * underlying
            + 0.1 * risk["vega"]
            + 0.01 * risk["theta"]
        )
        return risk
