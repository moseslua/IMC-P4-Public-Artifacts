"""Gamma exposure map panel — total gamma per strike."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtWidgets import QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.shared.theme import apply_white_theme
from src.dashboard.qt.options.snap_controller import SnapController


class GammaExposureMapPanel(QWidget):
    """Bar chart of total gamma exposure by strike for the current timestamp.

    Gamma walls (top 3 absolute exposures) are highlighted in red.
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
        apply_white_theme(self.plot, title="Gamma Exposure", left_label="Gamma")
        self.plot.setDownsampling(auto=True, mode="peak")
        self.plot.setClipToView(True)
        layout.addWidget(self.plot)

        self._bars: pg.BarGraphItem | None = None
        self._wall_bars: pg.BarGraphItem | None = None
        self._highlight: pg.BarGraphItem | None = None

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._controller.strike_changed.connect(self._on_strike_changed)
        self._refresh()

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    def _on_strike_changed(self, strike: int) -> None:
        self._refresh()

    def _compute_gamma_by_strike(self, timestamp: int) -> pd.DataFrame:
        # Prefer greeks_df if available
        gdf = self._loader.greeks_at(timestamp)
        if gdf is not None and not gdf.empty and "gamma" in gdf.columns:
            result = gdf.groupby("strike")["gamma"].sum().reset_index()
            return result.sort_values("strike").reset_index(drop=True)

        # Without greeks we cannot compute real gamma — return empty
        return pd.DataFrame(
            {"strike": pd.Series(dtype="int64"), "gamma": pd.Series(dtype="float64")}
        )

    def _refresh(self, timestamp: int | None = None) -> None:
        self.plot.clear()
        self._bars = None
        self._wall_bars = None
        self._highlight = None

        ts = timestamp if timestamp is not None else self._controller.current_timestamp
        gamma_df = self._compute_gamma_by_strike(ts)

        if gamma_df.empty:
            return

        strikes = gamma_df["strike"].to_numpy(dtype=float)
        gammas = gamma_df["gamma"].to_numpy(dtype=float)

        width = float(np.min(np.diff(strikes)) * 0.8) if len(strikes) > 1 else 1.0

        # Identify gamma walls (top 3 by absolute exposure)
        abs_gammas = np.abs(gammas)
        k = min(3, len(gammas))
        threshold = float(np.partition(abs_gammas, -k)[-k]) if len(abs_gammas) > 0 else 0.0

        wall_mask = abs_gammas >= threshold
        normal_mask = ~wall_mask

        # If everything is a wall (e.g., uniform values), treat all as normal bars
        if not normal_mask.any():
            normal_mask = wall_mask.copy()
            wall_mask = np.zeros_like(wall_mask, dtype=bool)

        if normal_mask.any():
            self._bars = pg.BarGraphItem(
                x=strikes[normal_mask],
                height=gammas[normal_mask],
                width=width,
                brush=pg.mkBrush("#1e88e5"),
                pen=pg.mkPen("#0d47a1", width=0.5),
            )
            self.plot.addItem(self._bars)

        if wall_mask.any():
            self._wall_bars = pg.BarGraphItem(
                x=strikes[wall_mask],
                height=gammas[wall_mask],
                width=width,
                brush=pg.mkBrush("#e53935"),
                pen=pg.mkPen("#b71c1c", width=0.5),
            )
            self.plot.addItem(self._wall_bars)


        # Highlight current strike
        current_strike = self._controller.current_strike
        if current_strike is None:
            snap = self._loader.snapshot_at(ts)
            if not snap.empty and "underlying_mid" in snap.columns:
                underlying = float(snap["underlying_mid"].iloc[0])
                nearest_idx = (snap["strike"] - underlying).abs().idxmin()
                current_strike = int(snap.loc[nearest_idx, "strike"])

        if current_strike is not None:
            mask = gamma_df["strike"] == current_strike
            if mask.any():
                hl_strike = gamma_df.loc[mask, "strike"].to_numpy(dtype=float)
                hl_gamma = gamma_df.loc[mask, "gamma"].to_numpy(dtype=float)
                self._highlight = pg.BarGraphItem(
                    x=hl_strike,
                    height=hl_gamma,
                    width=width,
                    brush=pg.mkBrush("#fdd835"),
                    pen=pg.mkPen("#f9a825", width=1),
                )
                self.plot.addItem(self._highlight)
