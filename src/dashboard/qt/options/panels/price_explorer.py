"""Price-first replay panel for the options dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QSplitter, QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.shared.theme import apply_white_theme
from src.dashboard.qt.options.snap_controller import SnapController


class PriceExplorerPanel(QWidget):
    """Underlying and option mid-price curves over the full replay."""

    _COLORS = (
        "#1565c0",
        "#2e7d32",
        "#c62828",
        "#6a1b9a",
        "#ef6c00",
        "#00838f",
        "#ad1457",
        "#5d4037",
        "#455a64",
        "#7b1fa2",
    )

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

        self._summary = QLabel("—", self)
        self._summary.setStyleSheet(
            "background: #f7f9fb; color: #111; padding: 5px 8px; "
            "border: 1px solid #d9e1e8;"
        )
        layout.addWidget(self._summary)

        split = QSplitter(Qt.Orientation.Vertical, self)
        self.underlying_plot = pg.PlotWidget()
        apply_white_theme(
            self.underlying_plot,
            title="Underlying Price",
            left_label="underlying mid",
        )
        self.option_plot = pg.PlotWidget()
        apply_white_theme(
            self.option_plot,
            title="Option Mid Prices by Strike",
            left_label="option mid",
        )
        split.addWidget(self.underlying_plot)
        split.addWidget(self.option_plot)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 2)
        split.setSizes([220, 440])
        layout.addWidget(split, stretch=1)

        self._underlying_vline: pg.InfiniteLine | None = None
        self._option_vline: pg.InfiniteLine | None = None
        self._underlying_series = self._build_underlying_series()
        self._option_series = self._build_option_series()

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._controller.strike_changed.connect(self._on_strike_changed)
        self._draw_static_curves()
        self._refresh_markers()

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh_markers(timestamp)

    def _on_strike_changed(self, strike: int) -> None:
        self._draw_option_curves()
        self._refresh_markers()

    def _draw_static_curves(self) -> None:
        self.underlying_plot.clear()
        self.option_plot.clear()

        if not self._underlying_series.empty:
            self.underlying_plot.plot(
                self._underlying_series["timestamp"].to_numpy(dtype=float),
                self._underlying_series["underlying_mid"].to_numpy(dtype=float),
                pen=pg.mkPen("#111111", width=2.0),
                name="underlying",
            )

        self._draw_option_curves()

    def _draw_option_curves(self) -> None:
        self.option_plot.clear()
        selected = self._selected_strike(self._controller.current_timestamp)
        for idx, (strike, frame) in enumerate(self._option_series):
            color = self._COLORS[idx % len(self._COLORS)]
            is_selected = selected is not None and int(strike) == int(selected)
            qcolor = pg.mkColor(color)
            if not is_selected:
                qcolor.setAlpha(150)
            pen = pg.mkPen(qcolor, width=3.0 if is_selected else 1.35)
            self.option_plot.plot(
                frame["timestamp"].to_numpy(dtype=float),
                frame["mid"].to_numpy(dtype=float),
                pen=pen,
                name=str(int(strike)),
            )

    def _refresh_markers(self, timestamp: int | None = None) -> None:
        ts = timestamp if timestamp is not None else self._controller.current_timestamp
        self._underlying_vline = _move_vline(
            self.underlying_plot,
            self._underlying_vline,
            ts,
        )
        self._option_vline = _move_vline(self.option_plot, self._option_vline, ts)
        self._summary.setText(self._summary_text(ts))

    def _summary_text(self, timestamp: int) -> str:
        summary = self._loader.snapshot_summary(timestamp)
        price = _fmt_float(summary.get("underlying"), 2)
        atm = _fmt_int(summary.get("atm_strike"))
        atm_mid = _fmt_float(summary.get("atm_mid"), 2)
        spread = _fmt_float(summary.get("atm_spread"), 2)
        rows = _fmt_int(summary.get("rows"))
        strikes = _fmt_int(summary.get("strike_count"))
        return (
            f"t={timestamp:,} | underlying {price} | ATM {atm} mid {atm_mid} "
            f"spread {spread} | {strikes} strikes / {rows} rows"
        )

    def _selected_strike(self, timestamp: int) -> int | None:
        if self._controller.current_strike is not None:
            return int(self._controller.current_strike)
        summary = self._loader.snapshot_summary(timestamp)
        value = summary.get("atm_strike")
        return None if value is None else int(value)

    def _build_underlying_series(self) -> pd.DataFrame:
        chain = self._loader.chain_df
        if not {"timestamp", "underlying_mid"} <= set(chain.columns):
            return pd.DataFrame(columns=["timestamp", "underlying_mid"])
        return (
            chain.groupby("timestamp", as_index=False)["underlying_mid"]
            .first()
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

    def _build_option_series(self) -> list[tuple[int, pd.DataFrame]]:
        chain = self._loader.chain_df
        if not {"timestamp", "strike", "mid"} <= set(chain.columns):
            return []
        groups: list[tuple[int, pd.DataFrame]] = []
        for strike, frame in chain.groupby("strike"):
            series = (
                frame[["timestamp", "mid"]]
                .dropna()
                .sort_values("timestamp")
                .reset_index(drop=True)
            )
            mids = pd.to_numeric(series["mid"], errors="coerce")
            if not series.empty and np.isfinite(mids).any():
                groups.append((int(strike), series))
        return sorted(groups, key=lambda item: item[0])


def _move_vline(
    plot: pg.PlotWidget,
    line: pg.InfiniteLine | None,
    timestamp: int,
) -> pg.InfiniteLine:
    if line is None:
        line = pg.InfiniteLine(
            pos=float(timestamp),
            angle=90,
            pen=pg.mkPen("#111111", width=1, style=Qt.PenStyle.DashLine),
        )
        plot.addItem(line)
    else:
        line.setValue(float(timestamp))
    return line


def _fmt_float(value: object, digits: int) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _fmt_int(value: object) -> str:
    if value is None:
        return "—"
    try:
        return f"{int(float(value)):,}"
    except (TypeError, ValueError):
        return "—"
