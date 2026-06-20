"""Underlying strip panel — shows current underlying price + regime text."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.snap_controller import SnapController


class UnderlyingStripPanel(QWidget):
    """QLabel showing current underlying price and regime text."""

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
        layout.setContentsMargins(4, 4, 4, 4)

        self._price_label = QLabel("—", self)
        self._price_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._price_label.setStyleSheet(
            "font-size: 18px; font-weight: bold; color: #111;"
        )
        layout.addWidget(self._price_label)

        self._detail_label = QLabel("—", self)
        self._detail_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._detail_label.setStyleSheet("font-size: 11px; color: #222;")
        layout.addWidget(self._detail_label)

        self._regime_label = QLabel("—", self)
        self._regime_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._regime_label.setStyleSheet(
            "font-size: 10px; color: #111; padding: 2px; background: #eef3f8;"
        )
        layout.addWidget(self._regime_label)

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._refresh()

    # -- slots ------------------------------------------------------------

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    # -- internals --------------------------------------------------------

    def _refresh(self, timestamp: int | None = None) -> None:
        ts = timestamp if timestamp is not None else self._controller.current_timestamp
        price = self._loader.underlying_price_at(ts)
        self._price_label.setText(f"{price:.2f}" if price is not None else "—")
        summary = self._loader.snapshot_summary(ts)
        atm = _fmt_int(summary.get("atm_strike"))
        atm_mid = _fmt_float(summary.get("atm_mid"), 2)
        atm_spread = _fmt_float(summary.get("atm_spread"), 2)
        spread = _fmt_float(summary.get("avg_spread"), 2)
        spread_bps = _fmt_float(summary.get("avg_spread_bps"), 1)
        depth = _fmt_float(summary.get("total_depth"), 0)
        rows = _fmt_int(summary.get("rows"))
        fills = _fmt_int(summary.get("fill_count"))
        self._detail_label.setText(
            f"ATM {atm} mid {atm_mid} spread {atm_spread} | "
            f"avg spread {spread} ({spread_bps} bp) | depth {depth}"
        )
        self._regime_label.setText(
            f"price replay | {rows} current chain rows | {fills} option fills at this tick"
        )
        self._regime_label.setStyleSheet(
            "font-size: 10px; color: #111; padding: 2px; background: #eef3f8;"
        )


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

