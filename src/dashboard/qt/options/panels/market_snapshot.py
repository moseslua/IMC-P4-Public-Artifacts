"""Timestamp-synced options market quality panel."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout, QLabel, QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.snap_controller import SnapController


class MarketSnapshotPanel(QWidget):
    """Compact professional diagnostics for the current options snapshot."""

    _FIELDS: tuple[tuple[str, str, Callable[[object], str]], ...] = (
        ("Timestamp", "timestamp", lambda value: str(value)),
        ("Underlying", "underlying", lambda value: _fmt_float(value, 2)),
        ("ATM strike", "atm_strike", lambda value: _fmt_int(value)),
        ("ATM IV", "atm_iv", lambda value: _fmt_pct(value)),
        ("Fit R2", "fit_r2", lambda value: _fmt_float(value, 3)),
        ("Fit RMSE", "fit_rmse", lambda value: _fmt_float(value, 4)),
        ("Avg spread", "avg_spread", lambda value: _fmt_float(value, 2)),
        ("Spread bps", "avg_spread_bps", lambda value: _fmt_float(value, 1)),
        ("Total depth", "total_depth", lambda value: _fmt_float(value, 0)),
        ("Median depth", "median_depth", lambda value: _fmt_float(value, 0)),
        ("Alerts now", "alert_count", lambda value: _fmt_int(value)),
        ("Arb now", "arb_count", lambda value: _fmt_int(value)),
        ("Fills now", "fill_count", lambda value: _fmt_int(value)),
        ("Fill qty", "fill_qty", lambda value: _fmt_float(value, 0)),
        ("Net delta", "net_delta", lambda value: _fmt_float(value, 2)),
        ("Gross pos", "gross_position", lambda value: _fmt_float(value, 0)),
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
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        title = QLabel("Market Quality", self)
        title.setStyleSheet(
            "font-size: 12px; font-weight: 700; color: #111; padding-bottom: 2px;"
        )
        layout.addWidget(title)

        self._status = QLabel("—", self)
        self._status.setWordWrap(True)
        self._status.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self._status.setStyleSheet(
            "background: #eef3f8; color: #111; padding: 5px 6px; "
            "border: 1px solid #c8d2dc; border-radius: 4px;"
        )
        layout.addWidget(self._status)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(3)
        layout.addLayout(grid)

        self._value_labels: dict[str, QLabel] = {}
        for idx, (label_text, key, _) in enumerate(self._FIELDS):
            row = idx // 2
            col = (idx % 2) * 2
            label = QLabel(label_text, self)
            label.setStyleSheet("color: #555; font-size: 10px;")
            value = QLabel("—", self)
            value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            value.setStyleSheet("color: #111; font-size: 11px; font-weight: 600;")
            value.setMinimumWidth(64)
            grid.addWidget(label, row, col)
            grid.addWidget(value, row, col + 1)
            self._value_labels[key] = value

        layout.addStretch(1)

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._refresh()

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    def _refresh(self, timestamp: int | None = None) -> None:
        ts = timestamp if timestamp is not None else self._controller.current_timestamp
        summary = self._loader.snapshot_summary(ts)
        for _, key, formatter in self._FIELDS:
            self._value_labels[key].setText(formatter(summary.get(key)))

        regime = summary.get("regime") if isinstance(summary.get("regime"), dict) else {}
        smile = regime.get("smile_regime", "unknown")
        market = regime.get("market_regime", "unknown")
        gate = regime.get("strategy_gate", "unknown")
        iv_points = int(summary.get("iv_points") or 0)
        rows = int(summary.get("rows") or 0)
        self._status.setText(
            f"smile {smile} | market {market} | gate {gate} | IV points {iv_points}/{rows}"
        )
        self._status.setStyleSheet(_status_style(str(smile), str(market)))


def _fmt_float(value: object, digits: int) -> str:
    if value is None:
        return "—"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{numeric:,.{digits}f}"


def _fmt_int(value: object) -> str:
    if value is None:
        return "—"
    try:
        return f"{int(float(value)):,}"
    except (TypeError, ValueError):
        return "—"


def _fmt_pct(value: object) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value) * 100.0:.1f}%"
    except (TypeError, ValueError):
        return "—"


def _status_style(smile_regime: str, market_regime: str) -> str:
    color = "#e8f5e9"
    border = "#a5d6a7"
    if smile_regime == "broken" or market_regime in {"wide", "locked_crossed"}:
        color = "#fff8e1"
        border = "#ffcc80"
    if smile_regime == "unknown":
        color = "#eef3f8"
        border = "#c8d2dc"
    return (
        f"background: {color}; color: #111; padding: 5px 6px; "
        f"border: 1px solid {border}; border-radius: 4px;"
    )
