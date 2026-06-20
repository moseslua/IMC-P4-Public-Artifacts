"""Readable option chain table for the current replay timestamp."""

from __future__ import annotations

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QHeaderView, QTableView, QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.snap_controller import SnapController


class ChainTablePanel(QWidget):
    """QTableView showing the option chain for the current timestamp."""

    _COLUMNS = [
        "strike",
        "side",
        "bid",
        "ask",
        "mid",
        "spread",
        "depth",
        "underlying_mid",
        "last_trade_price",
        "last_trade_qty",
        "last_trade_side",
    ]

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

        self._model = QStandardItemModel(self)
        self._model.setHorizontalHeaderLabels(self._COLUMNS)
        self._table = QTableView(self)
        self._table.setModel(self._model)
        self._table.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self._table.setSortingEnabled(True)
        self._table.setAlternatingRowColors(True)
        self._table.setShowGrid(False)
        self._table.verticalHeader().setDefaultSectionSize(22)
        self._table.verticalHeader().setVisible(False)
        self._table.horizontalHeader().setStretchLastSection(False)
        self._table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self._table.setStyleSheet(
            """
            QTableView {
                background: #ffffff;
                alternate-background-color: #f7f9fb;
                color: #111111;
                selection-background-color: #d8e8ff;
                selection-color: #111111;
                font-size: 11px;
            }
            QHeaderView::section {
                background: #eef3f8;
                color: #111111;
                padding: 4px;
                border: 0;
                border-bottom: 1px solid #c8d2dc;
                font-weight: 600;
            }
            """
        )
        layout.addWidget(self._table)

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._refresh()

    # -- public API -------------------------------------------------------

    def refresh(self) -> None:
        self._refresh()

    # -- slots ------------------------------------------------------------

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    # -- internals --------------------------------------------------------

    def _refresh(self, timestamp: int | None = None) -> None:
        ts = timestamp if timestamp is not None else self._controller.current_timestamp
        snap = self._display_snapshot(ts)
        self._model.removeRows(0, self._model.rowCount())
        if snap.empty:
            return
        spread_cutoff = _quantile(snap.get("spread"), 0.80)
        depth_cutoff = _quantile(snap.get("depth"), 0.20)
        for _, row in snap.iterrows():
            items = [
                self._item_for_value(
                    row.get(col),
                    column=col,
                    spread_cutoff=spread_cutoff,
                    depth_cutoff=depth_cutoff,
                )
                for col in self._COLUMNS
            ]
            for item in items:
                item.setEditable(False)
            self._model.appendRow(items)

    def _display_snapshot(self, timestamp: int) -> pd.DataFrame:
        snap = self._loader.snapshot_at(timestamp)
        if snap.empty:
            return snap
        display = snap.copy()
        if {"depth_bid", "depth_ask"} <= set(display.columns):
            display["depth"] = display["depth_bid"].fillna(0) + display["depth_ask"].fillna(0)

        sort_cols = [col for col in ("strike", "side") if col in display.columns]
        if sort_cols:
            display = display.sort_values(sort_cols)
        return display.reset_index(drop=True)

    def _item_for_value(
        self,
        value,
        *,
        column: str,
        spread_cutoff: float | None,
        depth_cutoff: float | None,
    ) -> QStandardItem:
        item = QStandardItem(_format_value(value, column))
        if column not in {"side"}:
            item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
        else:
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        numeric = _as_float(value)
        if column == "spread" and numeric is not None and spread_cutoff is not None:
            if numeric >= spread_cutoff:
                item.setBackground(QColor("#fff8e1"))
                item.setForeground(QColor("#7a4b00"))
        elif column == "depth" and numeric is not None and depth_cutoff is not None:
            if numeric <= depth_cutoff:
                item.setBackground(QColor("#fce4ec"))
                item.setForeground(QColor("#880e4f"))
        elif column == "last_trade_qty" and numeric not in (None, 0.0):
            item.setBackground(QColor("#f1f8e9"))
            font = QFont()
            font.setBold(True)
            item.setFont(font)
        elif column == "last_trade_price" and numeric is not None:
            item.setBackground(QColor("#eef7ee"))
        return item


def _format_value(value, column: str) -> str:
    if column in {"side", "last_trade_side"}:
        if value is None or pd.isna(value) or str(value) in {"None", "nan"}:
            return "—"
        return str(value)
    numeric = _as_float(value)
    if numeric is None:
        return "—"
    if column in {"strike", "last_trade_qty"}:
        return f"{int(round(numeric)):,}"
    if column in {"bid", "ask", "mid", "spread", "underlying_mid", "last_trade_price"}:
        return f"{numeric:.2f}"
    if column == "depth":
        return f"{numeric:,.0f}"
    return str(value)


def _as_float(value) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _quantile(series: pd.Series | None, q: float) -> float | None:
    if series is None:
        return None
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return None
    return float(values.quantile(q))
