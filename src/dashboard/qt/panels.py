"""Qt dashboard panels — Frankfurt-style zone 1-3 + log viewer.

Governed by `dashboard-frankfurt` capability spec.
"""

from __future__ import annotations

import bisect
import json
from typing import Iterable

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDockWidget,
    QLabel,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.dashboard.figures_v2 import (
    PARTICIPATION_TYPES,
    ROLLING_WINDOW,
    apply_normalize,
)
from src.dashboard.qt.data import RunData, parse_imc_log_entries, position_limits_from_meta


def _label_font():
    from PySide6.QtGui import QFont
    f = QFont()
    f.setPointSize(8)
    f.setBold(True)
    return f


def _inside_label_font():
    """Smaller, bold font for qty labels that go INSIDE markers."""
    from PySide6.QtGui import QFont
    f = QFont()
    f.setPointSize(7)
    f.setBold(True)
    return f


def _apply_white_theme(plot: pg.PlotWidget, *, title: str, left_label: str) -> None:
    """Shared white-background theme for all 3 plots."""
    plot.setBackground("w")
    plot.getAxis("bottom").setTextPen("#111111")
    plot.getAxis("left").setTextPen("#111111")
    plot.getAxis("bottom").setPen("#888888")
    plot.getAxis("left").setPen("#888888")
    plot.setTitle(title, color="#111111", size="10pt")
    plot.setLabel("bottom", "timestamp", color="#111111")
    plot.setLabel("left", left_label, color="#111111")
    plot.showGrid(x=True, y=True, alpha=0.2)


# ---------------------------------------------------------------------------
# Visual style constants (Frankfurt-style)
# ---------------------------------------------------------------------------

_BID_RGB = (30, 136, 229)    # #1e88e5
_ASK_RGB = (221, 44, 0)      # #dd2c00
# Alpha + width per orderbook level — L0 is the best (full opacity, thickest),
# deeper levels fade both in opacity and stroke weight so the top-of-book
# reads unambiguously while the deeper queue is still visible as context.
_LEVEL_ALPHA = [255, 175, 115, 75, 55]   # indexed by level; deeper = fainter
_LEVEL_WIDTH = [1.9, 1.4, 1.1, 0.9, 0.8]


def _level_pen(side: str, level: int) -> pg.mkPen:
    """Return a pen for a (side, level) orderbook trace.

    Level 0 = best bid / ask, rendered with full opacity and the
    thickest stroke; deeper levels fade.
    """
    rgb = _BID_RGB if side == "bid" else _ASK_RGB
    idx = min(level, len(_LEVEL_ALPHA) - 1)
    return pg.mkPen(
        color=(rgb[0], rgb[1], rgb[2], _LEVEL_ALPHA[idx]),
        width=_LEVEL_WIDTH[idx],
    )


MID_PEN = pg.mkPen(color="#222222", width=1.2, style=Qt.PenStyle.DashLine)
WALL_PEN = pg.mkPen(color="#000000", width=1.0)
LIMIT_PEN = pg.mkPen(color="#999999", width=0.8, style=Qt.PenStyle.DashLine)

# Participation-taxonomy styles (per user spec 2026-04-20):
#   our_taker  — amber triangle (up for BUY we took, down for SELL we took)
#   our_maker  — hollow cyan circle (we posted, bot hit)
#   bot_bot_buy  — square, red edge (bot aggressor was buyer)
#   bot_bot_sell — square, green edge (bot aggressor was seller)
# Base size derived from qty via `_log_size(qty)` — bigger qty → bigger marker.
# A label with the integer qty is drawn for any trade with qty ≥ label_threshold
# (default 10, tuneable via ThresholdSliders.min_label_qty).
_PARTICIPATION_STYLE = {
    "our_taker_buy":  dict(symbol="t1",  # triangle-up: we BOUGHT = took the ask
                           brush=pg.mkBrush(255, 193, 7, 230),
                           pen=pg.mkPen("#111111", width=1.0)),
    "our_taker_sell": dict(symbol="t",   # triangle-down: we SOLD = took the bid
                           brush=pg.mkBrush(255, 193, 7, 230),
                           pen=pg.mkPen("#111111", width=1.0)),
    "our_maker":      dict(symbol="o",   # hollow circle — we posted, bot took
                           brush=pg.mkBrush(0, 188, 212, 35),
                           pen=pg.mkPen("#00838f", width=0.9)),
    "bot_bot_buy":    dict(symbol="s",   # square, red edge — aggressor was buyer
                           brush=pg.mkBrush("#9e9e9e"),
                           pen=pg.mkPen("#e53935", width=1.2)),
    "bot_bot_sell":   dict(symbol="s",   # square, green edge — aggressor was seller
                           brush=pg.mkBrush("#9e9e9e"),
                           pen=pg.mkPen("#43a047", width=1.2)),
    # Raw-data mode: no own trades, so we can reuse triangles for bots.
    # Blue fill = aggressor buy, red fill = aggressor sell; black edge.
    "raw_bot_buy":    dict(symbol="t1",  # triangle-up, blue fill
                           brush=pg.mkBrush("#1e88e5"),
                           pen=pg.mkPen("#000000", width=1.0)),
    "raw_bot_sell":   dict(symbol="t",   # triangle-down, red fill
                           brush=pg.mkBrush("#e53935"),
                           pen=pg.mkPen("#000000", width=1.0)),
}


MARKOUT_GOOD_PEN = pg.mkPen("#2e7d32", width=2.0)
MARKOUT_BAD_PEN = pg.mkPen("#c62828", width=2.0)
MARKOUT_FLAT_PEN = pg.mkPen("#616161", width=1.2)


def _markout_pen(row: pd.Series, default_pen) -> object:
    """Color marker edge by +5 tick markout when available."""
    value = row.get("markout_5")
    if value is None or pd.isna(value):
        value = row.get("markout_1")
    if value is None or pd.isna(value):
        return default_pen
    value_f = float(value)
    if value_f > 0:
        return MARKOUT_GOOD_PEN
    if value_f < 0:
        return MARKOUT_BAD_PEN
    return MARKOUT_FLAT_PEN


def _log_size(qty: int | float, scale: float = 1.0) -> float:
    """Scale marker size with log(qty). qty=1 → ~12px; qty=10 → ~22px; qty=50 → ~28px.

    Sized big enough for the qty number to fit INSIDE the marker for
    most realistic trade sizes. Pass `scale=1.25` to make makers
    visibly larger than takers (per user spec).
    """
    base = max(12.0, 8.0 + 6.0 * np.log1p(max(float(qty), 0.0)))
    return base * scale


# ---------------------------------------------------------------------------
# MainPlotPanel — zone 1
# ---------------------------------------------------------------------------

class MainPlotPanel(QWidget):
    """Primary orderbook step-line plot + trade markers."""

    hover_changed = Signal(int, float)  # (timestamp_nearest, y_value)

    def __init__(self, run_data: RunData, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._run_data = run_data
        self._product: str = run_data.products[0] if run_data.products else ""
        self._normalize_mode: str = "none"
        # Default: all 3 participation types visible
        self._participation_filter: frozenset[str] = frozenset(PARTICIPATION_TYPES)
        self._qty_min: int = 0
        self._qty_max: int = 1000
        self._min_label_qty: int = 10  # show qty label for trades ≥ this
        # Level / side visibility flags
        self._visible_sides: frozenset[str] = frozenset({"bid", "ask"})
        self._visible_levels: frozenset[int] = frozenset({0, 1, 2, 3, 4})

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._banner: QLabel | None = None
        if not run_data.has_orderbook:
            self._banner = QLabel(
                "Run captured without capture_detail=True — re-run the "
                "backtest to enable the orderbook view.",
                self,
            )
            self._banner.setStyleSheet(
                "background: #fff3cd; border-left: 4px solid #ffc107; "
                "padding: 8px; color: #666;"
            )
            layout.addWidget(self._banner)

        self.plot = pg.PlotWidget(title="Orderbook")
        _apply_white_theme(self.plot, title="Orderbook", left_label="price")
        self.plot.setDownsampling(auto=True, mode="peak")
        self.plot.setClipToView(True)
        self.plot.enableAutoRange("xy", True)
        self.plot.addLegend(offset=(10, 10))
        layout.addWidget(self.plot)

        # Trace registries (keep references so we can toggle/update)
        self._level_items: list[pg.PlotDataItem] = []
        self._wall_mid_item: pg.PlotDataItem | None = None
        self._trade_items: dict[str, pg.ScatterPlotItem] = {}
        self._qty_labels: list[pg.TextItem] = []

        self._render_all()

    # -- public API -------------------------------------------------------

    @property
    def product(self) -> str:
        return self._product

    def set_product(self, product: str) -> None:
        if product == self._product or product not in self._run_data.products:
            return
        self._product = product
        self._render_all()

    def set_normalize_mode(self, mode: str) -> None:
        if mode == self._normalize_mode:
            return
        self._normalize_mode = mode
        self._render_all()

    def set_participation_filter(self, enabled: Iterable[str]) -> None:
        enabled_set = frozenset(enabled)
        if enabled_set == self._participation_filter:
            return
        self._participation_filter = enabled_set
        self._render_trades()

    # Kept for back-compat with existing callers / tests
    def set_trader_filter(self, enabled: Iterable[str]) -> None:
        self.set_participation_filter(enabled)

    def set_qty_range(self, qty_min: int, qty_max: int) -> None:
        if qty_min == self._qty_min and qty_max == self._qty_max:
            return
        self._qty_min = qty_min
        self._qty_max = qty_max
        self._render_trades()

    def set_min_label_qty(self, threshold: int) -> None:
        if threshold == self._min_label_qty:
            return
        self._min_label_qty = threshold
        self._render_trades()

    def set_level_visibility(self, sides: Iterable[str], levels: Iterable[int]) -> None:
        """Show/hide orderbook step-lines by (side, level).

        Uses per-item setVisible() so autorange is preserved and we
        don't pay the cost of re-rendering on every checkbox toggle.
        """
        self._visible_sides = frozenset(sides)
        self._visible_levels = frozenset(levels)
        for item in self._level_items:
            nm = item.name() or ""
            # Name is "bid L0" / "ask L1" etc.
            parts = nm.split()
            if len(parts) >= 2 and parts[1].startswith("L"):
                side = parts[0]
                try:
                    lvl = int(parts[1][1:])
                except ValueError:
                    continue
                item.setVisible(side in self._visible_sides and lvl in self._visible_levels)

    # -- rendering --------------------------------------------------------

    def _render_all(self) -> None:
        self._clear_existing()
        if not self._run_data.has_orderbook:
            return
        self._render_orderbook()
        self._render_wall_mid()
        self._render_trades()
        self._update_y_label()
        # Force autoRange so switching normalize-mode rescales y-axis
        # to the new delta-range (e.g. -5..+5) instead of keeping the
        # absolute-price range (9985..10020).
        self.plot.autoRange()

    def _clear_existing(self) -> None:
        for item in self._level_items:
            self.plot.removeItem(item)
        self._level_items.clear()
        if self._wall_mid_item is not None:
            self.plot.removeItem(self._wall_mid_item)
            self._wall_mid_item = None
        for item in self._trade_items.values():
            self.plot.removeItem(item)
        self._trade_items.clear()
        for label in self._qty_labels:
            self.plot.removeItem(label)
        self._qty_labels.clear()

    def _render_orderbook(self) -> None:
        ob = self._run_data.orderbook_df
        sub = ob[ob["product"] == self._product]
        if sub.empty:
            return
        # Build the universe of timestamps we'll reindex each level against.
        # Without this, when the book thins (e.g. only 2 levels present), the
        # deeper-level step-line would extend stale values forward and appear
        # to "cross" upper levels — creating the illusion that L1 is closer
        # to mid than L0. Reindexing with NaN at missing ticks makes
        # pyqtgraph's `connect='finite'` break the line cleanly instead.
        all_ts = np.sort(sub["timestamp"].unique())
        # Build timestamp → wall_mid lookup once for this product
        wm = self._run_data.wall_mid_for(self._product).sort_index().ffill().bfill()
        wm_at_ts = pd.Series(
            [wm.get(ts, float("nan")) for ts in all_ts], index=all_ts,
        )
        levels = sorted(sub["level"].unique())
        for side in ("bid", "ask"):
            side_rows = sub[sub["side"] == side]
            for level in levels:
                lvl = side_rows[side_rows["level"] == level]
                if lvl.empty:
                    continue
                # Reindex: for every timestamp in `all_ts`, either a price
                # or NaN. NaN → the step-line breaks at that tick.
                prices = lvl.set_index("timestamp")["price"].reindex(all_ts)
                if self._normalize_mode == "wall_mid":
                    prices_plot = apply_normalize(
                        prices.reset_index(drop=True),
                        "wall_mid",
                        wm_at_ts.reset_index(drop=True),
                    )
                else:
                    prices_plot = apply_normalize(
                        prices.reset_index(drop=True),
                        self._normalize_mode,
                    )
                item = pg.PlotDataItem(
                    x=all_ts,
                    y=prices_plot.to_numpy(),
                    pen=_level_pen(side, level),
                    connect="finite",  # break line at NaN
                    stepMode="right",
                    name=f"{side} L{level}",
                )
                self.plot.addItem(item)
                self._level_items.append(item)

    def _render_wall_mid(self) -> None:
        if self._normalize_mode != "none":
            return  # when normalized, the 0 line IS wall_mid
        wm = self._run_data.wall_mid_for(self._product).dropna()
        if wm.empty:
            return
        item = pg.PlotDataItem(
            x=wm.index.to_numpy(),
            y=wm.to_numpy(),
            pen=WALL_PEN,
            name="wall_mid",
        )
        self.plot.addItem(item)
        self._wall_mid_item = item

    def _render_trades(self) -> None:
        # Clear existing scatter items + qty labels
        for item in self._trade_items.values():
            self.plot.removeItem(item)
        self._trade_items.clear()
        for label in self._qty_labels:
            self.plot.removeItem(label)
        self._qty_labels.clear()

        trades = self._run_data.trades_df
        if trades.empty:
            return
        trades = trades[trades["symbol"] == self._product]
        if trades.empty:
            return
        # Participation filter
        trades = trades[trades["trader_type"].isin(self._participation_filter)]
        # Qty range filter
        trades = trades[
            (trades["quantity"] >= self._qty_min)
            & (trades["quantity"] <= self._qty_max)
        ]
        if trades.empty:
            return

        # Align wall_mid for normalize
        wm = self._run_data.wall_mid_for(self._product)
        if self._normalize_mode == "wall_mid" and not wm.empty:
            wm_aligned = pd.Series(
                [wm.get(ts, float("nan")) for ts in trades["timestamp"]],
                index=trades.index,
            )
            plot_y = apply_normalize(trades["price"], "wall_mid", wm_aligned)
        else:
            plot_y = apply_normalize(trades["price"], self._normalize_mode)

        # Split our_taker by side so we can use up/down triangles
        def _render_bucket(
            bucket_name: str, sub: pd.DataFrame, style_key: str,
            *, size_scale: float = 1.0, always_label: bool = False,
            label_color: str = "#111111", labels_enabled: bool = True,
        ) -> None:
            if sub.empty:
                return
            style = _PARTICIPATION_STYLE[style_key]
            sizes = [_log_size(q, size_scale) for q in sub["quantity"]]
            spots = []
            for (_, row), y_val, size in zip(
                sub.iterrows(), plot_y.loc[sub.index], sizes,
            ):
                spots.append({
                    "pos": (float(row["timestamp"]), float(y_val)),
                    "data": {
                        "quantity": int(row["quantity"]),
                        "trader_type": row["trader_type"],
                        "side": row["side"],
                        "markout_1": row.get("markout_1"),
                        "markout_5": row.get("markout_5"),
                        "markout_10": row.get("markout_10"),
                    },
                    "symbol": style["symbol"],
                    "brush": style["brush"],
                    "pen": _markout_pen(row, style["pen"]),
                    "size": size,
                })
            scatter = pg.ScatterPlotItem(
                spots=spots,
                hoverable=True,
                name=bucket_name,
            )
            scatter.setZValue(20)
            self.plot.addItem(scatter)
            self._trade_items[bucket_name] = scatter
            # Qty labels INSIDE the marker — always for US trades, gated by
            # threshold for bot_bot so the background doesn't clutter.
            for ts, y_val, qty in zip(
                sub["timestamp"], plot_y.loc[sub.index], sub["quantity"],
            ):
                if not labels_enabled:
                    continue
                if not always_label and qty < self._min_label_qty:
                    continue
                label = pg.TextItem(
                    text=str(int(qty)),
                    color=label_color,
                    anchor=(0.5, 0.5),  # centered inside the marker
                )
                label.setPos(float(ts), float(y_val))
                label.setFont(_inside_label_font())
                label.setZValue(30)
                self.plot.addItem(label, ignoreBounds=True)
                self._qty_labels.append(label)

        # our_taker split by side (triangles). Labels are threshold-gated so
        # the marker shape remains visible on dense taker runs.
        ot_buy = trades[(trades["trader_type"] == "our_taker") & (trades["side"] == "BUY")]
        ot_sell = trades[(trades["trader_type"] == "our_taker") & (trades["side"] == "SELL")]
        _render_bucket("our_taker (buy — took ask)", ot_buy, "our_taker_buy",
                       size_scale=1.2, always_label=False, label_color="#111111")
        _render_bucket("our_taker (sell — took bid)", ot_sell, "our_taker_sell",
                       size_scale=1.2, always_label=False, label_color="#111111")

        # our_maker — bigger than takers so our posted fills stand out
        om = trades[trades["trader_type"] == "our_maker"]
        _render_bucket("our_maker (bot took from us)", om, "our_maker",
                       size_scale=0.9, always_label=False,
                       label_color="#000000", labels_enabled=False)

        # bot_bot — threshold-gated so we don't clutter with thousands of labels
        bb_buy = trades[trades["trader_type"] == "bot_bot_buy"]
        bb_sell = trades[trades["trader_type"] == "bot_bot_sell"]
        _render_bucket("bot ↔ bot (agg buy)", bb_buy, "bot_bot_buy",
                   size_scale=1.0, always_label=False, label_color="#000000")
        _render_bucket("bot ↔ bot (agg sell)", bb_sell, "bot_bot_sell",
                   size_scale=1.0, always_label=False, label_color="#000000")

        # raw-data mode: triangles (no own trades to collide with)
        rb_buy = trades[trades["trader_type"] == "raw_bot_buy"]
        rb_sell = trades[trades["trader_type"] == "raw_bot_sell"]
        _render_bucket("raw bot (agg buy)", rb_buy, "raw_bot_buy",
                   size_scale=1.0, always_label=False, label_color="#000000")
        _render_bucket("raw bot (agg sell)", rb_sell, "raw_bot_sell",
                   size_scale=1.0, always_label=False, label_color="#000000")

    def _aligned_wall_mid(self, orderbook_index: pd.Index) -> pd.Series:
        """Return wall_mid values aligned to each orderbook row index.

        Forward-fills then back-fills NaNs so normalize-by-wall_mid
        doesn't produce blank step-lines at ticks where book depth
        dropped below the qty≥10 filter. Without the fill, a NaN
        subtraction cascades to all normalized prices and pyqtgraph
        renders nothing.
        """
        wm = self._run_data.wall_mid_for(self._product)
        if wm.empty:
            return pd.Series([float("nan")] * len(orderbook_index), index=orderbook_index)
        # Fill NaN wall_mid values to preserve step-line continuity
        wm_filled = wm.sort_index().ffill().bfill()
        ob = self._run_data.orderbook_df
        ts_for_rows = ob.loc[orderbook_index, "timestamp"]
        return pd.Series(
            [wm_filled.get(ts, float("nan")) for ts in ts_for_rows],
            index=orderbook_index,
        )

    def _update_y_label(self) -> None:
        if self._normalize_mode == "none":
            self.plot.setLabel("left", "price")
        elif self._normalize_mode == "wall_mid":
            self.plot.setLabel("left", "price − wall_mid")
        else:
            self.plot.setLabel("left", f"price − rolling_mean({ROLLING_WINDOW})")


# ---------------------------------------------------------------------------
# PnLPanel — zone 2
# ---------------------------------------------------------------------------

class PnLPanel(QWidget):
    """Cumulative PnL (summed across products) with per-product overlays."""

    def __init__(self, run_data: RunData, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        import logging
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.plot = pg.PlotWidget(title="PnL")
        _apply_white_theme(self.plot, title="PnL", left_label="cumulative PnL")
        self.plot.enableAutoRange("xy", True)
        self.plot.addLegend(offset=(10, 10))
        layout.addWidget(self.plot)

        ev = run_data.events_df
        if ev.empty or "pnl" not in ev.columns:
            logging.warning("[PnLPanel] events_df empty or missing 'pnl' col")
            return
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
        total = ev.groupby("timestamp")["pnl"].sum().sort_index()
        self.plot.plot(
            x=total.index.to_numpy(), y=total.to_numpy(),
            pen=pg.mkPen("#222222", width=2), name="total",
        )
        for i, (product, sub) in enumerate(ev.groupby("product")):
            sub = sub.sort_values("timestamp")
            self.plot.plot(
                x=sub["timestamp"].to_numpy(), y=sub["pnl"].to_numpy(),
                pen=pg.mkPen(colors[i % len(colors)], width=1), name=product,
            )
        self.plot.autoRange()
        logging.info(
            "[PnLPanel] rendered: %d products, total PnL final=%+.2f",
            ev["product"].nunique(), float(total.iloc[-1]) if len(total) else 0.0,
        )


# ---------------------------------------------------------------------------
# PositionPanel — zone 3
# ---------------------------------------------------------------------------

class PositionPanel(QWidget):
    """Net position over time with product-specific limit bands."""

    def __init__(self, run_data: RunData, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        import logging
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.plot = pg.PlotWidget(title="Position")
        _apply_white_theme(self.plot, title="Position", left_label="position")
        self.plot.enableAutoRange("xy", True)
        self.plot.addLegend(offset=(10, 10))
        layout.addWidget(self.plot)

        ev = run_data.events_df
        if ev.empty or "position" not in ev.columns:
            logging.warning("[PositionPanel] events_df empty or missing 'position' col")
            return
        limits = position_limits_from_meta(run_data.meta, run_data.products)
        for limit in sorted(set(limits.values())):
            # `ignoreBounds=True` is CRITICAL: InfiniteLine is infinite in x;
            # without it autorange zooms out to a huge x-range.
            self.plot.addItem(pg.InfiniteLine(
                pos=limit, angle=0, pen=LIMIT_PEN,
            ), ignoreBounds=True)
            self.plot.addItem(pg.InfiniteLine(
                pos=-limit, angle=0, pen=LIMIT_PEN,
            ), ignoreBounds=True)
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
        n_rendered = 0
        for i, (product, sub) in enumerate(ev.groupby("product")):
            sub = sub.sort_values("timestamp")
            self.plot.plot(
                x=sub["timestamp"].to_numpy(), y=sub["position"].to_numpy(),
                pen=pg.mkPen(colors[i % len(colors)], width=1.2),
                stepMode="right",
                name=product,
            )
            n_rendered += 1
        self.plot.autoRange()
        logging.info(
            "[PositionPanel] rendered: %d products, range=[%d..%d]",
            n_rendered,
            int(ev["position"].min()), int(ev["position"].max()),
        )


# ---------------------------------------------------------------------------
# LogViewerDock — zone 4+
# ---------------------------------------------------------------------------

class LogViewerDock(QDockWidget):
    """Hover-synced log viewer in a detachable/floatable bottom dock.

    Parses the IMC visualizer JSON format (newline-separated objects
    with `{sandboxLog, lambdaLog, timestamp}`) and renders one
    per-timestamp card with position, trades, strategy state trimmed.
    """

    # Override sizeHint so Qt doesn't compute the dock's preferred size
    # from the QTextEdit's full-content height (which would be huge and
    # convince the maximize layout to give the dock the whole lower half).
    def sizeHint(self):  # type: ignore[override]
        from PySide6.QtCore import QSize
        return QSize(800, 220)

    def minimumSizeHint(self):  # type: ignore[override]
        from PySide6.QtCore import QSize
        return QSize(200, 120)

    def __init__(self, run_data: RunData, parent: QWidget | None = None) -> None:
        super().__init__("Log viewer", parent)
        self.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetClosable
            | QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
        )

        self._entries = _parse_imc_log(run_data)
        self._timestamps: list[int] = [e["timestamp"] for e in self._entries]

        # HTML-formatted card per tick; QTextEdit supports HTML
        self._text = QTextEdit(self)
        self._text.setReadOnly(True)
        self._text.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        self._text.setStyleSheet(
            "font-family: Consolas, 'Courier New', monospace; font-size: 9pt;"
            "background: #fafafa;"
        )
        self._text.setHtml(self._render_all())
        self.setWidget(self._text)

        # Map timestamp → document block number for fast scroll
        self._block_by_ts: dict[int, int] = {}

    def _render_all(self) -> str:
        parts: list[str] = ['<style>'
            '.card{border-bottom:1px solid #ddd;padding:4px 0;}'
            '.ts{color:#0277bd;font-weight:bold;}'
            '.k{color:#555;}'
            '.v{color:#111;}'
            '.trade-ours{color:#c2185b;font-weight:bold;}'
            '.trade-bot{color:#555;}'
            '.pos{color:#1565c0;}'
            '</style>']
        for e in self._entries:
            parts.append(self._render_card(e))
        return "\n".join(parts)

    def _render_card(self, e: dict) -> str:
        ts = e["timestamp"]
        pos_s = " ".join(
            f'<span class="k">{p}</span>:<span class="v">{v:+d}</span>'
            for p, v in e.get("position", {}).items()
        )
        own_trades = e.get("own_trades", [])
        market_trades = e.get("market_trades", [])
        trades_lines: list[str] = []
        for t in own_trades:
            sym, px, qty, buyer, seller, _ts = (t + [None] * 6)[:6]
            side = "BUY" if buyer == "SUBMISSION" else ("SELL" if seller == "SUBMISSION" else "?")
            trades_lines.append(
                f'<span class="trade-ours">US {side} {sym} {qty}@{px}</span>'
            )
        for t in market_trades:
            sym, px, qty = (t + [None] * 3)[:3]
            trades_lines.append(
                f'<span class="trade-bot">bot {sym} {qty}@{px}</span>'
            )
        trades_s = "<br>&nbsp;&nbsp;".join(trades_lines) if trades_lines else "—"
        state = e.get("trader_state", {})
        # Trim mid_history arrays to avoid huge output
        state_trim: dict = {}
        for k, v in state.items() if isinstance(state, dict) else []:
            if isinstance(v, dict):
                state_trim[k] = {
                    kk: ("[...]" if kk == "mid_history" else vv)
                    for kk, vv in v.items()
                }
            else:
                state_trim[k] = v
        state_s = json.dumps(state_trim, separators=(",", ": ")) if state_trim else ""
        return (
            f'<div class="card">'
            f'<span class="ts">[{ts}]</span> '
            f'<span class="pos">pos:</span> {pos_s or "—"}'
            f'<br>&nbsp;&nbsp;trades: {trades_s}'
            f'<br>&nbsp;&nbsp;<span class="k">state:</span> <span class="v">{state_s}</span>'
            f'</div>'
        )

    def scroll_to_timestamp(self, ts: int) -> None:
        if not self._timestamps:
            return
        idx = bisect.bisect_left(self._timestamps, ts)
        if idx >= len(self._timestamps):
            idx = len(self._timestamps) - 1
        # Find and scroll to the anchor for this timestamp by searching the text
        cursor = self._text.document().find(f"[{self._timestamps[idx]}]")
        if not cursor.isNull():
            self._text.setTextCursor(cursor)
            self._text.ensureCursorVisible()


def _parse_imc_log(run_data: RunData) -> list[dict]:
    """Return parsed IMC log entries, using RunData's shared cache when present."""
    return run_data.log_entries or parse_imc_log_entries(run_data.run_dir)
