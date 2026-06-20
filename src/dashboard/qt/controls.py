"""Qt dashboard right-sidebar controls (zones 4-7)."""

from __future__ import annotations

import html
import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.dashboard.figures_v2 import NORMALIZE_MODES, PARTICIPATION_TYPES
from src.dashboard.qt.data import RunData, position_limits_from_meta

OWN_FILL_TRADER_TYPES = frozenset({"our_taker", "our_maker"})
_EVENT_INFO = {
    "any": (
        "Event",
        "#455a64",
        "Previous timestamp matching any event type in this panel.",
    ),
    "fill": (
        "Own fill",
        "#1565c0",
        "Our order executed, either as a taker fill or passive maker fill.",
    ),
    "bad_fill": (
        "Bad fill",
        "#c62828",
        "Own fill with negative m5 markout, falling back to m1 when m5 is unavailable.",
    ),
    "limit": (
        "Limit change",
        "#6a1b9a",
        "Position entered or exited the product limit band.",
    ),
    "pnl_drop": (
        "PnL drop",
        "#ef6c00",
        "Product PnL fell versus the previous timestamp.",
    ),
}
_EVENT_PRIORITY = ("bad_fill", "limit", "pnl_drop", "fill")


def _format_markout(value: object) -> str:
    try:
        value_f = float(value)
    except (TypeError, ValueError):
        return "-"
    return "-" if math.isnan(value_f) else f"{value_f:+.2f}"


def _coerce_float(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _bad_fill_markout(row) -> float:
    value = _coerce_float(row.get("markout_5"))
    if math.isnan(value):
        value = _coerce_float(row.get("markout_1"))
    return value


# ---------------------------------------------------------------------------
# InfoPane — zone 4
# ---------------------------------------------------------------------------

class DepthLadderWidget(QWidget):
    """Mini DOM ladder.

    Two display modes:
      * ``default`` — rows map 1:1 to raw book levels (L0 = best, growing away).
      * ``wall_anchor`` — the wall quote per side (best price whose qty >=
        ``min_qty``) is pinned at display L1; any "insider" quotes tighter
        than the wall are placed at L0; quotes at/beyond the wall flow into
        L2/L3. If multiple insiders exist on one side (rare; possible with
        book depth 3 when wall sits at raw idx 2), the tightest is shown at
        L0 and a collapse flag "+N" is appended to the label.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._levels: dict[str, dict[int, tuple[float, int]]] = {"ask": {}, "bid": {}}
        self._mid = float("nan")
        self._wall = float("nan")
        self._mode = "default"
        self._min_qty = 10
        self.setMinimumHeight(220)
        self.setStyleSheet("background: #ffffff;")

    def set_snapshot(
        self,
        levels: dict[str, dict[int, tuple[float, int]]],
        mid: float,
        wall: float,
    ) -> None:
        self._levels = levels
        self._mid = mid
        self._wall = wall
        self.update()

    def set_mode(self, mode: str) -> None:
        if mode not in ("default", "wall_anchor"):
            return
        if mode != self._mode:
            self._mode = mode
            self.update()

    def set_min_qty(self, min_qty: int) -> None:
        n = max(1, int(min_qty))
        if n != self._min_qty:
            self._min_qty = n
            self.update()

    @staticmethod
    def _wall_anchor_remap(
        raw: dict[int, tuple[float, int]],
        side: str,
        min_qty: int,
    ) -> tuple[dict[int, tuple[float, int, str]], int]:
        """Return (display_levels, collapse_count).

        Display keys are 0..3 (same axis as default); values carry a label
        suffix tagging role: "WALL", "IN" (insider), "" (deep).
        """
        if not raw:
            return {}, 0
        items = sorted(raw.items(), key=lambda kv: kv[0])  # by raw level
        # Identify wall: best-priced (closest to mid) heavy quote.
        # With raw levels already sorted best->deep, first qty>=min_qty wins.
        wall_idx = None
        for lvl, (_, vol) in items:
            if int(vol) >= min_qty:
                wall_idx = lvl
                break
        out: dict[int, tuple[float, int, str]] = {}
        collapse = 0
        if wall_idx is None:
            # No heavy quote on this side — fall back to raw mapping, no wall.
            for lvl, (price, vol) in items:
                if lvl in (0, 1, 2, 3):
                    out[lvl] = (price, vol, "")
            return out, 0
        insiders = [(lvl, p, v) for lvl, (p, v) in items if lvl < wall_idx]
        deeper = [(lvl, p, v) for lvl, (p, v) in items if lvl > wall_idx]
        wall_price, wall_vol = raw[wall_idx]
        out[1] = (wall_price, wall_vol, "WALL")
        if insiders:
            # tightest insider = the one with raw idx closest to 0 (i.e. best)
            insiders.sort(key=lambda t: t[0])
            _, p, v = insiders[0]
            out[0] = (p, v, "IN")
            collapse = len(insiders) - 1
        # L2 / L3: fill with deeper quotes.
        for i, (_, p, v) in enumerate(deeper[:2]):
            out[2 + i] = (p, v, "")
        return out, collapse

    @staticmethod
    def _fmt_delta(price: float, ref: float) -> str:
        if math.isnan(ref):
            return "--"
        return f"{price - ref:+.2f}"

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#ffffff"))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        pad = 6
        x0 = pad
        y0 = pad
        w = max(40, self.width() - 2 * pad)
        h = max(80, self.height() - 2 * pad)
        rows = [
            ("ask", 3), ("ask", 2), ("ask", 1), ("ask", 0),
            ("bid", 0), ("bid", 1), ("bid", 2), ("bid", 3),
        ]
        header_h = 22
        body_h = max(40, h - header_h)
        row_h = max(18, body_h // len(rows))

        if not self._levels.get("ask") and not self._levels.get("bid"):
            painter.setPen(QColor("#607d8b"))
            painter.setFont(QFont("Consolas", 9))
            painter.drawText(
                self.rect().adjusted(10, 10, -10, -10),
                Qt.AlignmentFlag.AlignLeft,
                "DOM ladder: hover main plot",
            )
            painter.end()
            return

        # Remap for wall-anchor mode (role strings + collapse counts).
        if self._mode == "wall_anchor":
            display: dict[str, dict[int, tuple[float, int, str]]] = {"ask": {}, "bid": {}}
            collapse: dict[str, int] = {"ask": 0, "bid": 0}
            for side in ("ask", "bid"):
                display[side], collapse[side] = self._wall_anchor_remap(
                    self._levels.get(side, {}), side, self._min_qty,
                )
        else:
            display = {
                side: {lvl: (p, v, "") for lvl, (p, v) in self._levels.get(side, {}).items()}
                for side in ("ask", "bid")
            }
            collapse = {"ask": 0, "bid": 0}

        max_vol = 1
        for side in ("ask", "bid"):
            for _, (_, vol, _r) in display.get(side, {}).items():
                max_vol = max(max_vol, int(vol))

        # Column layout (spreadsheet style).
        col_level = int(w * 0.14)
        col_price = int(w * 0.20)
        col_mid = int(w * 0.18)
        col_wall = int(w * 0.20)
        col_depth = w - (col_level + col_price + col_mid + col_wall)
        cols = [col_level, col_price, col_mid, col_wall, col_depth]
        x_edges = [x0]
        for cw in cols:
            x_edges.append(x_edges[-1] + cw)

        # Header row.
        painter.fillRect(x0, y0, w, header_h, QColor("#eef3f8"))
        painter.setPen(QPen(QColor("#b0bec5"), 1))
        painter.drawRect(x0, y0, w, header_h)
        headers = ["Level", "Price", "Price-Mid", "Price-Wall", "Depth"]
        painter.setPen(QColor("#263238"))
        painter.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        for i, head in enumerate(headers):
            painter.drawText(
                x_edges[i] + 4, y0 + 4,
                cols[i] - 8, header_h - 8,
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                head,
            )

        # Vertical grid lines.
        painter.setPen(QPen(QColor("#cfd8dc"), 1))
        for xe in x_edges:
            painter.drawLine(xe, y0, xe, y0 + header_h + len(rows) * row_h)

        # Center separator between ask/bid halves keeps L0 anchored visually.
        center_y = y0 + header_h + 4 * row_h
        painter.setPen(QPen(QColor("#90a4ae"), 1))
        painter.drawLine(x0, center_y, x0 + w, center_y)

        painter.setFont(QFont("Consolas", 8))

        for i, (side, level) in enumerate(rows):
            y = y0 + header_h + i * row_h
            cell = display.get(side, {}).get(level)

            # Row shading by side.
            if side == "ask":
                row_bg = QColor("#fff6f8")
            else:
                row_bg = QColor("#f4fbf8")
            painter.fillRect(x0, y, w, row_h, row_bg)
            painter.setPen(QPen(QColor("#e0e6ea"), 1))
            painter.drawLine(x0, y + row_h, x0 + w, y + row_h)

            # Level label (may include role + collapse flag).
            base_lbl = f"{side.upper()} L{level}"
            role = cell[2] if cell is not None else ""
            if self._mode == "wall_anchor" and role:
                base_lbl = f"{base_lbl} {role}"
            if self._mode == "wall_anchor" and level == 0 and collapse.get(side, 0) > 0:
                base_lbl = f"{base_lbl}+{collapse[side]}"

            if cell is None:
                painter.setPen(QColor("#78909c"))
                values = [base_lbl, "--", "--", "--", "--"]
                for c in range(5):
                    painter.drawText(
                        x_edges[c] + 4, y + 3,
                        cols[c] - 8, row_h - 6,
                        Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                        values[c],
                    )
                continue

            price, vol, _role = cell
            dm = self._fmt_delta(price, self._mid)
            dw = self._fmt_delta(price, self._wall)
            # Emphasize wall / insider rows with bold + color.
            if self._mode == "wall_anchor" and role == "WALL":
                painter.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
                painter.setPen(QColor("#0d47a1"))
            elif self._mode == "wall_anchor" and role == "IN":
                painter.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
                painter.setPen(QColor("#ad1457"))
            else:
                painter.setFont(QFont("Consolas", 8))
                painter.setPen(QColor("#263238"))
            values = [
                base_lbl,
                f"{price:.2f}",
                dm,
                dw,
            ]
            for c in range(4):
                painter.drawText(
                    x_edges[c] + 4, y + 3,
                    cols[c] - 8, row_h - 6,
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    values[c],
                )
            # Reset font for depth bar rendering.
            painter.setFont(QFont("Consolas", 8))

            # Depth bar in its own cell.
            depth_x = x_edges[4] + 4
            depth_w = cols[4] - 8
            bw = max(2, int((int(vol) / max_vol) * depth_w))
            by = y + 4
            bh = max(8, row_h - 8)
            if side == "ask":
                fill = QColor("#c2185b")
                edge = QColor("#880e4f")
                text_color = QColor("#ffffff")
            else:
                fill = QColor("#00897b")
                edge = QColor("#00695c")
                text_color = QColor("#ffffff")
            painter.fillRect(depth_x, by, bw, bh, fill)
            painter.setPen(QPen(edge, 1))
            painter.drawRect(depth_x, by, bw, bh)
            painter.setPen(text_color)
            painter.drawText(
                depth_x + 4, y + 3,
                max(10, bw - 8), row_h - 6,
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                str(int(vol)),
            )

        painter.end()


class InfoPane(QGroupBox):
    """Live hover info with summary text + DOM ladder snapshot."""

    def __init__(self, run_data: RunData, parent: QWidget | None = None) -> None:
        super().__init__("Info", parent)
        self._run_data = run_data
        self._product = run_data.products[0] if run_data.products else ""
        self._last_ts: int | None = None
        self._log_by_ts = self._build_log_index(run_data.log_entries)
        self._position_limits = position_limits_from_meta(run_data.meta)
        layout = QVBoxLayout(self)

        # DOM mode controls.
        controls_row = QHBoxLayout()
        controls_row.setContentsMargins(0, 0, 0, 0)
        controls_row.setSpacing(6)
        self._wall_chk = QCheckBox("Wall-anchor DOM", self)
        self._wall_chk.setToolTip(
            "Pin wall quote at L1 and insider quotes at L0.\n"
            "Insider = price tighter than wall with qty < min_qty."
        )
        controls_row.addWidget(self._wall_chk)
        controls_row.addWidget(QLabel("min_qty:", self))
        self._min_qty_spin = QSpinBox(self)
        self._min_qty_spin.setRange(1, 999)
        self._min_qty_spin.setValue(10)
        self._min_qty_spin.setMaximumWidth(60)
        controls_row.addWidget(self._min_qty_spin)
        controls_row.addStretch(1)
        layout.addLayout(controls_row)

        self._dom = DepthLadderWidget(self)
        layout.addWidget(self._dom, stretch=3)

        self._wall_chk.toggled.connect(
            lambda on: self._dom.set_mode("wall_anchor" if on else "default")
        )
        self._min_qty_spin.valueChanged.connect(self._dom.set_min_qty)

        self._text = QTextEdit(self)
        self._text.setReadOnly(True)
        self._text.setStyleSheet("font-family: Consolas, monospace; font-size: 10pt;")
        layout.addWidget(self._text, stretch=2)
        self.update_for_timestamp(None)

    def set_product(self, product: str) -> None:
        if product == self._product:
            return
        self._product = product
        self.update_for_timestamp(self._last_ts)

    def _dom_snapshot(
        self, ts: int | None,
    ) -> tuple[dict[str, dict[int, tuple[float, int]]], float, float]:
        levels: dict[str, dict[int, tuple[float, int]]] = {"ask": {}, "bid": {}}
        if ts is None or not self._product:
            return levels, float("nan"), float("nan")

        ob = self._run_data.orderbook_df
        if not ob.empty:
            sub = ob[
                (ob["timestamp"] == ts)
                & (ob["product"] == self._product)
                & (ob["level"].isin([0, 1, 2, 3]))
            ]
            for _, r in sub.iterrows():
                side = str(r["side"])
                lvl = int(r["level"])
                levels[side][lvl] = (float(r["price"]), int(r["volume"]))

        mid = float("nan")
        wall = float("nan")
        ev = self._run_data.events_df
        if not ev.empty:
            er = ev[(ev["timestamp"] == ts) & (ev["product"] == self._product)]
            if not er.empty:
                rr = er.iloc[0]
                mid = float(rr.get("mid_price", float("nan")))
                wall = float(rr.get("wall_mid", float("nan")))
        return levels, mid, wall

    @staticmethod
    def _build_log_index(entries: list[dict]) -> dict[int, list[dict]]:
        out: dict[int, list[dict]] = {}
        for entry in entries:
            try:
                ts = int(entry.get("timestamp"))
            except (TypeError, ValueError):
                continue
            out.setdefault(ts, []).append(entry)
        return out

    def _log_entry_for(self, ts: int) -> dict:
        entries = self._log_by_ts.get(int(ts), [])
        if not entries:
            return {}
        return max(
            entries,
            key=lambda e: (
                bool(e.get("submitted_orders")),
                bool(e.get("position")),
                bool(e.get("trader_state")),
            ),
        )

    def _event_row(self, ts: int, product: str):
        ev = self._run_data.events_df
        if ev.empty:
            return None
        rows = ev[(ev["timestamp"] == ts) & (ev["product"] == product)]
        return None if rows.empty else rows.iloc[0]

    def _previous_event_row(self, ts: int, product: str):
        ev = self._run_data.events_df
        if ev.empty:
            return None
        sub = ev[(ev["product"] == product) & (ev["timestamp"] < ts)].sort_values("timestamp")
        return None if sub.empty else sub.iloc[-1]

    def _orders_for_timestamp(self, ts: int, product: str) -> list[list]:
        entry = self._log_entry_for(ts)
        orders = entry.get("submitted_orders", [])
        if not isinstance(orders, list):
            return []
        return [
            order for order in orders
            if isinstance(order, list) and len(order) >= 3 and str(order[0]) == product
        ]

    def _event_badges(self, ts: int, product: str) -> str:
        badges: list[str] = []
        current = self._event_row(ts, product)
        previous = self._previous_event_row(ts, product)
        own = self._own_fills_at(ts, product)
        if not own.empty:
            badges.append("own fill")
            if (own.apply(_bad_fill_markout, axis=1) < 0).any():
                badges.append("bad markout")
        if current is not None and previous is not None:
            limit = self._position_limits.get(product)
            if limit is not None:
                prev_at = abs(int(previous["position"])) >= limit
                curr_at = abs(int(current["position"])) >= limit
                if prev_at != curr_at:
                    badges.append("limit entry" if curr_at else "limit exit")
            pnl_delta = float(current["pnl"]) - float(previous["pnl"])
            if pnl_delta < 0:
                badges.append("PnL down")
        if self._orders_for_timestamp(ts, product):
            badges.append("orders sent")
        if not badges:
            badges.append("context")
        return " · ".join(
            f'<span style="background:#eef3f8;border:1px solid #cfd8dc;'
            f'padding:1px 4px;">{html.escape(b)}</span>'
            for b in badges
        )

    def _position_summary(self, ts: int, product: str) -> str:
        current = self._event_row(ts, product)
        if current is None:
            return "position unavailable"
        previous = self._previous_event_row(ts, product)
        pos = int(current["position"])
        pnl = float(current["pnl"])
        if previous is None:
            return f"pos {pos:+d} · pnl {pnl:+.2f}"
        prev_pos = int(previous["position"])
        prev_pnl = float(previous["pnl"])
        return (
            f"pos {prev_pos:+d} → {pos:+d} "
            f"(Δ{pos - prev_pos:+d}) · pnl {pnl:+.2f} "
            f"(Δ{pnl - prev_pnl:+.2f})"
        )

    def _book_summary(
        self,
        levels: dict[str, dict[int, tuple[float, int]]],
        mid: float,
        wall: float,
    ) -> str:
        bid = levels.get("bid", {}).get(0)
        ask = levels.get("ask", {}).get(0)
        bid_s = f"{bid[0]:.0f}×{bid[1]}" if bid else "-"
        ask_s = f"{ask[0]:.0f}×{ask[1]}" if ask else "-"
        spread_s = "-"
        if bid and ask:
            spread_s = f"{ask[0] - bid[0]:.0f}"
        mid_s = f"{mid:.2f}" if not math.isnan(mid) else "-"
        wall_s = f"{wall:.2f}" if not math.isnan(wall) else "-"
        return f"bid {bid_s} · ask {ask_s} · spread {spread_s} · mid {mid_s} · wall {wall_s}"

    def _orders_summary(self, orders: list[list]) -> str:
        if not orders:
            return "—"
        parts: list[str] = []
        net = 0
        for order in orders[:8]:
            _, price, qty = order[:3]
            try:
                qty_i = int(qty)
                price_i = int(price)
            except (TypeError, ValueError):
                continue
            net += qty_i
            side = "BUY" if qty_i > 0 else "SELL"
            parts.append(f"{side} {abs(qty_i)}@{price_i}")
        if len(orders) > 8:
            parts.append(f"+{len(orders) - 8} more")
        return f"net {net:+d} · " + " · ".join(parts)

    def _own_fills_at(self, ts: int, product: str):
        trades = self._run_data.trades_df
        if trades.empty:
            return trades
        return trades[
            (trades["timestamp"] == ts)
            & (trades["symbol"] == product)
            & (trades["trader_type"].isin(OWN_FILL_TRADER_TYPES))
        ]

    def _fills_summary(self, own, wall: float) -> str:
        if own.empty:
            return "—"
        lines: list[str] = []
        for _, tr in own.head(8).iterrows():
            side = str(tr.get("side", ""))
            price = float(tr.get("price", 0.0))
            edge_s = "-"
            if not math.isnan(wall):
                edge = wall - price if side == "BUY" else price - wall
                edge_s = f"{edge:+.2f}"
            lines.append(
                f"{html.escape(side)} {int(tr['quantity'])}@{price:.0f} "
                f"{html.escape(str(tr['trader_type']))} · wall_edge={edge_s} · "
                f"m1={_format_markout(tr.get('markout_1'))} "
                f"m5={_format_markout(tr.get('markout_5'))} "
                f"m10={_format_markout(tr.get('markout_10'))}"
            )
        if len(own) > 8:
            lines.append(f"+{len(own) - 8} more fills")
        return "<br>".join(lines)

    def update_for_timestamp(self, ts: int | None) -> None:
        self._last_ts = ts
        levels, mid, wall = self._dom_snapshot(ts)
        self._dom.set_snapshot(levels, mid, wall)
        if ts is None:
            self._text.setHtml("<i>Hover the main plot to see live info.</i>")
            return
        ev = self._run_data.events_df
        rows = ev[ev["timestamp"] == ts] if not ev.empty else ev
        meta = self._run_data.meta
        orders = self._orders_for_timestamp(ts, self._product)
        own = self._own_fills_at(ts, self._product)
        lines = [
            f"<b>TIMESTAMP</b> {ts}",
            f"<b>strategy</b> {meta.get('strategy_name', '?')}",
            f"<b>R/D</b> R{meta.get('round','?')}D{meta.get('day','?')}",
            f"<b>focus product</b> {self._product or '-'}",
            f"<br><b>event card</b> {self._event_badges(ts, self._product)}",
            f"<b>position</b> {self._position_summary(ts, self._product)}",
            f"<b>orders submitted</b> {self._orders_summary(orders)}",
            f"<b>book</b> {self._book_summary(levels, mid, wall)}",
            f"<b>fills vs wall/markout</b><br>{self._fills_summary(own, wall)}",
        ]
        if not rows.empty:
            lines.append("<br><b>all products at timestamp</b>")
            for _, r in rows.iterrows():
                wallv = r.get("wall_mid")
                wall_s = f"{wallv:.2f}" if wallv is not None and wallv == wallv else "-"
                lines.append(
                    f"<b>{r['product']}</b> pos={int(r['position'])} "
                    f"pnl={r['pnl']:+.2f} mid={r['mid_price']:.2f} wall={wall_s}"
                )
        self._text.setHtml("<br>".join(lines))


# ---------------------------------------------------------------------------
# LogControls — zone 5
# ---------------------------------------------------------------------------

class LogControls(QGroupBox):
    """Product + normalize-by dropdowns."""

    product_changed = Signal(str)
    normalize_changed = Signal(str)

    def __init__(self, run_data: RunData, parent: QWidget | None = None) -> None:
        super().__init__("Plot controls", parent)
        form = QFormLayout(self)
        form.setContentsMargins(6, 6, 6, 6)
        form.setVerticalSpacing(4)
        form.setHorizontalSpacing(8)
        self._product = QComboBox(self)
        self._product.addItems(run_data.products or ["(no products)"])
        self._product.currentTextChanged.connect(self.product_changed)
        form.addRow("Product:", self._product)
        self._normalize = QComboBox(self)
        self._normalize.addItems(NORMALIZE_MODES)
        self._normalize.currentTextChanged.connect(self.normalize_changed)
        form.addRow("Normalize by:", self._normalize)
        self.setMaximumHeight(96)


# ---------------------------------------------------------------------------
# EventNavigator — jump to high-signal timestamps
# ---------------------------------------------------------------------------

class EventNavigator(QGroupBox):
    """Buttons for jumping to strategy-debug events in the current product."""

    jump_requested = Signal(int)
    event_highlight_requested = Signal(int, str, str)  # timestamp, label, color

    def __init__(self, run_data: RunData, parent: QWidget | None = None) -> None:
        super().__init__("Event jumps", parent)
        self._run_data = run_data
        self._product = run_data.products[0] if run_data.products else ""
        self._current_ts = self._first_timestamp()
        self._position_limits = position_limits_from_meta(run_data.meta)
        self._last_jump_text = ""

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        row1 = QHBoxLayout()
        row1.setSpacing(4)
        self._prev_btn = QPushButton("Prev event", self)
        self._fill_btn = QPushButton("Next fill", self)
        self._bad_fill_btn = QPushButton("Next bad", self)
        row1.addWidget(self._prev_btn)
        row1.addWidget(self._fill_btn)
        row1.addWidget(self._bad_fill_btn)
        layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(4)
        self._limit_btn = QPushButton("Limit change", self)
        self._pnl_drop_btn = QPushButton("PnL drop", self)
        row2.addWidget(self._limit_btn)
        row2.addWidget(self._pnl_drop_btn)
        layout.addLayout(row2)

        self._legend = QLabel(
            "Fill=own execution · Bad=negative markout · "
            "Limit=cap entry/exit · PnL=down tick",
            self,
        )
        self._legend.setStyleSheet("color: #555; font-size: 8pt;")
        self._legend.setWordWrap(True)
        layout.addWidget(self._legend)

        self._status = QLabel("", self)
        self._status.setStyleSheet("color: #666; font-size: 9pt;")
        self._status.setWordWrap(True)
        layout.addWidget(self._status)

        self._prev_btn.setToolTip(_EVENT_INFO["any"][2])
        self._fill_btn.setToolTip(_EVENT_INFO["fill"][2])
        self._bad_fill_btn.setToolTip(_EVENT_INFO["bad_fill"][2])
        self._limit_btn.setToolTip(_EVENT_INFO["limit"][2])
        self._pnl_drop_btn.setToolTip(_EVENT_INFO["pnl_drop"][2])

        self._prev_btn.clicked.connect(lambda: self._jump("any", direction=-1))
        self._fill_btn.clicked.connect(lambda: self._jump("fill", direction=1))
        self._bad_fill_btn.clicked.connect(lambda: self._jump("bad_fill", direction=1))
        self._limit_btn.clicked.connect(lambda: self._jump("limit", direction=1))
        self._pnl_drop_btn.clicked.connect(lambda: self._jump("pnl_drop", direction=1))
        self._refresh_status()

    def set_product(self, product: str) -> None:
        if product == self._product:
            return
        self._product = product
        self._last_jump_text = ""
        self._refresh_status()

    def set_current_timestamp(self, ts: int) -> None:
        self._current_ts = int(ts)
        self._refresh_status()

    def _first_timestamp(self) -> int:
        ev = self._run_data.events_df
        if ev.empty or "timestamp" not in ev.columns:
            return 0
        return int(ev["timestamp"].min())

    def _jump(self, kind: str, *, direction: int) -> None:
        timestamps = self._timestamps_for(kind)
        if not timestamps:
            label = _EVENT_INFO.get(kind, ("event", "#455a64", ""))[0].lower()
            self._last_jump_text = f"No {label} events for {self._product or '-'}"
            self._refresh_status()
            return

        if direction < 0:
            candidates = [ts for ts in timestamps if ts < self._current_ts]
            target = candidates[-1] if candidates else timestamps[-1]
        else:
            candidates = [ts for ts in timestamps if ts > self._current_ts]
            target = candidates[0] if candidates else timestamps[0]

        self._current_ts = int(target)
        label, color = self._label_for_target(kind, self._current_ts)
        self._last_jump_text = f"{label} at t={self._current_ts}"
        self.jump_requested.emit(self._current_ts)
        self.event_highlight_requested.emit(self._current_ts, label, color)
        self._refresh_status()

    def _label_for_target(self, requested_kind: str, target: int) -> tuple[str, str]:
        if requested_kind != "any":
            label, color, _ = _EVENT_INFO[requested_kind]
            return label, color
        kinds = [
            kind for kind in _EVENT_PRIORITY
            if target in set(self._timestamps_for(kind))
        ]
        if not kinds:
            return _EVENT_INFO["any"][0], _EVENT_INFO["any"][1]
        label = " + ".join(_EVENT_INFO[kind][0] for kind in kinds)
        return label, _EVENT_INFO[kinds[0]][1]

    def _timestamps_for(self, kind: str) -> list[int]:
        if kind == "any":
            all_ts = set()
            for sub_kind in ("fill", "bad_fill", "limit", "pnl_drop"):
                all_ts.update(self._timestamps_for(sub_kind))
            return sorted(all_ts)

        if kind in {"fill", "bad_fill"}:
            trades = self._run_data.trades_df
            if trades.empty:
                return []
            own = trades[
                (trades["symbol"] == self._product)
                & (trades["trader_type"].isin(OWN_FILL_TRADER_TYPES))
            ]
            if kind == "bad_fill":
                markout = None
                if "markout_5" in own.columns:
                    markout = own["markout_5"]
                if "markout_1" in own.columns:
                    markout = (
                        own["markout_1"]
                        if markout is None
                        else markout.fillna(own["markout_1"])
                    )
                if markout is None:
                    return []
                own = own[markout < 0]
            return sorted(int(ts) for ts in own["timestamp"].dropna().unique())

        ev = self._run_data.events_df
        if ev.empty or "timestamp" not in ev.columns or "product" not in ev.columns:
            return []
        sub = ev[ev["product"] == self._product].sort_values("timestamp")
        if sub.empty:
            return []

        if kind == "limit":
            if "position" not in sub.columns:
                return []
            limit = self._position_limits.get(self._product)
            if limit is None:
                return []
            at_limit = sub["position"].abs() >= limit
            transitions = at_limit.ne(at_limit.shift(fill_value=False))
            hits = sub[transitions & (at_limit | at_limit.shift(fill_value=False))]
            return sorted(int(ts) for ts in hits["timestamp"].dropna().unique())

        if kind == "pnl_drop":
            if "pnl" not in sub.columns:
                return []
            deltas = sub["pnl"].diff()
            drops = sub[deltas < 0]
            return sorted(int(ts) for ts in drops["timestamp"].dropna().unique())

        return []

    def _refresh_status(self) -> None:
        counts = {
            "fills": len(self._timestamps_for("fill")),
            "bad": len(self._timestamps_for("bad_fill")),
            "limit": len(self._timestamps_for("limit")),
            "drops": len(self._timestamps_for("pnl_drop")),
        }
        self._status.setText(
            f"t={self._current_ts}\n"
            f"Own fills {counts['fills']} · bad {counts['bad']} · "
            f"limit changes {counts['limit']} · PnL drops {counts['drops']}"
            + (f"\nLast jump: {self._last_jump_text}" if self._last_jump_text else "")
        )


# ---------------------------------------------------------------------------
# FillInspector — ranked own fills with click-to-jump
# ---------------------------------------------------------------------------

class FillInspector(QGroupBox):
    """Own-fill table sorted by markout, with click-to-jump navigation."""

    jump_requested = Signal(int)

    _COLUMNS = ["t", "m5", "m1", "m10", "side", "qty", "price", "type"]

    def __init__(self, run_data: RunData, parent: QWidget | None = None) -> None:
        super().__init__("Fill inspector", parent)
        self._run_data = run_data
        self._product = run_data.products[0] if run_data.products else ""
        self._current_ts: int | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        controls = QHBoxLayout()
        controls.setSpacing(4)
        self._bad_only = QCheckBox("Bad only", self)
        self._bad_only.setToolTip("Show fills whose m5 markout is negative, falling back to m1.")
        self._sort = QComboBox(self)
        self._sort.addItems(["worst m5", "worst m1", "time"])
        self._worst_btn = QPushButton("Worst", self)
        controls.addWidget(self._bad_only)
        controls.addWidget(self._sort, stretch=1)
        controls.addWidget(self._worst_btn)
        layout.addLayout(controls)

        self._table = QTableWidget(self)
        self._table.setColumnCount(len(self._COLUMNS))
        self._table.setHorizontalHeaderLabels(self._COLUMNS)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.verticalHeader().hide()
        self._table.setAlternatingRowColors(True)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(7, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self._table, stretch=1)

        self._status = QLabel("", self)
        self._status.setStyleSheet("color: #666; font-size: 9pt;")
        self._status.setWordWrap(True)
        layout.addWidget(self._status)

        self._bad_only.toggled.connect(self._refresh)
        self._sort.currentTextChanged.connect(self._refresh)
        self._worst_btn.clicked.connect(self.jump_to_worst)
        self._table.cellClicked.connect(self._emit_row_jump)
        self._refresh()

    def set_product(self, product: str) -> None:
        if product == self._product:
            return
        self._product = product
        self._refresh()

    def set_current_timestamp(self, ts: int) -> None:
        self._current_ts = int(ts)
        self._select_timestamp(self._current_ts)

    def jump_to_worst(self) -> None:
        rows = self._own_fills(sort_override="worst m5")
        if rows.empty:
            return
        self.jump_requested.emit(int(rows.iloc[0]["timestamp"]))

    def _own_fills(self, sort_override: str | None = None):
        trades = self._run_data.trades_df
        if trades.empty:
            return trades
        required = {"symbol", "trader_type", "timestamp"}
        if not required.issubset(trades.columns):
            return trades.iloc[0:0]
        own = trades[
            (trades["symbol"] == self._product)
            & (trades["trader_type"].isin(OWN_FILL_TRADER_TYPES))
        ].copy()
        if own.empty:
            return own

        own["_bad_markout"] = own.apply(_bad_fill_markout, axis=1)
        if self._bad_only.isChecked():
            own = own[own["_bad_markout"] < 0]

        sort_mode = sort_override or self._sort.currentText()
        if sort_mode == "worst m1" and "markout_1" in own.columns:
            own = own.assign(_sort=own["markout_1"]).sort_values(
                ["_sort", "timestamp"], na_position="last",
            )
        elif sort_mode == "time":
            own = own.sort_values("timestamp")
        else:
            own = own.sort_values(["_bad_markout", "timestamp"], na_position="last")
        return own

    def _refresh(self) -> None:
        rows = self._own_fills()
        self._table.setRowCount(len(rows))
        for table_row, (_, fill) in enumerate(rows.iterrows()):
            values = [
                str(int(fill["timestamp"])),
                _format_markout(fill.get("markout_5")),
                _format_markout(fill.get("markout_1")),
                _format_markout(fill.get("markout_10")),
                str(fill.get("side", "")),
                str(int(fill.get("quantity", 0))),
                f"{float(fill.get('price', 0.0)):.0f}",
                str(fill.get("trader_type", "")),
            ]
            markout = _bad_fill_markout(fill)
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, int(fill["timestamp"]))
                if not math.isnan(markout) and markout < 0:
                    item.setForeground(QColor("#c62828"))
                self._table.setItem(table_row, col, item)

        total = self._own_fill_count()
        visible = self._table.rowCount()
        self._status.setText(
            f"{self._product or '-'} · showing {visible} of {total} own fills"
        )
        if self._current_ts is not None:
            self._select_timestamp(self._current_ts)

    def _own_fill_count(self) -> int:
        trades = self._run_data.trades_df
        required = {"symbol", "trader_type"}
        if trades.empty or not required.issubset(trades.columns):
            return 0
        mask = (
            (trades["symbol"] == self._product)
            & (trades["trader_type"].isin(OWN_FILL_TRADER_TYPES))
        )
        return int(mask.sum())

    def _emit_row_jump(self, row: int, _column: int) -> None:
        item = self._table.item(row, 0)
        if item is None:
            return
        ts = item.data(Qt.ItemDataRole.UserRole)
        if ts is None:
            return
        self.jump_requested.emit(int(ts))

    def _select_timestamp(self, ts: int) -> None:
        for row in range(self._table.rowCount()):
            item = self._table.item(row, 0)
            if item is not None and int(item.data(Qt.ItemDataRole.UserRole)) == int(ts):
                self._table.selectRow(row)
                self._table.scrollToItem(item)
                return
        self._table.clearSelection()
        self._table.setCurrentCell(-1, -1)


# ---------------------------------------------------------------------------
# TraderGrid — zone 6 (participation taxonomy)
# ---------------------------------------------------------------------------

_PARTICIPATION_LABEL = {
    "our_taker": "our_taker (amber ▲▼)",
    "our_maker": "our_maker (hollow ○)",
    "bot_bot_buy":  "bot ↔ bot agg buy (□ red edge)",
    "bot_bot_sell": "bot ↔ bot agg sell (□ green edge)",
    "raw_bot_buy":  "raw bot agg buy (▲ blue)",
    "raw_bot_sell": "raw bot agg sell (▼ red)",
}


class LevelFilter(QGroupBox):
    """Per-side + per-level visibility toggles for orderbook step-lines."""

    visibility_changed = Signal(frozenset, frozenset)  # (sides, levels)

    def __init__(self, max_level: int = 4, parent: QWidget | None = None) -> None:
        super().__init__("Orderbook visibility", parent)
        self._side_boxes: dict[str, QCheckBox] = {}
        self._level_boxes: dict[int, QCheckBox] = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        side_row = QHBoxLayout()
        side_row.setSpacing(8)
        for side_name, label in (("bid", "Bids"), ("ask", "Asks")):
            cb = QCheckBox(label, self)
            cb.setChecked(True)
            cb.toggled.connect(self._emit)
            side_row.addWidget(cb)
            self._side_boxes[side_name] = cb
        side_row.addStretch(1)
        layout.addLayout(side_row)

        levels_row = QHBoxLayout()
        levels_row.setSpacing(8)
        for lvl in range(max_level):
            cb = QCheckBox(f"L{lvl}", self)
            cb.setChecked(True)
            cb.toggled.connect(self._emit)
            levels_row.addWidget(cb)
            self._level_boxes[lvl] = cb
        levels_row.addStretch(1)
        layout.addLayout(levels_row)

    def _emit(self) -> None:
        sides = frozenset(
            s for s, cb in self._side_boxes.items() if cb.isChecked()
        )
        levels = frozenset(
            lv for lv, cb in self._level_boxes.items() if cb.isChecked()
        )
        self.visibility_changed.emit(sides, levels)


class TraderGrid(QGroupBox):
    """3-way participation filter + qty range.

    Per the 2026-04-20 spec (D7 revisited):
      our_taker — we aggressed (triangle up for BUY / down for SELL)
      our_maker — bot took our resting order (hollow circle)
      bot_bot   — neither party is us (filled circle, no edge)

    Self-cross (our maker + our taker) is impossible per engine
    semantics, so the 3 options above are exhaustive.
    """

    filter_changed = Signal(frozenset)
    qty_range_changed = Signal(int, int)

    def __init__(self, run_data: RunData, parent: QWidget | None = None) -> None:
        super().__init__("Participation filter", parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        self._checkboxes: dict[str, QCheckBox] = {}
        for ptype in PARTICIPATION_TYPES:
            cb = QCheckBox(_PARTICIPATION_LABEL[ptype], self)
            cb.setChecked(True)
            cb.toggled.connect(self._emit_filter)
            layout.addWidget(cb)
            self._checkboxes[ptype] = cb

        # Trade count summary (per type)
        if not run_data.trades_df.empty:
            counts = run_data.trades_df["trader_type"].value_counts()
        else:
            counts = {}
        summary = QLabel(
            "Counts — " + ", ".join(
                f"{t}={counts.get(t, 0)}" for t in PARTICIPATION_TYPES
            ),
            self,
        )
        summary.setStyleSheet("color: #666; font-size: 9pt;")
        summary.setWordWrap(True)
        layout.addWidget(summary)

        # Qty range
        qty_row = QHBoxLayout()
        qty_row.addWidget(QLabel("Qty min:", self))
        self._qty_min = QSpinBox(self)
        self._qty_min.setRange(0, 1000)
        self._qty_min.setValue(0)
        self._qty_min.valueChanged.connect(self._emit_qty_range)
        qty_row.addWidget(self._qty_min)
        qty_row.addSpacing(8)
        qty_row.addWidget(QLabel("Qty max:", self))
        self._qty_max = QSpinBox(self)
        self._qty_max.setRange(0, 1000)
        self._qty_max.setValue(1000)
        self._qty_max.valueChanged.connect(self._emit_qty_range)
        qty_row.addWidget(self._qty_max)
        qty_row.addStretch(1)
        layout.addLayout(qty_row)

    def _emit_filter(self) -> None:
        enabled = frozenset(
            t for t, cb in self._checkboxes.items() if cb.isChecked()
        )
        self.filter_changed.emit(enabled)

    def _emit_qty_range(self) -> None:
        self.qty_range_changed.emit(self._qty_min.value(), self._qty_max.value())

    def current_filter(self) -> frozenset[str]:
        return frozenset(
            t for t, cb in self._checkboxes.items() if cb.isChecked()
        )


# ---------------------------------------------------------------------------
# ThresholdSliders — zone 7 (real sliders)
# ---------------------------------------------------------------------------

class ThresholdSliders(QGroupBox):
    """Performance + label thresholds.

    - Min label qty: only trades with quantity >= this value get a text
      label next to their marker. Below this threshold the marker is
      still drawn; just no number printed.
    - (Orderbook downsampling is auto via pyqtgraph `setDownsampling(auto=True)` —
      no manual tier needed for our ~10k-tick runs.)
    """

    min_label_qty_changed = Signal(int)

    def __init__(self, run_data: RunData, parent: QWidget | None = None) -> None:
        super().__init__("Thresholds", parent)
        layout = QVBoxLayout(self)

        self._label_qty_slider = QSlider(Qt.Orientation.Horizontal, self)
        self._label_qty_slider.setRange(0, 100)
        self._label_qty_slider.setValue(10)
        self._label_qty_slider.valueChanged.connect(self._on_label_qty_changed)

        self._label_qty_display = QLabel("Min label qty: 10", self)
        layout.addWidget(self._label_qty_display)
        layout.addWidget(self._label_qty_slider)

        note = QLabel(
            "Trades ≥ this value get a printed quantity label.\n"
            "Orderbook downsampling is automatic (pyqtgraph peak-preserving).",
            self,
        )
        note.setStyleSheet("color: #666; font-size: 9pt;")
        note.setWordWrap(True)
        layout.addWidget(note)

    def _on_label_qty_changed(self, v: int) -> None:
        self._label_qty_display.setText(f"Min label qty: {v}")
        self.min_label_qty_changed.emit(v)
