"""White theme constants matching the existing Frankfurt-style dashboard."""

from __future__ import annotations

import pyqtgraph as pg


def apply_white_theme(plot: pg.PlotWidget, *, title: str, left_label: str) -> None:
    """Shared white-background theme for all options panels."""
    plot.setBackground("w")
    plot.getAxis("bottom").setTextPen("#111111")
    plot.getAxis("left").setTextPen("#111111")
    plot.getAxis("bottom").setPen("#888888")
    plot.getAxis("left").setPen("#888888")
    plot.getAxis("left").enableAutoSIPrefix(False)
    plot.setTitle(title, color="#111111", size="10pt")
    plot.setLabel("bottom", "timestamp", color="#111111")
    plot.setLabel("left", left_label, color="#111111")
    plot.showGrid(x=True, y=True, alpha=0.2)


# Regime colour constants
REGIME_STABLE = "#43a047"       # green
REGIME_BROKEN = "#e53935"       # red
REGIME_TRANSITION = "#fdd835"   # yellow
REGIME_UNKNOWN = "#9e9e9e"      # grey

# Residual sign colours
OVERPRICED_RGB = (229, 57, 53)
UNDERPRICED_RGB = (67, 160, 71)
NEUTRAL_RGB = (158, 158, 158)

# Depth → scatter point size mapping
MIN_POINT_SIZE = 6.0
MAX_POINT_SIZE = 18.0
