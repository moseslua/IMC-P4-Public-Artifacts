"""Stable color/symbol mapping per detector class for atlas consistency."""

from __future__ import annotations


# Plotly-native palette; chosen to be distinct even with many classes stacked.
CLASS_COLORS: dict[str, str] = {
    "daily_extreme_buy":    "#2CA02C",  # green
    "daily_extreme_sell":   "#D62728",  # red
    "near_extreme_buy":     "#98DF8A",  # pale green
    "near_extreme_sell":    "#FF9896",  # pale red
    "size_quantile_top":    "#9467BD",  # purple
    "level_sweep":          "#FF7F0E",  # orange
    "inside_posting":       "#1F77B4",  # blue
    "narrowing_burst":      "#17BECF",  # teal
    "quiet_to_jump":        "#BCBD22",  # olive
    "volume_cluster":       "#8C564B",  # brown
    "anchor_contact":       "#7F7F7F",  # gray
    "signed_ofi_z":         "#E377C2",  # pink
    "reversal_signature":   "#AEC7E8",  # light-blue
}


CLASS_SYMBOLS: dict[str, str] = {
    "daily_extreme_buy":    "triangle-up",
    "daily_extreme_sell":   "triangle-down",
    "near_extreme_buy":     "triangle-up-open",
    "near_extreme_sell":    "triangle-down-open",
    "size_quantile_top":    "circle",
    "level_sweep":          "diamond",
    "inside_posting":       "square",
    "narrowing_burst":      "cross",
    "quiet_to_jump":        "star",
    "volume_cluster":       "hexagon",
    "anchor_contact":       "x",
    "signed_ofi_z":         "diamond-open",
    "reversal_signature":   "circle-open",
}


def color(cls: str) -> str:
    return CLASS_COLORS.get(cls, "#000000")


def symbol(cls: str) -> str:
    return CLASS_SYMBOLS.get(cls, "circle")
