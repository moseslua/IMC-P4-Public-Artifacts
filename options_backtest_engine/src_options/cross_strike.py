"""Cross-strike spread explorer for normalized option chains."""

from __future__ import annotations

import pandas as pd


def _get_forward_or_spot(
    ts: int,
    forward_df: pd.DataFrame | None,
    chain_df: pd.DataFrame,
) -> float:
    """Return forward price for *ts* if available, else spot proxy."""
    if forward_df is not None and not forward_df.empty:
        fwd_row = forward_df[forward_df["timestamp"] == ts]
        if not fwd_row.empty:
            fp = fwd_row["forward_price"].iloc[0]
            if pd.notna(fp):
                return float(fp)
    try:
        spot = chain_df.loc[chain_df["timestamp"] == ts, "underlying_mid"].iat[0]
    except (IndexError, KeyError):
        return float("nan")
    return float(spot)


def _headroom(
    legs: list[dict],
    position_limit: int,
    strike_map: dict[tuple[int, str], pd.Series],
) -> int:
    """Minimum headroom across legs given position limit and book depth."""
    rooms: list[int] = []
    for leg in legs:
        key = (int(leg["strike"]), str(leg["side"]))
        row = strike_map.get(key)
        if row is None:
            return 0
        depth = int(row["depth_ask"]) if leg["action"] == "buy" else int(row["depth_bid"])
        rooms.append(min(depth, position_limit))
    return min(rooms) if rooms else 0


def _spread_cost(legs: list[dict], strike_map: dict[tuple[int, str], pd.Series]) -> float:
    """Sum of quoted spreads across legs."""
    cost = 0.0
    for leg in legs:
        key = (int(leg["strike"]), str(leg["side"]))
        row = strike_map.get(key)
        if row is not None:
            cost += float(row["spread"])
    return cost


def _build_strike_map(df: pd.DataFrame) -> dict[tuple[int, str], pd.Series]:
    """Map (strike, side) -> row Series for quick look-ups."""
    out: dict[tuple[int, str], pd.Series] = {}
    for _, row in df.iterrows():
        out[(int(row["strike"]), str(row["side"]))] = row
    return out


def explore_cross_strike_spreads(
    chain_df: pd.DataFrame,
    forward_df: pd.DataFrame | None = None,
    position_limit: int = 80,
    min_edge_ratio: float = 0.5,
) -> pd.DataFrame:
    """
    Enumerate and rank cross-strike relative-value trades.

    Returns DataFrame with columns:
    trade_type, strikes, sides, legs, theoretical_edge, width, edge_ratio, headroom
    """
    if chain_df.empty:
        return pd.DataFrame(
            columns=[
                "trade_type",
                "strikes",
                "sides",
                "legs",
                "theoretical_edge",
                "width",
                "edge_ratio",
                "headroom",
            ]
        )

    records: list[dict] = []

    for ts, grp in chain_df.groupby("timestamp"):
        calls = grp[grp["side"] == "C"]
        puts = grp[grp["side"] == "P"]
        strike_map = _build_strike_map(grp)
        F = _get_forward_or_spot(ts, forward_df, chain_df)

        # Pair calls and puts once for parity / synthetic / box / risk-reversal use
        paired = pd.DataFrame()
        if not calls.empty and not puts.empty:
            paired = calls[["strike", "mid", "timestamp"]].merge(
                puts[["strike", "mid"]],
                on="strike",
                suffixes=("_call", "_put"),
                how="inner",
            )

        # ------------------------------------------------------------------
        # 1. Vertical spreads (call spreads, put spreads)
        # ------------------------------------------------------------------
        for side, df_side in [("C", calls), ("P", puts)]:
            if len(df_side) < 2:
                continue
            sorted_df = df_side.sort_values("strike")
            strikes = sorted_df["strike"].astype(int).tolist()
            mids = sorted_df["mid"].astype(float).tolist()
            for i in range(len(strikes) - 1):
                K1, K2 = strikes[i], strikes[i + 1]
                M1, M2 = mids[i], mids[i + 1]
                width = K2 - K1
                if width <= 0:
                    continue
                if side == "C":
                    # buy call K1, sell call K2
                    mid_spread = M1 - M2
                    legs = [
                        {"strike": K1, "side": "C", "action": "buy"},
                        {"strike": K2, "side": "C", "action": "sell"},
                    ]
                else:
                    # buy put K2, sell put K1
                    mid_spread = M2 - M1
                    legs = [
                        {"strike": K2, "side": "P", "action": "buy"},
                        {"strike": K1, "side": "P", "action": "sell"},
                    ]
                edge = abs(mid_spread - width)
                edge_ratio = edge / width
                sc = _spread_cost(legs, strike_map)
                hr = _headroom(legs, position_limit, strike_map)
                if edge > sc * 2 and hr > 0 and edge_ratio >= min_edge_ratio:
                    records.append(
                        {
                            "trade_type": f"{side.lower()}_spread",
                            "strikes": [K1, K2],
                            "sides": [side, side],
                            "legs": legs,
                            "theoretical_edge": edge,
                            "width": width,
                            "edge_ratio": edge_ratio,
                            "headroom": hr,
                        }
                    )

        # ------------------------------------------------------------------
        # 2. Synthetic forwards (long call + short put at same strike)
        # ------------------------------------------------------------------
        if not paired.empty and pd.notna(F):
            for _, row in paired.iterrows():
                K = int(row["strike"])
                C = float(row["mid_call"])
                P = float(row["mid_put"])
                syn_price = C - P + K
                edge = abs(syn_price - F)
                width = 1.0
                edge_ratio = edge / width
                legs = [
                    {"strike": K, "side": "C", "action": "buy"},
                    {"strike": K, "side": "P", "action": "sell"},
                ]
                sc = _spread_cost(legs, strike_map)
                hr = _headroom(legs, position_limit, strike_map)
                if edge > sc * 2 and hr > 0 and edge_ratio >= min_edge_ratio:
                    records.append(
                        {
                            "trade_type": "synthetic_forward",
                            "strikes": [K],
                            "sides": ["C", "P"],
                            "legs": legs,
                            "theoretical_edge": edge,
                            "width": width,
                            "edge_ratio": edge_ratio,
                            "headroom": hr,
                        }
                    )

        # ------------------------------------------------------------------
        # 3. Risk reversals (parity residual at each paired strike)
        # ------------------------------------------------------------------
        if not paired.empty and pd.notna(F):
            for _, row in paired.iterrows():
                K = int(row["strike"])
                C = float(row["mid_call"])
                P = float(row["mid_put"])
                edge = abs(C - P - (F - K))
                width = 1.0
                edge_ratio = edge / width
                legs = [
                    {"strike": K, "side": "C", "action": "buy"},
                    {"strike": K, "side": "P", "action": "sell"},
                ]
                sc = _spread_cost(legs, strike_map)
                hr = _headroom(legs, position_limit, strike_map)
                if edge > sc * 2 and hr > 0 and edge_ratio >= min_edge_ratio:
                    records.append(
                        {
                            "trade_type": "risk_reversal",
                            "strikes": [K],
                            "sides": ["C", "P"],
                            "legs": legs,
                            "theoretical_edge": edge,
                            "width": width,
                            "edge_ratio": edge_ratio,
                            "headroom": hr,
                        }
                    )

        # ------------------------------------------------------------------
        # 4. Box spreads
        # ------------------------------------------------------------------
        if not paired.empty:
            syn_map = {
                int(row["strike"]): float(row["mid_call"]) - float(row["mid_put"])
                for _, row in paired.iterrows()
            }
            strike_list = sorted(syn_map.keys())
            n = len(strike_list)
            for i in range(n):
                for j in range(i + 1, n):
                    K1, K2 = strike_list[i], strike_list[j]
                    syn1 = syn_map[K1]
                    syn2 = syn_map[K2]
                    expected = K2 - K1
                    edge = abs((syn1 - syn2) - expected)
                    width = float(expected)
                    if width <= 0:
                        continue
                    edge_ratio = edge / width
                    legs = [
                        {"strike": K1, "side": "C", "action": "buy"},
                        {"strike": K1, "side": "P", "action": "sell"},
                        {"strike": K2, "side": "C", "action": "sell"},
                        {"strike": K2, "side": "P", "action": "buy"},
                    ]
                    sc = _spread_cost(legs, strike_map)
                    hr = _headroom(legs, position_limit, strike_map)
                    if edge > sc * 2 and hr > 0 and edge_ratio >= min_edge_ratio:
                        records.append(
                            {
                                "trade_type": "box_spread",
                                "strikes": [K1, K2],
                                "sides": ["C", "P", "C", "P"],
                                "legs": legs,
                                "theoretical_edge": edge,
                                "width": width,
                                "edge_ratio": edge_ratio,
                                "headroom": hr,
                            }
                        )

    out = pd.DataFrame(
        records,
        columns=[
            "trade_type",
            "strikes",
            "sides",
            "legs",
            "theoretical_edge",
            "width",
            "edge_ratio",
            "headroom",
        ],
    )
    if not out.empty:
        out = out.sort_values("edge_ratio", ascending=False).reset_index(drop=True)
    return out
