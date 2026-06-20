"""No-arbitrage and parity scanner for normalized option chains."""

from __future__ import annotations

import pandas as pd

from src.options.schema import ArbViolation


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
    # fallback to first underlying_mid observed for this timestamp
    try:
        spot = chain_df.loc[chain_df["timestamp"] == ts, "underlying_mid"].iat[0]
    except (IndexError, KeyError):
        return float("nan")
    return float(spot)


def _check_intrinsic_floor(
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    S: float,
    tol: float,
) -> list[ArbViolation]:
    violations: list[ArbViolation] = []
    for _, row in calls.iterrows():
        K = int(row["strike"])
        mid = float(row["mid"])
        intrinsic = max(S - K, 0.0)
        if mid < intrinsic - tol:
            violations.append(
                ArbViolation(
                    timestamp=int(row["timestamp"]),
                    violation_type="intrinsic_floor",
                    strikes=[K],
                    sides=["C"],
                    description=f"C at strike {K} mid {mid:.2f} below intrinsic {intrinsic:.2f}",
                    metrics={
                        "mid": mid,
                        "intrinsic": intrinsic,
                        "diff": intrinsic - mid,
                    },
                )
            )
    for _, row in puts.iterrows():
        K = int(row["strike"])
        mid = float(row["mid"])
        intrinsic = max(K - S, 0.0)
        if mid < intrinsic - tol:
            violations.append(
                ArbViolation(
                    timestamp=int(row["timestamp"]),
                    violation_type="intrinsic_floor",
                    strikes=[K],
                    sides=["P"],
                    description=f"P at strike {K} mid {mid:.2f} below intrinsic {intrinsic:.2f}",
                    metrics={
                        "mid": mid,
                        "intrinsic": intrinsic,
                        "diff": intrinsic - mid,
                    },
                )
            )
    return violations


def _check_put_call_parity(
    paired: pd.DataFrame,
    F: float,
    threshold: float,
) -> list[ArbViolation]:
    violations: list[ArbViolation] = []
    for _, row in paired.iterrows():
        K = int(row["strike"])
        C = float(row["mid_call"])
        P = float(row["mid_put"])
        diff = abs(C - P - (F - K))
        if diff > threshold:
            violations.append(
                ArbViolation(
                    timestamp=int(row["timestamp"]),
                    violation_type="put_call_parity",
                    strikes=[K],
                    sides=["C", "P"],
                    description=(
                        f"Put-call parity violation at strike {K}: "
                        f"|{C:.2f} - {P:.2f} - ({F:.2f} - {K})| = {diff:.2f}"
                    ),
                    metrics={
                        "call_mid": C,
                        "put_mid": P,
                        "forward": F,
                        "diff": diff,
                    },
                )
            )
    return violations


def _check_call_spread_cap(
    calls: pd.DataFrame,
    tol: float,
) -> list[ArbViolation]:
    violations: list[ArbViolation] = []
    if len(calls) < 2:
        return violations

    sorted_calls = calls.sort_values("strike")
    strikes = sorted_calls["strike"].astype(int).tolist()
    mids = sorted_calls["mid"].astype(float).tolist()
    ts = int(sorted_calls.iloc[0]["timestamp"])

    for i in range(len(strikes) - 1):
        K1, K2 = strikes[i], strikes[i + 1]
        C1, C2 = mids[i], mids[i + 1]
        width = K2 - K1
        spread = C1 - C2
        if spread > width + tol:
            violations.append(
                ArbViolation(
                    timestamp=ts,
                    violation_type="call_spread_cap",
                    strikes=[K1, K2],
                    sides=["C", "C"],
                    description=(
                        f"Call spread {K1}/{K2} worth {spread:.2f} > width {width:.2f}"
                    ),
                    metrics={
                        "call_low": C1,
                        "call_high": C2,
                        "spread": spread,
                        "width": width,
                        "excess": spread - width,
                    },
                )
            )
    return violations


def _check_butterfly_negativity(
    calls: pd.DataFrame,
    tol: float,
) -> list[ArbViolation]:
    violations: list[ArbViolation] = []
    if len(calls) < 3:
        return violations

    sorted_calls = calls.sort_values("strike")
    call_map = {
        int(row["strike"]): float(row["mid"])
        for _, row in sorted_calls.iterrows()
    }
    strike_list = sorted(call_map.keys())
    ts = int(sorted_calls.iloc[0]["timestamp"])

    n = len(strike_list)
    for i in range(n - 2):
        K1, K2, K3 = strike_list[i], strike_list[i + 1], strike_list[i + 2]
        if K2 - K1 == K3 - K2:
            C1 = call_map[K1]
            C2 = call_map[K2]
            C3 = call_map[K3]
            value = C1 - 2.0 * C2 + C3
            if value < -tol:
                violations.append(
                    ArbViolation(
                        timestamp=ts,
                        violation_type="butterfly_negativity",
                        strikes=[K1, K2, K3],
                        sides=["C", "C", "C"],
                        description=(
                            f"Butterfly {K1}/{K2}/{K3} value {value:.2f} < 0"
                        ),
                        metrics={
                            "call_k1": C1,
                            "call_k2": C2,
                            "call_k3": C3,
                            "value": value,
                        },
                    )
                )
    return violations


def _check_box_spread(
    paired: pd.DataFrame,
    threshold: float,
) -> list[ArbViolation]:
    violations: list[ArbViolation] = []
    if len(paired) < 2:
        return violations

    syn_map = {
        int(row["strike"]): float(row["mid_call"]) - float(row["mid_put"])
        for _, row in paired.iterrows()
    }
    strike_list = sorted(syn_map.keys())
    ts = int(paired.iloc[0]["timestamp"])

    for i in range(len(strike_list)):
        for j in range(i + 1, len(strike_list)):
            K1, K2 = strike_list[i], strike_list[j]
            syn1 = syn_map[K1]
            syn2 = syn_map[K2]
            expected = K2 - K1
            diff = abs((syn1 - syn2) - expected)
            if diff > threshold:
                violations.append(
                    ArbViolation(
                        timestamp=ts,
                        violation_type="box_spread",
                        strikes=[K1, K2],
                        sides=["C", "P", "C", "P"],
                        description=(
                            f"Box spread {K1}/{K2} dislocation {diff:.2f}"
                        ),
                        metrics={
                            "syn_low": syn1,
                            "syn_high": syn2,
                            "expected": expected,
                            "diff": diff,
                        },
                    )
                )
    return violations


def scan_arbitrage(
    chain_df: pd.DataFrame,
    forward_df: pd.DataFrame | None = None,
    tol: float = 1.0,
    parity_threshold: float = 2.0,
    box_threshold: float = 2.0,
) -> list[ArbViolation]:
    """Scan a normalized option chain for no-arbitrage and parity violations.

    Parameters
    ----------
    chain_df:
        Normalized option chain DataFrame (see ``OPTION_CHAIN_SCHEMA``).
    forward_df:
        Optional DataFrame from ``extract_forward`` with columns
        ``timestamp``, ``forward_price``, etc.
    tol:
        Tolerance for intrinsic-floor, call-spread-cap and butterfly-negativity
        checks.
    parity_threshold:
        Tolerance for put-call parity deviations.
    box_threshold:
        Tolerance for box-spread deviations.

    Returns
    -------
    list[ArbViolation]
        Sorted by timestamp, violation_type for determinism.
    """
    if chain_df.empty:
        return []

    violations: list[ArbViolation] = []

    for ts, grp in chain_df.groupby("timestamp"):
        calls = grp[grp["side"] == "C"]
        puts = grp[grp["side"] == "P"]

        # Spot proxy (always available in normalized chain)
        S = _get_forward_or_spot(ts, None, chain_df)

        # 1. Intrinsic floor
        violations.extend(_check_intrinsic_floor(calls, puts, S, tol))

        # Pair calls and puts for parity / box checks
        paired = calls[["strike", "mid", "timestamp"]].merge(
            puts[["strike", "mid"]],
            on="strike",
            suffixes=("_call", "_put"),
            how="inner",
        )

        if not paired.empty:
            F = _get_forward_or_spot(ts, forward_df, chain_df)

            if pd.notna(F):
                # 2. Put-call parity
                violations.extend(
                    _check_put_call_parity(paired, F, parity_threshold)
                )

            # 5. Box spread
            violations.extend(_check_box_spread(paired, box_threshold))

        # 3. Call spread cap
        if not calls.empty:
            violations.extend(_check_call_spread_cap(calls, tol))

        # 4. Butterfly negativity
        if not calls.empty:
            violations.extend(_check_butterfly_negativity(calls, tol))

    # deterministic ordering
    violations.sort(key=lambda v: (v.timestamp, v.violation_type))
    return violations
