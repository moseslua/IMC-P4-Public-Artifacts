"""Concatenate two visualizer log files into one combined log with a
continuous timestamp axis, so both can be inspected side-by-side in the
visualizer (e.g. local backtest vs portal preview).

Handles the two viz log flavours found in this repo:

1. `portal_log_to_viz.py` output — flat key-value pairs:
       "sandboxLog": "...",
       "lambdaLog": "...",

2. `write_imc_log()` output — JSON blocks:
       {
         "sandboxLog": "",
         "lambdaLog": "...",
         "timestamp": N
       }

Both carry the inner `lambdaLog` string which contains the actual
per-tick state; timestamp is encoded as the first element of that
nested array (state[0]).

This script:
- Reads both files
- Extracts the first file's max inner-lambdaLog timestamp
- Rebases the second file's inner lambdaLog timestamps AND activity-log
  timestamp column by that offset
- Emits a single combined file in the block format

Usage:
    python scripts/concat_viz_logs.py FILE_A FILE_B -o OUT
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


SECTION_HEADERS = ("Sandbox logs:", "Activities log:", "Trade History:")


def split_sections(text: str) -> dict[str, str]:
    """Return dict[section_header, body_text_between_headers]."""
    # Find every header position.
    positions: list[tuple[int, str]] = []
    for header in SECTION_HEADERS:
        idx = text.find(header)
        if idx >= 0:
            positions.append((idx, header))
    positions.sort()

    out: dict[str, str] = {}
    for i, (pos, header) in enumerate(positions):
        start = pos + len(header)
        end = positions[i + 1][0] if i + 1 < len(positions) else len(text)
        out[header] = text[start:end].strip("\n")
    return out


def parse_sandbox_section(body: str) -> list[dict]:
    """Parse a Sandbox logs body into a list of per-tick dicts
    {sandboxLog, lambdaLog, timestamp}.

    Handles both the JSON-blocks and the flat key-value formats.
    """
    stripped = body.lstrip()
    if stripped.startswith("{"):
        # JSON blocks — split at top-level `}\n{` or similar.
        return _parse_blocks(stripped)
    else:
        return _parse_flat_pairs(body)


def _parse_blocks(body: str) -> list[dict]:
    """Parse the block format: a sequence of top-level JSON objects
    separated by whitespace."""
    decoder = json.JSONDecoder()
    out: list[dict] = []
    pos = 0
    n = len(body)
    while pos < n:
        # Skip whitespace
        while pos < n and body[pos] in " \n\r\t":
            pos += 1
        if pos >= n:
            break
        obj, next_pos = decoder.raw_decode(body, pos)
        out.append(obj)
        pos = next_pos
    return out


def _parse_flat_pairs(body: str) -> list[dict]:
    """Parse the flat format: alternating `"sandboxLog": "...",` and
    `"lambdaLog": "...",` lines. Pair them up into entries."""
    out: list[dict] = []
    current: dict = {}
    # Regex: find "key": "value-string"
    # The value is JSON-escaped so it may contain \" but not an unescaped ".
    pattern = re.compile(r'"(sandboxLog|lambdaLog)":\s*(".*?")(?=,\s*$|,\s*\n|\s*$)', re.DOTALL)
    # Simpler: iterate line by line — value is on one line in our format.
    for line in body.splitlines():
        m = re.match(r'\s*"(sandboxLog|lambdaLog)":\s*(".*")(?:,?\s*)$', line)
        if not m:
            continue
        key = m.group(1)
        raw = m.group(2)
        # raw is a JSON string literal — decode it
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            continue
        current[key] = value
        if key == "lambdaLog":
            # Extract timestamp from the first element of the nested array
            try:
                inner = json.loads(value)
                ts = inner[0][0]
                current["timestamp"] = ts
            except Exception:
                current["timestamp"] = 0
            out.append(current)
            current = {}
    return out


def extract_max_timestamp(entries: list[dict]) -> int:
    return max((e.get("timestamp", 0) for e in entries), default=0)


def rebase_entry(entry: dict, shift: int) -> dict:
    """Return a new entry with the inner lambdaLog timestamp + outer
    timestamp shifted by `shift`."""
    new = dict(entry)
    lamb = new.get("lambdaLog", "")
    if lamb:
        try:
            inner = json.loads(lamb)
            # inner = [state, orders, conversions, trader_data, logs]
            # state = [timestamp, trader_data, listings, order_depths, own_trades, market_trades, position, observations]
            inner[0][0] = int(inner[0][0]) + shift
            # Rebase any per-trade timestamps in own_trades and market_trades
            # own_trades = state[4], market_trades = state[5]
            # Each trade is [symbol, price, quantity, buyer, seller, timestamp]
            for trades in (inner[0][4], inner[0][5]):
                if isinstance(trades, list):
                    for t in trades:
                        if isinstance(t, list) and len(t) >= 6:
                            t[5] = int(t[5]) + shift
            new["lambdaLog"] = json.dumps(inner, separators=(",", ":"))
        except Exception:
            pass
    new["timestamp"] = int(new.get("timestamp", 0)) + shift
    return new


def rebase_activities(body: str, shift: int) -> str:
    """Rebase column 1 (timestamp) in every data row."""
    lines = body.splitlines()
    if not lines:
        return body
    out_lines = [lines[0]]  # header
    for line in lines[1:]:
        if not line.strip():
            out_lines.append(line)
            continue
        parts = line.split(";")
        if len(parts) < 2:
            out_lines.append(line)
            continue
        try:
            parts[1] = str(int(parts[1]) + shift)
        except ValueError:
            pass
        out_lines.append(";".join(parts))
    return "\n".join(out_lines)


def rebase_trade_history(body: str, shift: int) -> str:
    """Rebase the timestamp field in each trade object in the JSON array."""
    try:
        arr = json.loads(body)
    except Exception:
        return body
    for trade in arr:
        if isinstance(trade, dict) and "timestamp" in trade:
            trade["timestamp"] = int(trade["timestamp"]) + shift
    return json.dumps(arr, indent=2)


def write_block_format(entries: list[dict]) -> str:
    """Emit sandbox entries as JSON blocks, one per tick."""
    out = []
    for e in entries:
        obj = {
            "sandboxLog": e.get("sandboxLog", ""),
            "lambdaLog": e.get("lambdaLog", ""),
            "timestamp": int(e.get("timestamp", 0)),
        }
        out.append(json.dumps(obj, indent=2))
    return "\n".join(out)


def concat(a_path: Path, b_path: Path, out_path: Path, gap: int = 100) -> None:
    text_a = a_path.read_text()
    text_b = b_path.read_text()

    sections_a = split_sections(text_a)
    sections_b = split_sections(text_b)

    entries_a = parse_sandbox_section(sections_a.get("Sandbox logs:", ""))
    entries_b = parse_sandbox_section(sections_b.get("Sandbox logs:", ""))

    max_a = extract_max_timestamp(entries_a)
    # Round shift UP to next 100,000 so visualizer shows a clean gap
    # between the two runs in the timeline.
    shift = ((max_a // 100_000) + 1) * 100_000 + gap

    print(f"  FILE A: {len(entries_a):,} sandbox ticks, max ts = {max_a:,}")
    print(f"  FILE B: {len(entries_b):,} sandbox ticks")
    print(f"  Rebasing B by +{shift:,}")

    rebased_b = [rebase_entry(e, shift) for e in entries_b]
    combined_sandbox = entries_a + rebased_b

    # Activities: concatenate, rebasing B's timestamp column
    act_a = sections_a.get("Activities log:", "")
    act_b_raw = sections_b.get("Activities log:", "")
    act_b_rebased = rebase_activities(act_b_raw, shift)

    # Skip header of B when concatenating (A already has one)
    act_a_lines = act_a.splitlines()
    act_b_lines = act_b_rebased.splitlines()
    if act_b_lines and act_b_lines[0].startswith("day"):
        act_b_body = "\n".join(act_b_lines[1:])
    else:
        act_b_body = "\n".join(act_b_lines)
    combined_activities = act_a.rstrip("\n") + "\n" + act_b_body.rstrip("\n")

    # Trade history: merge JSON arrays if either present
    th_a = sections_a.get("Trade History:", "")
    th_b_raw = sections_b.get("Trade History:", "")
    trade_list_a = json.loads(th_a) if th_a.strip() else []
    trade_list_b = json.loads(th_b_raw) if th_b_raw.strip() else []
    for t in trade_list_b:
        if isinstance(t, dict) and "timestamp" in t:
            t["timestamp"] = int(t["timestamp"]) + shift
    combined_trade_history = json.dumps(trade_list_a + trade_list_b, indent=2)

    parts = [
        "Sandbox logs:",
        write_block_format(combined_sandbox),
        "",
        "Activities log:",
        combined_activities,
        "",
        "Trade History:",
        combined_trade_history,
        "",
    ]
    out_path.write_text("\n".join(parts))
    print(f"wrote {out_path} ({out_path.stat().st_size:,} bytes)")
    print(f"  combined ticks: {len(combined_sandbox):,}")
    print(f"  section A spans: 0 .. {max_a:,}")
    print(f"  section B spans: {shift:,} .. {shift + extract_max_timestamp(entries_b):,}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file_a", type=Path, help="First viz log (timestamps unchanged)")
    p.add_argument("file_b", type=Path, help="Second viz log (timestamps rebased to append)")
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--gap", type=int, default=100,
                   help="Minimum gap (in ts units) between the two sections")
    args = p.parse_args()

    concat(args.file_a, args.file_b, args.output, gap=args.gap)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
