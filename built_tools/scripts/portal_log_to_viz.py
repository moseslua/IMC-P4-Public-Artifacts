"""Convert a portal submission log into the text format expected by jmerle's
visualizer (`suite viz`).

The visualizer's parser (`vendor/visualizer/src/utils/algorithm.tsx`) expects:

    Sandbox logs:
      "sandboxLog": "<escaped string>",
      "lambdaLog": "<escaped string>",
      "sandboxLog": "...",
      "lambdaLog": "...",
      ...

    Activities log:
    day;timestamp;product;bid_price_1;...;profit_and_loss
    0;0;ASH_COATED_OSMIUM;...
    ...

The portal download (`.log`) is a JSON envelope:

    {
      "submissionId": "...",
      "activitiesLog": "<CSV as single string>",
      "logs": [{"sandboxLog": "...", "lambdaLog": "..."}, ...],
      "tradeHistory": [...]
    }

This script accepts `.log`, `.json`, or a `.zip` containing one of them and
emits the two sections in the order the parser expects.

Usage:
    python scripts/portal_log_to_viz.py backtests/portal/round-2/282720/282720.log
    python scripts/portal_log_to_viz.py backtests/portal/round-2/282720/282720.json -o out.log
    python scripts/portal_log_to_viz.py performance/282720.zip -o out.log
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path


def _load_portal_json(in_path: Path) -> dict[str, object]:
    """Accept either a `.log`/`.json` file or a `.zip` containing one."""
    if in_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(in_path) as archive:
            members = archive.namelist()
            target = next((name for name in members if name.endswith(".log")), None)
            if target is None:
                target = next((name for name in members if name.endswith(".json")), None)
            if target is None:
                raise ValueError(f"no .log or .json member found in {in_path}")
            with archive.open(target) as f:
                return json.load(f)
    return json.loads(in_path.read_text())


def convert(in_path: Path, out_path: Path | None) -> Path:
    data = _load_portal_json(in_path)

    if not isinstance(data, dict):
        raise ValueError(f"{in_path} is not a JSON object — can't convert")
    logs = data.get("logs") or []
    activities = data.get("activitiesLog") or ""
    if not logs:
        raise ValueError("no `logs` entries in this file; nothing to convert")

    if out_path is None:
        out_path = in_path.with_suffix(".viz.log")

    with open(out_path, "w") as f:
        f.write("Sandbox logs:\n")
        for entry in logs:
            sandbox = entry.get("sandboxLog") or ""
            lamb = entry.get("lambdaLog") or ""
            # json.dumps handles all escaping.
            f.write(f'  "sandboxLog": {json.dumps(sandbox)},\n')
            f.write(f'  "lambdaLog": {json.dumps(lamb)},\n')
        f.write("\n")
        f.write("Activities log:\n")
        f.write(activities)
        if not activities.endswith("\n"):
            f.write("\n")

    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Portal `.log`, `.json`, or `.zip`")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="Output path (default: <input>.viz.log)")
    args = parser.parse_args()

    out = convert(args.input, args.output)
    print(f"wrote {out}  ({out.stat().st_size:,} bytes)")
    print()
    print("Load into the visualizer:")
    print(f"  1. suite viz")
    print(f"  2. drag {out} into the browser tab")
    return 0


if __name__ == "__main__":
    sys.exit(main())
