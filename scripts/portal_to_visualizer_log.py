"""Compatibility wrapper for `scripts/portal_log_to_viz.py`.

This legacy entrypoint is retained temporarily so older notes and habits keep
working, but `scripts/portal_log_to_viz.py` is the canonical converter.

Usage:
    python scripts/portal_to_visualizer_log.py --in performance/135706.zip --out performance/135706_viz.log
    python scripts/portal_to_visualizer_log.py --in /path/to/135706.log --out /path/to/out.log
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.portal_log_to_viz import convert


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", required=True,
                        help="Path to portal zip/json/log file.")
    parser.add_argument("--out", dest="out_path", required=True,
                        help="Destination .log file for jmerle visualizer.")
    args = parser.parse_args()

    out_path = convert(Path(args.in_path), Path(args.out_path))
    print("Deprecated: use `python scripts/portal_log_to_viz.py ...`.")
    print(f"wrote {out_path}  ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
