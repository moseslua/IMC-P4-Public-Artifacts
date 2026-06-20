"""Pytest import path guard for the public artifact package."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent)
if sys.path[0] != ROOT:
    try:
        sys.path.remove(ROOT)
    except ValueError:
        pass
    sys.path.insert(0, ROOT)
