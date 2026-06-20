"""Makes `python -m src.dashboard.qt <run_dir>` work."""

from src.dashboard.qt.app import main
import sys

if __name__ == "__main__":
    sys.exit(main())
