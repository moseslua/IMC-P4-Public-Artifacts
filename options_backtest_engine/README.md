# Options Backtest Engine

This folder is a curated view of the Round 3/Round 4 options research harness.

Primary implementation:

- `../src/options/`
- `../src/analyzer/options_pricer.py`
- `../src/analyzer/r3/`
- `../src/dashboard/options_app.py`
- `../src/dashboard/qt/options/`

Included mirror:

- `src_options/` - direct copy of `src/options/`
- `tests_options/` - direct copy of `tests/options/`

Use the importable package paths for execution:

```bash
pytest tests/options -q
python -m src.options.historical_backtester --data-dir ROUND_3 --strategy intrinsic-link
```
