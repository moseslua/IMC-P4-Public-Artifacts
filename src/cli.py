"""CLI entry point for the Prosperity research suite.

Usage:
    suite run <strategy> <round> <day> [--viewer {jmerle,dash,qt,options-qt,options-dash,none}] ...
    suite viz [run_dir]                  # launch jmerle visualizer
    suite dashboard <run_dir>            # launch in-house Dash dashboard
    suite qt [run_dir]                   # launch Qt dashboard
    suite options-build <run_dir>        # build options artifacts
    suite options-backtest               # backtest rules on R3 historical options data
    suite options-qt <run_dir>           # launch options Qt dashboard
    suite options-dashboard <run_dir>    # launch options Dash report
    suite list
    suite explore <round> <day>
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Path to the vendored jmerle visualizer, relative to the repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_VIS_DIR = _REPO_ROOT / "vendor" / "visualizer"
_VIS_DIST = _VIS_DIR / "dist"


def _is_wsl() -> bool:
    """True when running under WSL — Python's webbrowser can't reach a GUI."""
    if os.environ.get("WSL_DISTRO_NAME"):
        return True
    try:
        with open("/proc/version") as f:
            return "microsoft" in f.read().lower()
    except OSError:
        return False


def _open_url(url: str) -> None:
    """Best-effort open a URL in the user's browser.

    On WSL, Python's `webbrowser` module falls through to `xdg-open`/`gio open`,
    which fail with "Operation not supported" when there's no Linux desktop.
    We route through `wslview` (from wslu) or `cmd.exe /c start` instead.
    On a real Linux desktop, fall back to the stdlib behavior.

    Never raises — the caller's server is still running and the user can
    always copy the printed URL manually.
    """
    if _is_wsl():
        # wslview is purpose-built for launching Windows apps from WSL.
        if shutil.which("wslview"):
            try:
                subprocess.run(
                    ["wslview", url],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return
            except Exception:
                pass
        # Fallback: cmd.exe's start command. The empty "" is a window title
        # placeholder — without it, `start` would interpret the URL as one.
        if shutil.which("cmd.exe"):
            try:
                subprocess.run(
                    ["cmd.exe", "/c", "start", "", url],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return
            except Exception:
                pass
        # Last resort on WSL: the user must click the printed URL themselves.
        return

    # Non-WSL: defer to Python's webbrowser module.
    try:
        webbrowser.open(url)
    except Exception:
        pass


def _import_trader(strategy_path: str):
    """Dynamically import a Trader class from a strategy file.

    Args:
        strategy_path: Path to a .py file containing a Trader class.

    Returns:
        An instance of the Trader class.

    Raises:
        SystemExit: On import failure with a clear error message.
    """
    path = Path(strategy_path).resolve()
    if not path.exists():
        print(f"Error: strategy file not found: {strategy_path}", file=sys.stderr)
        sys.exit(1)
    if not path.suffix == ".py":
        print(f"Error: strategy file must be a .py file: {strategy_path}", file=sys.stderr)
        sys.exit(1)

    spec = importlib.util.spec_from_file_location("strategy_module", path)
    if spec is None or spec.loader is None:
        print(f"Error: could not load module from {strategy_path}", file=sys.stderr)
        sys.exit(1)

    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as e:
        print(f"Error: failed to import {strategy_path}: {e}", file=sys.stderr)
        sys.exit(1)

    if not hasattr(module, "Trader"):
        print(f"Error: no Trader class found in {strategy_path}", file=sys.stderr)
        sys.exit(1)

    return module.Trader()


def _find_open_port(start: int = 8050, end: int = 8060) -> int:
    """Find the first open localhost port in the given range."""
    for port in range(start, end + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"No open port found in range {start}-{end}")


def _resolve_data_dir(round_num: int, explicit_data_dir: str | None) -> str:
    """Resolve a sensible data directory for the requested round.

    Preference order: explicit flag, repo-local `data/raw/round-<N>`, then
    `tutorial-data` when present. Fails clearly when none exist in this checkout.
    """
    if explicit_data_dir:
        return explicit_data_dir
    per_round_dir = _REPO_ROOT / "data" / "raw" / f"round-{round_num}"
    if per_round_dir.is_dir():
        return str(per_round_dir)
    tutorial_dir = _REPO_ROOT / "tutorial-data"
    if round_num == 0 and tutorial_dir.is_dir():
        return str(tutorial_dir)
    raise FileNotFoundError(
        f"No default data directory available for round {round_num}. Pass --data-dir explicitly."
    )


def cmd_run(args: argparse.Namespace) -> None:
    """Execute a backtest run."""
    from src.backtester.engine import BacktestEngine
    from src.backtester.event_log import RUN_ARTIFACT_SCHEMA_VERSION, BacktestConfig
    from src.persistence import save_run

    trader = _import_trader(args.strategy)
    strategy_name = Path(args.strategy).stem
    _validate_options_run_args(args)

    try:
        data_dir = _resolve_data_dir(args.round, args.data_dir)
        options_position_limits = _options_position_limits_for_run(data_dir, args)
        config = BacktestConfig(
            fill_model=args.fill_model,
            data_dir=data_dir,
            position_limits=options_position_limits,
            capture_detail=(
                True if args.capture_detail is None else args.capture_detail
            ),
        )
        print(
            f"Running {strategy_name} on round {args.round} day {args.day} "
            f"(fill: {args.fill_model})..."
        )
        engine = BacktestEngine(config)
        event_log = engine.run(trader, args.round, args.day)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    if not event_log.events:
        print("Warning: no events generated (check data files)", file=sys.stderr)
        return

    # Summary
    last = event_log.events[-1]
    total_pnl = sum(last.pnl.values())
    total_fills = sum(len(ev.fills) for ev in event_log.events)
    errors = sum(1 for ev in event_log.events if ev.errors)

    print(f"  Timesteps: {len(event_log.events)}")
    print(f"  Fills:     {total_fills}")
    print(f"  Total PnL: {total_pnl:+.2f}")
    if errors:
        print(f"  Errors:    {errors} timesteps had strategy errors")
    for product, pnl in sorted(last.pnl.items()):
        print(f"    {product}: {pnl:+.2f}")

    # Persist
    try:
        run_dir = save_run(
            event_log,
            strategy_path=args.strategy,
            strategy_name=strategy_name,
            round_num=args.round,
            day=args.day,
            config={
                "fill_model": config.fill_model,
                "data_dir": config.data_dir,
                "position_limits": options_position_limits,
            },
            capture_detail=config.capture_detail,
            orderbook_levels=config.orderbook_levels,
        )
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"\nResults saved to: {run_dir}")
    print(f"  Artifact schema: v{RUN_ARTIFACT_SCHEMA_VERSION}")

    options_result = None
    if _options_requested(args):
        options_result = _build_options_artifacts_for_args(run_dir, args)
        print(f"  Options rows: {options_result.rows}")

    # Auto-launch viewer
    viewer = getattr(args, "viewer", "jmerle")
    if viewer == "none":
        return
    if viewer == "dash":
        cmd_dashboard_from_dir(str(run_dir))
        return
    if viewer == "qt":
        cmd_qt_from_dir(str(run_dir))
        return
    if viewer == "options-qt":
        _launch_options_qt_from_dir(run_dir)
        return
    if viewer == "options-dash":
        _launch_options_dash_from_dir(run_dir)
        return
    # Default: jmerle. Fall back silently to "none" if the bundle isn't built.
    log_path = run_dir / "backtest.log"
    if not _visualizer_available():
        _print_bootstrap_hint()
        if log_path.exists():
            print(f"\nBacktest log ready for manual upload: {log_path}")
        return
    _launch_visualizer(log_path if log_path.exists() else None)


def cmd_dashboard(args: argparse.Namespace) -> None:
    """Launch dashboard for a past run."""
    cmd_dashboard_from_dir(args.run_dir)


def cmd_dashboard_from_dir(run_dir: str) -> None:
    """Launch the Dash app for a given run directory."""
    from src.dashboard.app import create_app

    run_path = Path(run_dir)
    if not run_path.is_dir() or not (run_path / "meta.json").exists():
        print(f"Error: invalid run directory: {run_dir}", file=sys.stderr)
        print("  Expected a directory containing meta.json", file=sys.stderr)
        sys.exit(1)

    port = _find_open_port()
    app = create_app(run_dir)
    url = f"http://127.0.0.1:{port}"
    print(f"\nDashboard running at {url} — Ctrl+C to stop")
    _open_url(url)
    app.run(host="127.0.0.1", port=port, debug=False)


def _latest_run_dir() -> Path | None:
    from src.persistence import list_runs

    runs = list_runs()
    if not runs:
        return None
    return Path(runs[0]["dir"])


def cmd_qt(args: argparse.Namespace) -> None:
    """Launch the Qt dashboard for a past run."""
    run_dir = args.run_dir
    if run_dir is None:
        latest = _latest_run_dir()
        if latest is None:
            print("Error: no runs found in backtests/local/", file=sys.stderr)
            sys.exit(1)
        run_dir = str(latest)
    cmd_qt_from_dir(run_dir)


def cmd_qt_from_dir(run_dir: str) -> None:
    """Launch the native Qt dashboard for a given run directory."""
    run_path = Path(run_dir)
    if not run_path.is_dir() or not (run_path / "meta.json").exists():
        print(f"Error: invalid run directory: {run_dir}", file=sys.stderr)
        print("  Expected a directory containing meta.json", file=sys.stderr)
        sys.exit(1)

    try:
        from src.dashboard.qt.app import main as qt_main
    except ModuleNotFoundError as e:
        print(f"Error: Qt dashboard dependency missing: {e}", file=sys.stderr)
        sys.exit(1)

    sys.exit(qt_main([str(run_path)]))


def cmd_options_build(args: argparse.Namespace) -> None:
    """Build options analytics artifacts for a detailed run directory."""
    run_path = Path(args.run_dir)
    if not run_path.is_dir():
        print(f"Error: invalid run directory: {args.run_dir}", file=sys.stderr)
        sys.exit(1)

    try:
        result = _build_options_artifacts_for_args(run_path, args)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Options artifacts built in: {result.run_dir}")
    print(f"  Rows: {result.rows}")
    print(f"  Products: {', '.join(result.option_products)}")

    if args.launch == "qt":
        _launch_options_qt_from_dir(result.run_dir)
    if args.launch == "dash":
        _launch_options_dash_from_dir(result.run_dir)


def cmd_options_qt(args: argparse.Namespace) -> None:
    """Launch the options Qt dashboard for a run directory."""
    run_dir = _resolve_optional_run_dir(args.run_dir)
    _require_options_artifacts(run_dir)
    _launch_options_qt_from_dir(run_dir)


def cmd_options_dashboard(args: argparse.Namespace) -> None:
    """Launch the options Dash report for a run directory."""
    run_dir = _resolve_optional_run_dir(args.run_dir)
    _require_options_artifacts(run_dir)
    _launch_options_dash_from_dir(run_dir)


def cmd_options_backtest(args: argparse.Namespace) -> None:
    """Run a historical Round 3 options backtest from raw CSV data."""
    from datetime import datetime

    from src.options.historical_backtester import (
        HistoricalOptionsBacktestConfig,
        make_historical_options_strategy,
        run_historical_options_backtest,
    )

    data_dir = Path(args.data_dir) if args.data_dir else _default_r3_options_data_dir()
    days = tuple(args.day) if args.day else None
    strategy = make_historical_options_strategy(
        args.strategy,
        entry_edge=args.entry_edge,
        exit_edge=args.exit_edge,
        max_position=args.max_position,
    )
    config = HistoricalOptionsBacktestConfig(
        data_dir=data_dir,
        days=days,
        max_trade_size=args.max_trade_size,
        max_position_per_option=args.max_position,
        enforce_top_of_book_depth=not args.ignore_depth,
        reset_each_day=not args.carry_positions,
        fit_smile=args.fit_smile,
    )

    try:
        result = run_historical_options_backtest(config, strategy)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = (
            _REPO_ROOT
            / "backtests"
            / "derived"
            / "options-history"
            / args.strategy
            / ts
        )
    result.write(out_dir)

    summary = result.summary
    print(f"Historical options backtest: {summary['strategy']}")
    print(f"  Data:      {summary['data_dir']}")
    print(f"  Days:      {', '.join(str(day) for day in summary['days'])}")
    print(f"  Rows:      {summary['chain_rows']}")
    print(f"  Trades:    {summary['num_trades']}")
    print(f"  Total PnL: {float(summary['total_pnl']):+.2f}")
    for day, pnl in summary["day_pnl"].items():
        print(f"    day {day}: {float(pnl):+.2f}")
    print(f"\nResults saved to: {out_dir}")


def _default_r3_options_data_dir() -> Path:
    candidates = [
        _REPO_ROOT / "ROUND_3",
        _REPO_ROOT / "data" / "raw" / "round-3",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return Path(_resolve_data_dir(3, None))


def _options_requested(args: argparse.Namespace) -> bool:
    viewer = getattr(args, "viewer", "jmerle")
    return bool(
        getattr(args, "options_build", False)
        or viewer in {"options-qt", "options-dash"}
    )


def _validate_options_run_args(args: argparse.Namespace) -> None:
    if not _options_requested(args):
        return
    if getattr(args, "capture_detail", None) is False:
        print(
            "Error: options artifacts require capture_detail; remove --no-capture-detail",
            file=sys.stderr,
        )
        sys.exit(1)
    defaults = _options_defaults_for_round_day(args.round, args.day)
    if not getattr(args, "options_underlying", None) and defaults["underlying"] is None:
        print("Error: options integration requires --options-underlying", file=sys.stderr)
        sys.exit(1)
    if getattr(args, "options_tte", None) is None and defaults["tte"] is None:
        print("Error: options integration requires --options-tte", file=sys.stderr)
        sys.exit(1)


def _options_position_limits_for_run(
    data_dir: str | Path,
    args: argparse.Namespace,
) -> dict[str, int]:
    if not _options_requested(args):
        return {}

    from src.backtester.engine import DEFAULT_LIMITS

    price_path = Path(data_dir) / f"prices_round_{args.round}_day_{args.day}.csv"
    if not price_path.exists():
        return {}

    products: set[str] = set()
    with price_path.open(newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            product = row.get("product")
            if product:
                products.add(product)

    limit = int(getattr(args, "options_position_limit", 80) or 80)
    return {product: limit for product in products if product not in DEFAULT_LIMITS}


def _build_options_artifacts_for_args(run_dir: str | Path, args: argparse.Namespace):
    from src.options.artifacts import (
        build_options_artifacts,
        parse_option_spec_arg,
    )

    round_num, day = _options_round_day(run_dir, args)
    defaults = _options_defaults_for_round_day(round_num, day)
    underlying = (
        _arg_value(args, "underlying", "options_underlying")
        or defaults["underlying"]
    )
    tte = _arg_value(args, "tte", "options_tte")
    if tte is None:
        tte = defaults["tte"]
    position_limit = _arg_value(args, "position_limit", "options_position_limit")
    if position_limit is None:
        position_limit = defaults["position_limit"] or 80
    option_values = _arg_value(args, "option", "options_option") or []
    default_side = (
        _arg_value(args, "default_side", "options_default_side")
        or defaults["default_side"]
    )
    if underlying is None or tte is None:
        raise ValueError("options artifacts require underlying and tte")
    specs = [
        parse_option_spec_arg(
            value,
            default_underlying=underlying,
            default_tte=tte,
            default_position_limit=position_limit,
        )
        for value in option_values
    ] or None
    return build_options_artifacts(
        run_dir,
        underlying_product=underlying,
        tte=tte,
        option_specs=specs,
        default_side=default_side,
        position_limit=position_limit,
    )


def _arg_value(
    args: argparse.Namespace,
    standalone_name: str,
    run_name: str,
):
    if hasattr(args, standalone_name):
        return getattr(args, standalone_name)
    if hasattr(args, run_name):
        return getattr(args, run_name)
    return None


def _options_round_day(
    run_dir: str | Path,
    args: argparse.Namespace,
) -> tuple[int | None, int | None]:
    round_num = getattr(args, "round", None)
    day = getattr(args, "day", None)
    if round_num is not None and day is not None:
        return int(round_num), int(day)

    meta_path = Path(run_dir) / "meta.json"
    if not meta_path.exists():
        return None, None
    try:
        meta = json.loads(meta_path.read_text())
    except json.JSONDecodeError:
        return None, None
    meta_round = meta.get("round")
    meta_day = meta.get("day")
    if meta_round is None or meta_day is None:
        return None, None
    return int(meta_round), int(meta_day)


def _options_defaults_for_round_day(
    round_num: int | None,
    day: int | None,
) -> dict[str, object | None]:
    defaults: dict[str, object | None] = {
        "underlying": None,
        "tte": None,
        "default_side": None,
        "position_limit": None,
    }
    if day is None:
        return defaults

    if round_num == 3:
        from src.options.r3 import (
            R3_OPTION_POSITION_LIMIT,
            R3_OPTION_SIDE,
            R3_UNDERLYING_PRODUCT,
            r3_tte_for_day,
        )

        defaults["underlying"] = R3_UNDERLYING_PRODUCT
        defaults["tte"] = r3_tte_for_day(day)
        defaults["default_side"] = R3_OPTION_SIDE
        defaults["position_limit"] = R3_OPTION_POSITION_LIMIT
    elif round_num == 4:
        from src.options.r4 import (
            R4_OPTION_POSITION_LIMIT,
            R4_OPTION_SIDE,
            R4_UNDERLYING_PRODUCT,
            r4_tte_for_day,
        )

        defaults["underlying"] = R4_UNDERLYING_PRODUCT
        defaults["tte"] = r4_tte_for_day(day)
        defaults["default_side"] = R4_OPTION_SIDE
        defaults["position_limit"] = R4_OPTION_POSITION_LIMIT
    return defaults


def _resolve_optional_run_dir(run_dir: str | None) -> Path:
    if run_dir is not None:
        return Path(run_dir)
    latest = _latest_run_dir()
    if latest is None:
        print("Error: no runs found in backtests/local/", file=sys.stderr)
        sys.exit(1)
    return latest


def _require_options_artifacts(run_dir: Path) -> None:
    if not run_dir.is_dir() or not (run_dir / "options_snapshot.parquet").exists():
        print(f"Error: options artifacts not found in: {run_dir}", file=sys.stderr)
        print("  Run `suite options-build <run_dir> ...` first.", file=sys.stderr)
        sys.exit(1)


def _launch_options_qt_from_dir(run_dir: str | Path) -> None:
    from src.dashboard.qt.options.app import main as options_qt_main

    sys.exit(options_qt_main([str(run_dir)]))


def _launch_options_dash_from_dir(run_dir: str | Path) -> None:
    from src.dashboard.options_app import create_app

    port = _find_open_port()
    app = create_app(run_dir)
    url = f"http://127.0.0.1:{port}/options/overview"
    print(f"\nOptions dashboard running at {url} — Ctrl+C to stop")
    _open_url(url)
    app.run(host="127.0.0.1", port=port, debug=False)


def _visualizer_available() -> bool:
    """True if `scripts/bootstrap_visualizer.sh` has been run successfully."""
    return (_VIS_DIST / "index.html").is_file()


def _print_bootstrap_hint() -> None:
    if not _VIS_DIR.exists():
        print(
            "Warning: jmerle visualizer not vendored. Run:\n"
            "  ./scripts/bootstrap_visualizer.sh",
            file=sys.stderr,
        )
    else:
        print(
            "Warning: visualizer vendored but not built. Run:\n"
            "  ./scripts/bootstrap_visualizer.sh",
            file=sys.stderr,
        )


def _launch_visualizer(log_path: Path | None) -> None:
    """Serve the vendored jmerle visualizer on localhost and open a browser.

    The HTTP server is a plain SimpleHTTPRequestHandler rooted at the
    visualizer's dist/ tree — stateless, no custom routing. The backtest log
    is delivered via drag-and-drop by the user (the visualizer's File API
    handler takes it from there), so we just print its absolute path.
    """
    port = _find_open_port()

    # ThreadingHTTPServer needs a handler class bound to the dist directory.
    # Python 3.7+ SimpleHTTPRequestHandler accepts a `directory=` kwarg.
    dist_dir = str(_VIS_DIST)

    class _VisualizerHandler(SimpleHTTPRequestHandler):
        def __init__(self, *a: object, **kw: object) -> None:
            super().__init__(*a, directory=dist_dir, **kw)  # type: ignore[arg-type]

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return  # silence noisy access log; user only cares about app output

    httpd = ThreadingHTTPServer(("127.0.0.1", port), _VisualizerHandler)
    url = f"http://127.0.0.1:{port}"

    print(f"\nVisualizer ready at {url} — Ctrl+C to stop")
    if log_path is not None:
        print("Drag this file onto the page:")
        print(f"  {log_path.resolve()}")
    else:
        print("Drag any backtests/local/<variant>/<ts>/backtest.log file onto the page.")

    _open_url(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down visualizer.")
    finally:
        httpd.server_close()


def cmd_viz(args: argparse.Namespace) -> None:
    """Launch jmerle visualizer against a past run (or just open it blank)."""
    if not _visualizer_available():
        _print_bootstrap_hint()
        sys.exit(1)

    log_path: Path | None = None
    if args.run_dir:
        run_path = Path(args.run_dir)
        candidate = run_path / "backtest.log"
        if candidate.is_file():
            log_path = candidate
        else:
            print(
                f"Warning: no backtest.log in {run_path}. Opening visualizer "
                f"blank — drag any log onto the page.",
                file=sys.stderr,
            )
    else:
        # No run_dir given: try the most recent run.
        from src.persistence import list_runs
        runs = list_runs()
        if runs:
            candidate = Path(runs[0]["dir"]) / "backtest.log"
            if candidate.is_file():
                log_path = candidate

    _launch_visualizer(log_path)


def cmd_list(args: argparse.Namespace) -> None:
    """Print table of past runs."""
    from src.persistence import list_runs

    runs = list_runs()
    if not runs:
        print("No runs found in backtests/local/")
        return

    # Header
    print(
        f"{'Name':<40} {'Strategy':<15} {'R/D':<6} {'Fill':<7} "
        f"{'PnL':>10} {'Fills':>6} {'Git':>10}"
    )
    print("-" * 97)

    for r in runs:
        rd = f"{r['round']}/{r['day']}"
        fm = r.get("fill_model", "?")
        # Abbreviate fill model names
        fm_short = {"accelerated": "accel", "prob_queue": "pq", "legacy": "legacy"}.get(
            fm, fm
        )
        print(
            f"{r['name']:<40} {r['strategy']:<15} {rd:<6} {fm_short:<7} "
            f"{r['total_pnl']:>+10.2f} {r['num_fills']:>6} {r['git_hash']:>10}"
        )


def cmd_mc(args: argparse.Namespace) -> None:
    """Run a Monte Carlo backtest via the vendored prosperity4mcbt."""
    strategy_path = Path(args.strategy).resolve()
    if not strategy_path.exists():
        print(f"Error: strategy file not found: {args.strategy}", file=sys.stderr)
        sys.exit(1)

    data_dir = _REPO_ROOT / "vendor" / "imc-prosperity-4" / "data"
    if not data_dir.is_dir():
        print(
            "Error: MC backtester data not found. Clone the repo first:\n"
            "  git clone https://github.com/chrispyroberts/imc-prosperity-4.git "
            "vendor/imc-prosperity-4",
            file=sys.stderr,
        )
        sys.exit(1)

    cmd = ["prosperity4mcbt", str(strategy_path), "--data", str(data_dir)]
    if args.heavy:
        cmd.append("--heavy")
    else:
        cmd.append("--quick")
    if args.seed is not None:
        cmd.extend(["--seed", str(args.seed)])
    if args.vis:
        cmd.append("--vis")

    preset = "heavy" if args.heavy else "quick"
    print(f"Running MC backtest: {Path(args.strategy).stem} ({preset})", flush=True)
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


def cmd_explore(args: argparse.Namespace) -> None:
    """Launch the data exploration Dash app."""
    from src.core.loader import DataLoader

    try:
        data_dir = _resolve_data_dir(args.round, args.data_dir)
        loader = DataLoader(data_dir)
        prices_df, trades_df = loader.load_df(args.round, args.day)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    from src.analyzer.explore_app import create_explore_app
    try:
        port = args.port or _find_open_port()
        app = create_explore_app(
            prices_df, trades_df,
            round_num=args.round, day=args.day,
            default_product=args.product,
        )
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    url = f"http://127.0.0.1:{port}"
    print(f"Explorer running at {url} — Ctrl+C to stop")
    print(f"Round {args.round} Day {args.day}")
    _open_url(url)
    app.run(host="127.0.0.1", port=port, debug=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="suite",
        description="Prosperity 4 research suite",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # run
    p_run = sub.add_parser("run", help="Run a backtest")
    p_run.add_argument("strategy", help="Path to strategy .py file")
    p_run.add_argument("round", type=int, help="Round number")
    p_run.add_argument("day", type=int, help="Day number")
    p_run.add_argument(
        "--fill-model", default="intercept",
        choices=["intercept", "accelerated"],
        help="Fill model (default: intercept, Tier-1 100%% post-queue-fix)",
    )
    p_run.add_argument(
        "--data-dir", default=None,
        help="Data directory (default: auto-detect for the requested round)",
    )
    p_run.add_argument(
        "--viewer", default="jmerle",
        choices=["jmerle", "dash", "qt", "options-qt", "options-dash", "none"],
        help=(
            "Auto-launch a viewer after the run. "
            "jmerle (default) = vendored imc-prosperity-3-visualizer; "
            "dash = in-house Dash dashboard; "
            "qt = native Qt dashboard; "
            "options-qt/options-dash = build options artifacts and launch options UI; "
            "none = skip."
        ),
    )
    p_run.add_argument(
        "--capture-detail",
        dest="capture_detail",
        action="store_true",
        default=None,
        help="Persist orderbook/market-trade artifacts for the Qt dashboard (default).",
    )
    p_run.add_argument(
        "--no-capture-detail",
        dest="capture_detail",
        action="store_false",
        help="Skip optional orderbook/market-trade artifacts for faster/smaller runs.",
    )
    p_run.add_argument(
        "--options-build",
        action="store_true",
        help="Build options analytics artifacts after the run.",
    )
    p_run.add_argument(
        "--options-underlying",
        default=None,
        help="Underlying product for post-run options artifact generation.",
    )
    p_run.add_argument(
        "--options-tte",
        type=float,
        default=None,
        help="Time to expiry in years for inferred option products.",
    )
    p_run.add_argument(
        "--options-option",
        action="append",
        default=[],
        help=(
            "Explicit PRODUCT:STRIKE:SIDE[:TTE][:UNDERLYING][:LIMIT] options "
            "mapping for post-run artifact generation. Repeatable."
        ),
    )
    p_run.add_argument(
        "--options-default-side",
        choices=["C", "P", "CALL", "PUT"],
        default=None,
        help="Side to use when inferring option products with a strike but no side token.",
    )
    p_run.add_argument(
        "--options-position-limit",
        type=int,
        default=None,
        help="Position limit used for post-run options headroom scoring.",
    )
    p_run.set_defaults(func=cmd_run)

    # dashboard (in-house Dash)
    p_dash = sub.add_parser("dashboard", help="View a past run in the Dash dashboard")
    p_dash.add_argument("run_dir", help="Path to a results run directory")
    p_dash.set_defaults(func=cmd_dashboard)

    # qt (native dashboard)
    p_qt = sub.add_parser("qt", help="View a past run in the native Qt dashboard")
    p_qt.add_argument(
        "run_dir", nargs="?", default=None,
        help="Optional run directory (default: most recent run)",
    )
    p_qt.set_defaults(func=cmd_qt)

    # options-build
    p_options_build = sub.add_parser(
        "options-build",
        help="Build options analytics artifacts for a detailed run",
    )
    p_options_build.add_argument("run_dir", help="Backtest run directory")
    p_options_build.add_argument(
        "--underlying",
        default=None,
        help="Underlying product used for option moneyness/IV",
    )
    p_options_build.add_argument(
        "--tte",
        type=float,
        default=None,
        help="Time to expiry in years for inferred option products",
    )
    p_options_build.add_argument(
        "--option",
        action="append",
        default=[],
        help=(
            "Explicit PRODUCT:STRIKE:SIDE[:TTE][:UNDERLYING][:LIMIT] mapping. "
            "Repeat for multiple products."
        ),
    )
    p_options_build.add_argument(
        "--default-side",
        choices=["C", "P", "CALL", "PUT"],
        default=None,
        help="Side to use when inferring products with a strike but no side token.",
    )
    p_options_build.add_argument(
        "--position-limit",
        type=int,
        default=None,
        help="Position limit used for headroom scoring.",
    )
    p_options_build.add_argument(
        "--launch",
        choices=["none", "qt", "dash"],
        default="none",
        help="Launch an options frontend after building artifacts.",
    )
    p_options_build.set_defaults(func=cmd_options_build)

    # options-backtest
    p_options_backtest = sub.add_parser(
        "options-backtest",
        help="Backtest built-in rules on Round 3 historical options data",
    )
    p_options_backtest.add_argument(
        "--data-dir",
        default=None,
        help="Round 3 data directory (default: repo ROUND_3 or data/raw/round-3)",
    )
    p_options_backtest.add_argument(
        "--day",
        action="append",
        type=int,
        default=[],
        help="Historical day to include. Repeat for multiple days (default: all found).",
    )
    p_options_backtest.add_argument(
        "--strategy",
        choices=["intrinsic-link", "smile-residual", "ridge-distilled"],
        default="intrinsic-link",
        help="Built-in options rule to simulate.",
    )
    p_options_backtest.add_argument(
        "--entry-edge",
        type=float,
        default=None,
        help="Entry threshold in ticks (strategy default when omitted).",
    )
    p_options_backtest.add_argument(
        "--exit-edge",
        type=float,
        default=None,
        help="Exit threshold in ticks (strategy default when omitted).",
    )
    p_options_backtest.add_argument(
        "--max-trade-size",
        type=int,
        default=25,
        help="Maximum quantity to cross per product per tick.",
    )
    p_options_backtest.add_argument(
        "--max-position",
        type=int,
        default=None,
        help="Cap absolute option position below the R3 limit.",
    )
    p_options_backtest.add_argument(
        "--ignore-depth",
        action="store_true",
        help="Do not cap fills by displayed top-of-book depth.",
    )
    p_options_backtest.add_argument(
        "--carry-positions",
        action="store_true",
        help="Carry positions across historical days instead of resetting each day.",
    )
    p_options_backtest.add_argument(
        "--fit-smile",
        action="store_true",
        help="Fit smile residuals even when the selected strategy does not require them.",
    )
    p_options_backtest.add_argument(
        "--out-dir",
        default=None,
        help="Output directory (default: backtests/derived/options-history/<strategy>/<ts>).",
    )
    p_options_backtest.set_defaults(func=cmd_options_backtest)

    # options frontends
    p_options_qt = sub.add_parser(
        "options-qt",
        help="View an options artifact run in the native Qt dashboard",
    )
    p_options_qt.add_argument(
        "run_dir", nargs="?", default=None,
        help="Optional run directory (default: most recent run)",
    )
    p_options_qt.set_defaults(func=cmd_options_qt)

    p_options_dash = sub.add_parser(
        "options-dashboard",
        help="View an options artifact run in the Dash report",
    )
    p_options_dash.add_argument(
        "run_dir", nargs="?", default=None,
        help="Optional run directory (default: most recent run)",
    )
    p_options_dash.set_defaults(func=cmd_options_dashboard)

    # viz (jmerle visualizer)
    p_viz = sub.add_parser(
        "viz",
        help="Launch the vendored jmerle visualizer (serves vendor/visualizer/dist)",
    )
    p_viz.add_argument(
        "run_dir", nargs="?", default=None,
        help="Optional run directory (default: most recent run)",
    )
    p_viz.set_defaults(func=cmd_viz)

    # list
    p_list = sub.add_parser("list", help="List past runs")
    p_list.set_defaults(func=cmd_list)

    # explore
    p_explore = sub.add_parser("explore", help="Explore raw market data")
    p_explore.add_argument("round", type=int, help="Round number")
    p_explore.add_argument("day", type=int, help="Day number")
    p_explore.add_argument(
        "--product", default=None,
        help="Pre-select a product (default: first alphabetically)",
    )
    p_explore.add_argument(
        "--data-dir", default=None,
        help="Data directory (default: auto-detect for the requested round)",
    )
    p_explore.add_argument(
        "--port", type=int, default=None,
        help="Port for Dash server (default: auto-find from 8050)",
    )
    p_explore.set_defaults(func=cmd_explore)

    # mc (Monte Carlo backtester)
    p_mc = sub.add_parser("mc", help="Run Monte Carlo backtest (chrispyroberts)")
    p_mc.add_argument("strategy", help="Path to strategy .py file")
    p_mc.add_argument(
        "--heavy", action="store_true",
        help="Full preset: 1000 sessions, 100 sample sessions (default: quick/100)",
    )
    p_mc.add_argument(
        "--vis", action="store_true",
        help="Open the MC dashboard in browser after run",
    )
    p_mc.add_argument(
        "--seed", type=int, default=None,
        help="RNG seed for the Rust simulator (default: 20260401)",
    )
    p_mc.set_defaults(func=cmd_mc)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
