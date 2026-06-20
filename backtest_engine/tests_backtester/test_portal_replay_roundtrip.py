"""End-to-end regression: replay r2_shipped_moses against its own portal log.

Pre-§B, `extract_portal_log` stripped every SUBMISSION-involving row from
the extracted trades CSV. A new variant (or the same shipped variant)
simulated against that CSV therefore couldn't re-intercept the flow that
actually hit us — PnL came out systematically low. Post-§B the rows are
promoted to BOT_AGGRESSOR, and an additive-identical replay should recover
the portal's PnL within the $200-per-product noise floor.

Uses `performance/362989.zip` — the R2 shipped run with portal PnL
$101,563.17 (OSMIUM $17,539 + PEPPER $84,024).
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[2]
PORTAL_ZIP = REPO / "performance" / "362989.zip"
SHIPPED = REPO / "strategies" / "r2_shipped_moses.py"
OSMIUM = "ASH_COATED_OSMIUM"
PEPPER = "INTARIAN_PEPPER_ROOT"
# Tolerance: one product's portal-noise floor per product, totalling ±$400.
# Keeps headroom over the known $100/product floor from
# feedback_portal_noise_floor while catching order-of-magnitude regressions.
TOLERANCE_PER_PRODUCT = 200.0


def _require_resources() -> None:
    if not PORTAL_ZIP.is_file():
        pytest.skip(f"portal zip not available: {PORTAL_ZIP}")
    if not SHIPPED.is_file():
        pytest.skip(f"shipped strategy not available: {SHIPPED}")


def _load_shipped_trader():
    import importlib.util
    spec = importlib.util.spec_from_file_location("r2_shipped_test", SHIPPED)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Trader()


def _final_pnl_from_portal_log(activities_csv: str) -> dict[str, float]:
    """Parse activitiesLog CSV → final PnL per product (last-tick value)."""
    import csv as _csv
    reader = _csv.DictReader(io.StringIO(activities_csv), delimiter=";")
    last_by_product: dict[str, float] = {}
    for row in reader:
        product = row.get("product", "")
        pnl_s = row.get("profit_and_loss", "") or ""
        if pnl_s:
            try:
                last_by_product[product] = float(pnl_s)
            except ValueError:
                continue
    return last_by_product


class TestPortalReplayRoundtrip:
    def test_shipped_replay_recovers_portal_pnl_within_tolerance(self, tmp_path):
        """Counterfactual fix: replaying shipped against its own log should
        produce PnL within $200/product of the portal's own PnL.

        Pre-fix behavior was systematic under-report (intercepted flow was
        erased from extracted CSV)."""
        _require_resources()

        from src.backtester.engine import BacktestEngine
        from src.backtester.event_log import BacktestConfig
        from src.backtester.reconcile.portal_replay import extract_portal_log

        # Unpack portal zip → extract .log
        with zipfile.ZipFile(PORTAL_ZIP) as z:
            log_names = [n for n in z.namelist() if n.endswith(".log")]
            assert log_names, f"no .log inside {PORTAL_ZIP}"
            log_bytes = z.read(log_names[0])
        log_path = tmp_path / "portal.log"
        log_path.write_bytes(log_bytes)

        # Parse the portal's own final PnL for comparison
        portal_pnl = _final_pnl_from_portal_log(
            json.loads(log_bytes).get("activitiesLog", "")
        )
        assert OSMIUM in portal_pnl and PEPPER in portal_pnl

        # Extract to CSVs (this is where synthesize_aggressor_trades runs)
        extracted = tmp_path / "extracted"
        pairs = extract_portal_log(log_path, extracted)
        assert pairs, "no (round, day) pairs extracted"

        # Verify the extraction preserved aggressor flow (not filtered out)
        trades_files = list(extracted.glob("trades_*.csv"))
        assert trades_files, "no trades CSV written"
        csv_text = trades_files[0].read_text()
        # There should be BOT_AGGRESSOR rows if SUBMISSION flow was intercepted
        assert "BOT_AGGRESSOR" in csv_text or "SUBMISSION" not in csv_text, (
            "synthesize_aggressor_trades did not promote SUBMISSION rows"
        )

        # Replay shipped strategy through the backtester
        engine = BacktestEngine(BacktestConfig(
            fill_model="intercept",
            data_dir=str(extracted),
        ))
        # Suppress the strategy's own Logger stdout
        from contextlib import redirect_stdout
        buf = io.StringIO()
        total_pnl: dict[str, float] = {}
        with redirect_stdout(buf):
            for (r, d) in pairs:
                trader = _load_shipped_trader()
                log = engine.run(trader, round_num=r, day=d)
                if not log.events:
                    continue
                final = log.events[-1].pnl
                for p, v in final.items():
                    total_pnl[p] = total_pnl.get(p, 0.0) + float(v)

        # Compare: replayed vs portal, per product
        osm_delta = total_pnl.get(OSMIUM, 0.0) - portal_pnl.get(OSMIUM, 0.0)
        pep_delta = total_pnl.get(PEPPER, 0.0) - portal_pnl.get(PEPPER, 0.0)

        # Record deltas in assertion messages for diagnostic visibility
        assert abs(osm_delta) <= TOLERANCE_PER_PRODUCT, (
            f"OSMIUM replay vs portal Δ=${osm_delta:+.2f} > ±${TOLERANCE_PER_PRODUCT} "
            f"(replay={total_pnl.get(OSMIUM, 0.0):+.2f}, portal={portal_pnl[OSMIUM]:+.2f})"
        )
        assert abs(pep_delta) <= TOLERANCE_PER_PRODUCT, (
            f"PEPPER replay vs portal Δ=${pep_delta:+.2f} > ±${TOLERANCE_PER_PRODUCT} "
            f"(replay={total_pnl.get(PEPPER, 0.0):+.2f}, portal={portal_pnl[PEPPER]:+.2f})"
        )

    def test_extracted_csv_contains_bot_aggressor_rows(self, tmp_path):
        """Independent check: after extraction, trades CSV contains synthetic
        BOT_AGGRESSOR rows (proof that SUBMISSION rows are being promoted,
        not filtered)."""
        _require_resources()

        from src.backtester.reconcile.portal_replay import extract_portal_log

        with zipfile.ZipFile(PORTAL_ZIP) as z:
            log_bytes = z.read(
                next(n for n in z.namelist() if n.endswith(".log"))
            )
        log_path = tmp_path / "portal.log"
        log_path.write_bytes(log_bytes)
        extracted = tmp_path / "extracted"
        extract_portal_log(log_path, extracted)

        trades_files = list(extracted.glob("trades_*.csv"))
        assert trades_files
        csv_text = "\n".join(f.read_text() for f in trades_files)
        # Shipped R2 run intercepted flow → we expect synthetic rows
        assert "BOT_AGGRESSOR" in csv_text, (
            "no BOT_AGGRESSOR rows in extracted CSV — check that "
            "synthesize_aggressor_trades is the active path in extract_portal_log"
        )
        # And no literal SUBMISSION should leak through
        assert "SUBMISSION" not in csv_text, (
            "SUBMISSION literal leaked into extracted CSV — synthesis dropped a case"
        )
