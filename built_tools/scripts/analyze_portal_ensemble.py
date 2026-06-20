"""Portal ensemble analyzer — ingest portal logs / pasted totals, aggregate per variant.

Reads `backtests/derived/portal-ensemble/<experiment>/ledger.json` produced by
`scripts/portal_batch_submit.py` and folds in:

    logs/<run_id>.json      — downloaded portal run log (if parseable)
    pasted_totals.csv       — fallback: CSV with columns
                              run_id,variant,total_pnl,osmium_pnl,pepper_pnl

Writes summary.md (markdown table) and summary.json (machine-readable) with
per-variant aggregates split into total / OSMIUM / PEPPER:

    n, mean, std, SE, CI95_low, CI95_high

Optionally computes A/B deltas against a chosen base variant with pooled-SE
95% CIs (see --ab-base).

Usage:
    python scripts/analyze_portal_ensemble.py --experiment probe-compare --summarize
    python scripts/analyze_portal_ensemble.py --experiment probe-compare \
        --summarize --ab-base candidate_a
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev
from typing import Any


ENSEMBLE_ROOT = Path("backtests/derived/portal-ensemble")


# ---------------------------------------------------------------------------
# Ledger + ingestion
# ---------------------------------------------------------------------------

def _exp_dir(name: str) -> Path:
    return ENSEMBLE_ROOT / name


def _load_ledger(name: str) -> dict[str, Any]:
    p = _exp_dir(name) / "ledger.json"
    if not p.exists():
        raise SystemExit(f"no ledger at {p}; run portal_batch_submit.py first")
    return json.loads(p.read_text())


def _save_ledger(name: str, ledger: dict[str, Any]) -> None:
    _exp_dir(name).mkdir(parents=True, exist_ok=True)
    (_exp_dir(name) / "ledger.json").write_text(json.dumps(ledger, indent=2) + "\n")


def _load_or_init_ledger(name: str) -> dict[str, Any]:
    """Like _load_ledger but creates an empty ledger if absent.

    Used by `--auto-ingest-recent` which may be the first touch of an experiment.
    """
    p = _exp_dir(name) / "ledger.json"
    if not p.exists():
        _exp_dir(name).mkdir(parents=True, exist_ok=True)
        return {"experiment": name, "variants": [], "entries": []}
    return json.loads(p.read_text())


def _auto_ingest_recent(name: str, hours: float, ledger: dict[str, Any]) -> int:
    """Append `performance/*.zip` files with mtime within `hours` to the ledger
    as `variant='unlabeled'` entries. Idempotent on run_id.

    Returns count of newly added entries.
    """
    import time as _time

    perf_dir = Path("performance")
    if not perf_dir.exists():
        return 0
    cutoff = _time.time() - hours * 3600.0
    existing_run_ids = {e.get("run_id") for e in ledger.get("entries", []) if e.get("run_id")}
    added = 0
    for zp in sorted(perf_dir.glob("*.zip")):
        mtime = zp.stat().st_mtime
        if mtime < cutoff:
            continue
        run_id = zp.stem
        if run_id in existing_run_ids:
            continue
        import datetime as _dt

        entry = {
            "run_id": run_id,
            "variant": "unlabeled",
            "status": "pending",
            "mtime_iso": _dt.datetime.fromtimestamp(mtime, _dt.timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
        }
        ledger.setdefault("entries", []).append(entry)
        if "unlabeled" not in ledger.setdefault("variants", []):
            ledger["variants"].append("unlabeled")
        existing_run_ids.add(run_id)
        added += 1
    return added


def _ingest_json_logs(name: str, ledger: dict[str, Any]) -> int:
    """Fold any logs/<run_id>.json into matching ledger entries. Returns count ingested."""
    logs_dir = _exp_dir(name) / "logs"
    if not logs_dir.exists():
        return 0
    by_run_id: dict[str, dict[str, Any]] = {
        e["run_id"]: e for e in ledger["entries"] if e.get("run_id")
    }
    ingested = 0
    for f in logs_dir.glob("*.json"):
        run_id = f.stem
        entry = by_run_id.get(run_id)
        if entry is None:
            continue
        try:
            log = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        # Heuristic: look for totals at common keys. Portal log format may
        # evolve; fall back silently if not found so paste-CSV can fill in.
        totals = _extract_totals_from_log(log)
        if totals is None:
            continue
        total_pnl, osmium_pnl, pepper_pnl = totals
        if entry.get("total_pnl") is None:
            entry["total_pnl"] = total_pnl
        if entry.get("osmium_pnl") is None and osmium_pnl is not None:
            entry["osmium_pnl"] = osmium_pnl
        if entry.get("pepper_pnl") is None and pepper_pnl is not None:
            entry["pepper_pnl"] = pepper_pnl
        entry["status"] = "done"
        ingested += 1
    return ingested


def _extract_totals_from_log(log: Any) -> tuple[float, float | None, float | None] | None:
    """Best-effort extraction of (total, osmium, pepper) from a portal log JSON.

    Portal format is not guaranteed; paste-CSV remains the authoritative path.
    """
    if not isinstance(log, dict):
        return None
    total = log.get("total_pnl") or log.get("total") or log.get("pnl")
    per_product = log.get("per_product") or log.get("by_product") or {}
    osmium_pnl = per_product.get("ASH_COATED_OSMIUM") or per_product.get("OSMIUM")
    pepper_pnl = per_product.get("INTARIAN_PEPPER_ROOT") or per_product.get("PEPPER")
    if total is None:
        return None
    return float(total), (None if osmium_pnl is None else float(osmium_pnl)), (
        None if pepper_pnl is None else float(pepper_pnl)
    )


def _ingest_pasted_csv(name: str, ledger: dict[str, Any]) -> int:
    """Merge pasted_totals.csv rows into the ledger by run_id (if present) or
    by first-match pending entry for the variant.
    """
    csv_path = _exp_dir(name) / "pasted_totals.csv"
    if not csv_path.exists():
        return 0
    ingested = 0
    with csv_path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            run_id = (row.get("run_id") or "").strip()
            variant = (row.get("variant") or "").strip()
            total_pnl = _maybe_float(row.get("total_pnl"))
            osmium_pnl = _maybe_float(row.get("osmium_pnl"))
            pepper_pnl = _maybe_float(row.get("pepper_pnl"))
            if total_pnl is None or not variant:
                continue
            target = _match_entry(ledger, variant, run_id)
            if target is None:
                continue
            target["status"] = "done"
            target["run_id"] = run_id or target.get("run_id")
            target["total_pnl"] = total_pnl
            if osmium_pnl is not None:
                target["osmium_pnl"] = osmium_pnl
            if pepper_pnl is not None:
                target["pepper_pnl"] = pepper_pnl
            ingested += 1
    return ingested


def _maybe_float(s: str | None) -> float | None:
    if s is None:
        return None
    s = s.strip()
    if not s or s == "-":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _match_entry(ledger: dict[str, Any], variant: str, run_id: str) -> dict[str, Any] | None:
    """Prefer exact run_id match; fall back to first pending entry for the variant."""
    if run_id:
        for entry in ledger["entries"]:
            if entry["variant"] == variant and entry.get("run_id") == run_id:
                return entry
    for entry in ledger["entries"]:
        if entry["variant"] == variant and entry["status"] == "pending":
            return entry
    return None


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _aggregate(values: list[float]) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "se": None,
            "ci95_lo": None,
            "ci95_hi": None,
        }
    mu = mean(values)
    if n == 1:
        return {"n": 1, "mean": mu, "std": 0.0, "se": 0.0, "ci95_lo": mu, "ci95_hi": mu}
    sd = stdev(values)
    se = sd / math.sqrt(n)
    return {
        "n": n,
        "mean": mu,
        "std": sd,
        "se": se,
        "ci95_lo": mu - 1.96 * se,
        "ci95_hi": mu + 1.96 * se,
    }


def _per_variant_stats(ledger: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for variant in ledger.get("variants", []):
        total_vals: list[float] = []
        osmium_vals: list[float] = []
        pepper_vals: list[float] = []
        pending = 0
        for entry in ledger["entries"]:
            if entry["variant"] != variant:
                continue
            if entry["status"] != "done":
                pending += 1
                continue
            if entry.get("total_pnl") is not None:
                total_vals.append(float(entry["total_pnl"]))
            if entry.get("osmium_pnl") is not None:
                osmium_vals.append(float(entry["osmium_pnl"]))
            if entry.get("pepper_pnl") is not None:
                pepper_vals.append(float(entry["pepper_pnl"]))
        out[variant] = {
            "pending": pending,
            "total": _aggregate(total_vals),
            "osmium": _aggregate(osmium_vals),
            "pepper": _aggregate(pepper_vals),
        }
    return out


def _ab_delta(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Return {delta, se, ci95_lo, ci95_hi} for a minus b (None if either arm empty)."""
    if a["n"] == 0 or b["n"] == 0:
        return {"delta": None, "se": None, "ci95_lo": None, "ci95_hi": None}
    delta = a["mean"] - b["mean"]
    se_a = a["se"] or 0.0
    se_b = b["se"] or 0.0
    pooled_se = math.sqrt(se_a**2 + se_b**2)
    return {
        "delta": delta,
        "se": pooled_se,
        "ci95_lo": delta - 1.96 * pooled_se,
        "ci95_hi": delta + 1.96 * pooled_se,
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _fmt_agg(a: dict[str, Any]) -> str:
    if a["n"] == 0:
        return "—"
    return f"{a['mean']:.1f} ± {a['se']:.1f}"


def _fmt_ci(a: dict[str, Any]) -> str:
    if a["n"] == 0:
        return "—"
    return f"[{a['ci95_lo']:.0f}, {a['ci95_hi']:.0f}]"


def _fmt_delta(d: dict[str, Any]) -> str:
    if d["delta"] is None:
        return "—"
    sign = "+" if d["delta"] >= 0 else ""
    return f"{sign}{d['delta']:.1f} ± {d['se']:.1f}"


def _write_summary(
    name: str,
    ledger: dict[str, Any],
    stats: dict[str, dict[str, Any]],
    ab_base: str | None,
) -> Path:
    n_target = ledger.get("n_target", 0)
    total_pending = sum(v["pending"] for v in stats.values())
    lines: list[str] = []
    lines.append(f"# Portal ensemble — `{name}`")
    lines.append("")
    lines.append(f"n_target per variant: **{n_target}**")
    if total_pending:
        lines.append(
            f"⚠ {total_pending} runs still pending across "
            f"{sum(1 for v in stats.values() if v['pending'] > 0)} variants."
        )
    lines.append("")
    cols = ["variant", "n", "total (mean±SE)", "total CI95", "osmium (mean±SE)", "pepper (mean±SE)"]
    if ab_base:
        cols += ["Δtotal (vs base)", "Δosmium", "Δpepper"]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    base_stats = stats.get(ab_base) if ab_base else None
    for variant in ledger.get("variants", []):
        s = stats[variant]
        row = [
            variant,
            str(s["total"]["n"]),
            _fmt_agg(s["total"]),
            _fmt_ci(s["total"]),
            _fmt_agg(s["osmium"]),
            _fmt_agg(s["pepper"]),
        ]
        if ab_base:
            if base_stats is None or variant == ab_base:
                row += ["—", "—", "—"]
            else:
                row += [
                    _fmt_delta(_ab_delta(s["total"], base_stats["total"])),
                    _fmt_delta(_ab_delta(s["osmium"], base_stats["osmium"])),
                    _fmt_delta(_ab_delta(s["pepper"], base_stats["pepper"])),
                ]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    if ab_base:
        lines.append(f"A/B base: `{ab_base}`. Δ reported as mean−base ± pooled-SE.")
    out_md = _exp_dir(name) / "summary.md"
    out_md.write_text("\n".join(lines) + "\n")
    out_json = _exp_dir(name) / "summary.json"
    payload: dict[str, Any] = {
        "experiment": name,
        "n_target": n_target,
        "ab_base": ab_base,
        "variants": {},
    }
    for variant, s in stats.items():
        entry: dict[str, Any] = {
            "pending": s["pending"],
            "total": s["total"],
            "osmium": s["osmium"],
            "pepper": s["pepper"],
        }
        if ab_base and variant != ab_base and stats.get(ab_base):
            entry["vs_base"] = {
                "total": _ab_delta(s["total"], stats[ab_base]["total"]),
                "osmium": _ab_delta(s["osmium"], stats[ab_base]["osmium"]),
                "pepper": _ab_delta(s["pepper"], stats[ab_base]["pepper"]),
            }
        payload["variants"][variant] = entry
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    return out_md


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", required=True)
    p.add_argument("--summarize", action="store_true", help="Write summary.md / summary.json.")
    p.add_argument("--ab-base", default=None, help="Compute Δ columns vs this variant.")
    p.add_argument(
        "--no-ingest",
        action="store_true",
        help="Skip log / CSV ingestion; use ledger as-is.",
    )
    p.add_argument(
        "--auto-ingest-recent",
        type=float,
        default=None,
        metavar="HOURS",
        help="Append performance/*.zip files with mtime within HOURS hours as unlabeled ledger entries. Creates ledger if absent.",
    )
    args = p.parse_args()

    if args.auto_ingest_recent is not None:
        ledger = _load_or_init_ledger(args.experiment)
    else:
        ledger = _load_ledger(args.experiment)

    if args.auto_ingest_recent is not None:
        n_auto = _auto_ingest_recent(args.experiment, args.auto_ingest_recent, ledger)
        if n_auto:
            _save_ledger(args.experiment, ledger)
            print(f"auto-ingested: {n_auto} recent portal zips (window {args.auto_ingest_recent}h)")
        else:
            print(f"auto-ingest: 0 new entries within {args.auto_ingest_recent}h window")

    if not args.no_ingest:
        n_json = _ingest_json_logs(args.experiment, ledger)
        n_csv = _ingest_pasted_csv(args.experiment, ledger)
        if n_json or n_csv:
            _save_ledger(args.experiment, ledger)
            print(f"ingested: {n_json} log JSON files, {n_csv} pasted rows")

    stats = _per_variant_stats(ledger)

    if args.ab_base and args.ab_base not in ledger.get("variants", []):
        print(f"--ab-base '{args.ab_base}' not in ledger variants", file=sys.stderr)
        return 2

    if args.summarize:
        out = _write_summary(args.experiment, ledger, stats, args.ab_base)
        print(f"wrote {out}")
    else:
        for variant, s in stats.items():
            print(f"{variant:<42} total={_fmt_agg(s['total']):>20} pending={s['pending']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())