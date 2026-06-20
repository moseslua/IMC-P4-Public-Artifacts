"""Portal ensemble batch submitter.

Maintains a per-experiment ledger (`backtests/derived/portal-ensemble/<name>/ledger.json`)
tracking which variant files still need portal uploads and which have results recorded.

Typical usage:

    # First-time init: queue n=10 runs each for two candidate variants
    python scripts/portal_batch_submit.py \\
        --experiment probe-compare \
        --variants candidate_a candidate_b \
        --n 10

    # Resume (re-invoke without --variants to see what's pending)
    python scripts/portal_batch_submit.py --experiment probe-compare

    # After a portal upload completes, record the result
    python scripts/portal_batch_submit.py --experiment probe-compare \
        --mark-done candidate_a 286731 8421.50 733.25 7688.25

The companion analyzer `scripts/analyze_portal_ensemble.py` ingests the ledger +
any `logs/<run_id>.json` portal downloads + an optional `pasted_totals.csv`
fallback and produces per-variant {mean, SE, CI95} aggregates with per-product
breakdown.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path
from typing import Any


ENSEMBLE_ROOT = Path("backtests/derived/portal-ensemble")


def _exp_dir(name: str) -> Path:
    return ENSEMBLE_ROOT / name


def _ledger_path(name: str) -> Path:
    return _exp_dir(name) / "ledger.json"


def _init_dirs(name: str) -> None:
    (_exp_dir(name) / "logs").mkdir(parents=True, exist_ok=True)


def _load_ledger(name: str) -> dict[str, Any] | None:
    p = _ledger_path(name)
    if not p.exists():
        return None
    return json.loads(p.read_text())


def _save_ledger(name: str, ledger: dict[str, Any]) -> None:
    _init_dirs(name)
    _ledger_path(name).write_text(json.dumps(ledger, indent=2) + "\n")


def _create_ledger(name: str, variants: list[str], n: int) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for v in variants:
        for i in range(n):
            entries.append(
                {
                    "variant": v,
                    "run_index": i,
                    "status": "pending",
                    "run_id": None,
                    "total_pnl": None,
                    "osmium_pnl": None,
                    "pepper_pnl": None,
                }
            )
    return {
        "experiment": name,
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "n_target": n,
        "variants": list(variants),
        "entries": entries,
    }


def _pending_by_variant(ledger: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {v: 0 for v in ledger.get("variants", [])}
    for e in ledger["entries"]:
        if e["status"] == "pending":
            out[e["variant"]] = out.get(e["variant"], 0) + 1
    return out


def _done_by_variant(ledger: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {v: 0 for v in ledger.get("variants", [])}
    for e in ledger["entries"]:
        if e["status"] == "done":
            out[e["variant"]] = out.get(e["variant"], 0) + 1
    return out


def _next_pending(ledger: dict[str, Any]) -> dict[str, Any] | None:
    """Return the next pending entry, interleaving variants round-robin.

    Interleaving reduces time-of-day bias on the portal (per design D1 +
    task 3.3). We pick the variant with the highest pending count; ties
    broken by the order variants were queued.
    """
    pending = _pending_by_variant(ledger)
    ordered = [v for v in ledger.get("variants", []) if pending.get(v, 0) > 0]
    if not ordered:
        return None
    ordered.sort(key=lambda v: (-pending[v], ledger["variants"].index(v)))
    target_variant = ordered[0]
    for e in ledger["entries"]:
        if e["variant"] == target_variant and e["status"] == "pending":
            return e
    return None


def _fmt_status_block(ledger: dict[str, Any]) -> str:
    pending = _pending_by_variant(ledger)
    done = _done_by_variant(ledger)
    lines = [
        f"# Experiment: {ledger['experiment']}  (n_target={ledger['n_target']})",
        "variant                                   done  pending",
    ]
    for v in ledger.get("variants", []):
        lines.append(f"{v:<42}{done.get(v, 0):>4}  {pending.get(v, 0):>7}")
    return "\n".join(lines)


def _print_next_upload(ledger: dict[str, Any]) -> None:
    nxt = _next_pending(ledger)
    if nxt is None:
        print(
            "\nAll pending uploads done. Summarize with:\n"
            f"  python scripts/analyze_portal_ensemble.py --experiment {ledger['experiment']} --summarize"
        )
        return
    v = nxt["variant"]
    path_guess = Path("strategies/generated") / f"{v}.py"
    print("\nNext upload:")
    print(f"  variant : {v}")
    print(f"  file    : {path_guess}")
    print(f"  run #   : {nxt['run_index'] + 1} of {ledger['n_target']}")
    print(
        "\nAfter upload, record the result:\n"
        f"  python scripts/portal_batch_submit.py --experiment {ledger['experiment']} \\\n"
        f"    --mark-done {v} <run_id> <total> <osmium> <pepper>"
    )


def cmd_init(name: str, variants: list[str], n: int) -> int:
    if _load_ledger(name) is not None:
        print(
            f"experiment '{name}' already exists; re-invoke without --variants "
            "to see status, or pick a new --experiment name.",
            file=sys.stderr,
        )
        return 2
    ledger = _create_ledger(name, variants, n)
    _save_ledger(name, ledger)
    print(f"initialized ledger at {_ledger_path(name)}")
    print(_fmt_status_block(ledger))
    _print_next_upload(ledger)
    return 0


def cmd_resume(name: str) -> int:
    ledger = _load_ledger(name)
    if ledger is None:
        print(
            f"no ledger found for experiment '{name}'. "
            "Pass --variants and --n to initialize.",
            file=sys.stderr,
        )
        return 2
    print(_fmt_status_block(ledger))
    _print_next_upload(ledger)
    return 0


def cmd_mark_done(
    name: str,
    variant: str,
    run_id: str,
    total: float,
    osmium: float | None,
    pepper: float | None,
) -> int:
    ledger = _load_ledger(name)
    if ledger is None:
        print(f"no ledger for experiment '{name}'", file=sys.stderr)
        return 2
    target: dict[str, Any] | None = None
    for e in ledger["entries"]:
        if e["variant"] == variant and e["status"] == "pending":
            target = e
            break
    if target is None:
        print(
            f"no pending entry for variant '{variant}' in experiment '{name}'",
            file=sys.stderr,
        )
        return 2
    target["status"] = "done"
    target["run_id"] = str(run_id)
    target["total_pnl"] = float(total)
    target["osmium_pnl"] = None if osmium is None else float(osmium)
    target["pepper_pnl"] = None if pepper is None else float(pepper)
    _save_ledger(name, ledger)
    print(
        f"recorded: {variant} run {target['run_index'] + 1} → "
        f"total={total} osmium={osmium} pepper={pepper}"
    )
    print(_fmt_status_block(ledger))
    _print_next_upload(ledger)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", required=True, help="Experiment name (kebab-case).")
    p.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="Variant file stems (e.g. candidate_a). Initializes a new ledger.",
    )
    p.add_argument("--n", type=int, default=None, help="Runs per variant (required with --variants).")
    p.add_argument(
        "--mark-done",
        nargs=5,
        metavar=("VARIANT", "RUN_ID", "TOTAL", "OSMIUM", "PEPPER"),
        default=None,
        help="Record a completed portal run. Use '-' for unknown per-product values.",
    )
    args = p.parse_args()

    if args.mark_done is not None:
        variant, run_id, total, osmium, pepper = args.mark_done
        osm = None if osmium == "-" else float(osmium)
        pep = None if pepper == "-" else float(pepper)
        return cmd_mark_done(args.experiment, variant, run_id, float(total), osm, pep)

    if args.variants is not None:
        if args.n is None:
            print("--n is required when --variants is provided", file=sys.stderr)
            return 2
        return cmd_init(args.experiment, args.variants, args.n)

    return cmd_resume(args.experiment)


if __name__ == "__main__":
    sys.exit(main())
