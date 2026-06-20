"""Generate portal-submittable variant files from the combined-submit template.

Reads `strategies/round1_combined_submit.py`, locates the sentinel-delimited
variant-constants block, substitutes per-variant overrides, and writes each
variant to `strategies/generated/combined_<variant>.py`.

See design.md in openspec/changes/round1-combined-directional/ for rationale.

Usage:
    python scripts/gen_submission_variants.py                     # generate all
    python scripts/gen_submission_variants.py --only baseline     # one variant
    python scripts/gen_submission_variants.py --selftest          # determinism check
    python scripts/gen_submission_variants.py --factorial m.json  # factorial emit

Factorial matrix schema:
    {
        "prefix": "r2_v3_G2",
        "base": {"ASH_OBI_TILT_ENABLED": true, ...},   # optional constants fixed
                                                         # across every cell
        "knobs": {
            "ASH_ORDER_SIZE": [6, 12],
            "ASH_ANCHOR_CLAMP_TICKS": [2, 4],
            "L1_ASYM_MAKE": [false, true]
        }
    }

One generated file per Cartesian-product cell, named
`strategies/generated/combined_<prefix>_cell_<i>.py`, with the cell coordinate
stamped in the header (see r2-osmium-factorial-lift change).
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path


TEMPLATE_PATH = Path("strategies/round1_combined_submit.py")
OUT_DIR = Path("strategies/generated")
SENTINEL_BEGIN = "# --- VARIANT CONSTANTS BEGIN ---"
SENTINEL_END = "# --- VARIANT CONSTANTS END ---"
# Optional Logger-template sentinels (R3+). When present in a template,
# codegen replaces the region with the inlined `_logger_template.py` content
# so strategies don't drift from the single source of truth.
LOGGER_BEGIN = "# --- LOGGER TEMPLATE BEGIN ---"
LOGGER_END = "# --- LOGGER TEMPLATE END ---"
LOGGER_TEMPLATE_PATH = Path("strategies/_logger_template.py")

BANNER = (
    "# GENERATED — edit scripts/gen_submission_variants.py, not this file.\n"
    "# Source template: strategies/round1_combined_submit.py\n"
)


# Per-variant constant overrides. All non-listed constants inherit their
# template default. Every entry here becomes strategies/generated/combined_<key>.py
VARIANTS: dict[str, dict[str, object]] = {
    # OSMIUM L1-directional variants (archived result: baseline wins, kept for history)
    "baseline": {
        "L1_ASYM_MAKE": False,
    },
    "asym_make_on": {
        "L1_ASYM_MAKE": True,
        "TILT_SIGN_GATE": 0.5,
    },
    "asym_make_sensitive": {
        "L1_ASYM_MAKE": True,
        "TILT_SIGN_GATE": 0.25,
    },
    "asym_make_strict": {
        "L1_ASYM_MAKE": True,
        "TILT_SIGN_GATE": 1.0,
    },
    # PEPPER dynamic-MIN_INV variants (this change)
    "flat_70": {
        "IPR_DECAY_K": 0,
        "IPR_MIN_INV_FLOOR": 70,
    },
    "dyn_gentle": {
        "IPR_DECAY_K": 10,
        "IPR_MIN_INV_FLOOR": 50,
    },
    "dyn_mid": {
        "IPR_DECAY_K": 20,
        "IPR_MIN_INV_FLOOR": 50,
    },
    "dyn_steep": {
        "IPR_DECAY_K": 30,
        "IPR_MIN_INV_FLOOR": 50,
    },
    "breaker_on": {
        # Safety layer ON. Pair with flat_70 to isolate breaker effect.
        "IPR_CIRCUIT_BREAKER": True,
    },
    # R2 lift stack: all stacked on top of `breaker_on` (shipped R1 baseline).
    "r2_pepper_only": {
        # breaker_on baseline + skip end-of-day unwind, trust IMC mid-mark at close.
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
    },
    "r2_lift": {
        # Full R2 stack: breaker_on + PEPPER no-unwind + OSMIUM linear edge scaling.
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
    },
    # R2 lift-v2: OSMIUM tilted analytically-optimal maker layered on r2_lift.
    "r2_anchor_const": {
        # Ahuja-optimal constant quotes around anchor (no narrowing tilt).
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_MAKER_MODE": "anchor_constant",
    },
    "r2_tilted_penny": {
        # Narrowing-fade tilt only; keep penny-improve geometry.
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_NARROWING_TILT_ENABLED": True,
    },
    "r2_tilted_anchor": {
        # Full stack: anchor-constant + narrowing tilt.
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_MAKER_MODE": "anchor_constant",
        "ASH_NARROWING_TILT_ENABLED": True,
    },

    # ------------------------------------------------------------------
    # R2 v3 composition sweep (r2-v3-signal-composition change)
    # All layered on r2_lift baseline (no narrowing tilt) unless noted.
    # ------------------------------------------------------------------
    "r2_v3_V0": {
        # Exact r2_lift (control).
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
    },
    "r2_v3_A": {
        # Additive: OBI + side-specific magnitude-gated narrowing.
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_OBI_TILT_ENABLED": True,
        "ASH_NARROWING_TILT_ENABLED": True,
        "ASH_NARROWING_SIDE_SPECIFIC": True,
        "ASH_NARROWING_MAG_THRESHOLD": 3,
    },
    "r2_v3_B": {
        # Priority: narrowing overrides when active; OBI otherwise.
        # Approximation: narrowing on (side-specific, mag>=3) and OBI on;
        # in-handler precedence via magnitude-driven tilt being additive
        # but much larger during events. Simpler to sweep as "both on" with
        # a tighter OBI cap and looser narrowing threshold.
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_OBI_TILT_ENABLED": True,
        "ASH_OBI_TILT_CAP_TICKS": 1,
        "ASH_NARROWING_TILT_ENABLED": True,
        "ASH_NARROWING_SIDE_SPECIFIC": True,
        "ASH_NARROWING_MAG_THRESHOLD": 2,
    },
    "r2_v3_C": {
        # Confirmation: only the symmetric narrowing fires (as C proxy) with
        # magnitude >= 3. Approximation of "require two signals" via tight gates.
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_NARROWING_TILT_ENABLED": True,
        "ASH_NARROWING_SIDE_SPECIFIC": True,
        "ASH_NARROWING_MAG_THRESHOLD": 3,
    },
    "r2_v3_D": {
        # Amplification: higher OBI scale + mag-gated narrowing.
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_OBI_TILT_ENABLED": True,
        "ASH_OBI_TILT_SCALE": 5.0,
        "ASH_NARROWING_TILT_ENABLED": True,
        "ASH_NARROWING_SIDE_SPECIFIC": True,
        "ASH_NARROWING_MAG_THRESHOLD": 3,
    },
    "r2_v3_E": {
        # OBI-only (archived C5 choice).
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_OBI_TILT_ENABLED": True,
    },
    "r2_v3_F": {
        # OBI + hybrid anchor (C5 + deferred C1).
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_OBI_TILT_ENABLED": True,
        "ASH_ANCHOR_MODE": "hybrid",
    },
    "r2_v3_G": {
        # Full stack: OBI + side-specific mag-gated narrowing + hybrid anchor.
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_OBI_TILT_ENABLED": True,
        "ASH_NARROWING_TILT_ENABLED": True,
        "ASH_NARROWING_SIDE_SPECIFIC": True,
        "ASH_NARROWING_MAG_THRESHOLD": 3,
        "ASH_ANCHOR_MODE": "hybrid",
    },
    "r2_v3_H": {
        # PEPPER OBI added on top of E (OSMIUM OBI only).
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_OBI_TILT_ENABLED": True,
        "IPR_OBI_TILT_ENABLED": True,
    },
    "r2_v3_anchor_only": {
        # Isolates the hybrid anchor contribution: F minus OBI.
        # Diagnostic variant — decomposes G's win.
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_ANCHOR_MODE": "hybrid",
    },

    # ------------------------------------------------------------------
    # r2-moses-edge-validation §1.6 — Experiment A (size elasticity)
    # and §1.6 — Experiment B (trade-flow tuning). All stack on G.
    # ------------------------------------------------------------------
    "moses_A_size12": {
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_OBI_TILT_ENABLED": True,
        "ASH_NARROWING_TILT_ENABLED": True,
        "ASH_NARROWING_SIDE_SPECIFIC": True,
        "ASH_NARROWING_MAG_THRESHOLD": 3,
        "ASH_ANCHOR_MODE": "hybrid",
        "ASH_ORDER_SIZE": 12,
    },
    "moses_A_size15": {
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_OBI_TILT_ENABLED": True,
        "ASH_NARROWING_TILT_ENABLED": True,
        "ASH_NARROWING_SIDE_SPECIFIC": True,
        "ASH_NARROWING_MAG_THRESHOLD": 3,
        "ASH_ANCHOR_MODE": "hybrid",
        "ASH_ORDER_SIZE": 15,
    },
    "moses_B0_tf_verbatim": {
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_OBI_TILT_ENABLED": True,
        "ASH_NARROWING_TILT_ENABLED": True,
        "ASH_NARROWING_SIDE_SPECIFIC": True,
        "ASH_NARROWING_MAG_THRESHOLD": 3,
        "ASH_ANCHOR_MODE": "hybrid",
        "ASH_TRADE_FLOW_ENABLED": True,
    },
    "moses_B1_tf_fixedfilter": {
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_OBI_TILT_ENABLED": True,
        "ASH_NARROWING_TILT_ENABLED": True,
        "ASH_NARROWING_SIDE_SPECIFIC": True,
        "ASH_NARROWING_MAG_THRESHOLD": 3,
        "ASH_ANCHOR_MODE": "hybrid",
        "ASH_TRADE_FLOW_ENABLED": True,
        "ASH_TRADE_FLOW_FILTER_BOTH_NAMED": True,
    },
    "moses_B_tf_fast": {
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_OBI_TILT_ENABLED": True,
        "ASH_NARROWING_TILT_ENABLED": True,
        "ASH_NARROWING_SIDE_SPECIFIC": True,
        "ASH_NARROWING_MAG_THRESHOLD": 3,
        "ASH_ANCHOR_MODE": "hybrid",
        "ASH_TRADE_FLOW_ENABLED": True,
        "ASH_TRADE_FLOW_LOOKBACK": 5,
    },
    "moses_B_tf_slow": {
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_OBI_TILT_ENABLED": True,
        "ASH_NARROWING_TILT_ENABLED": True,
        "ASH_NARROWING_SIDE_SPECIFIC": True,
        "ASH_NARROWING_MAG_THRESHOLD": 3,
        "ASH_ANCHOR_MODE": "hybrid",
        "ASH_TRADE_FLOW_ENABLED": True,
        "ASH_TRADE_FLOW_LOOKBACK": 60,
    },
    "moses_B_tf_heavy": {
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_OBI_TILT_ENABLED": True,
        "ASH_NARROWING_TILT_ENABLED": True,
        "ASH_NARROWING_SIDE_SPECIFIC": True,
        "ASH_NARROWING_MAG_THRESHOLD": 3,
        "ASH_ANCHOR_MODE": "hybrid",
        "ASH_TRADE_FLOW_ENABLED": True,
        "ASH_TRADE_FLOW_WEIGHT": 0.30,
    },
    "moses_D4_block_only": {
        # Directional block only (cap-relief OFF). Isolates the passive mechanism.
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_OBI_TILT_ENABLED": True,
        "ASH_NARROWING_TILT_ENABLED": True,
        "ASH_NARROWING_SIDE_SPECIFIC": True,
        "ASH_NARROWING_MAG_THRESHOLD": 3,
        "ASH_ANCHOR_MODE": "hybrid",
        "ASH_DIRECTIONAL_BLOCK_ENABLED": True,
    },
    # ------------------------------------------------------------------
    # osmium-event-tilt-integration — individual-signal variants on r2_lift.
    # Each enables exactly ONE new tilt at default magnitude, all others off.
    # ------------------------------------------------------------------
    "tilt_DE": {
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_DAILY_EXTREME_TILT_ENABLED": True,
    },
    "tilt_LS": {
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_LEVEL_SWEEP_TILT_ENABLED": True,
    },
    "tilt_OBI": {
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_OBI_TILT_ENABLED": True,
    },
    "tilt_NAR": {
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_NARROWING_TILT_ENABLED": True,
        "ASH_NARROWING_SIDE_SPECIFIC": True,
    },
    # All-on composition — all four tilts at default magnitudes.
    "tilt_ALL": {
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_DAILY_EXTREME_TILT_ENABLED": True,
        "ASH_LEVEL_SWEEP_TILT_ENABLED": True,
        "ASH_OBI_TILT_ENABLED": True,
        "ASH_NARROWING_TILT_ENABLED": True,
        "ASH_NARROWING_SIDE_SPECIFIC": True,
    },
    # Counterfactual-drift probes.
    "tilt_NEAR_COPY": {
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_DAILY_EXTREME_TILT_ENABLED": True,
        "ASH_DAILY_EXTREME_TILT_MAGNITUDE": 0.25,
        "ASH_LEVEL_SWEEP_TILT_ENABLED": True,
        "ASH_LEVEL_SWEEP_TILT_MAGNITUDE": 0.25,
        "ASH_OBI_TILT_ENABLED": True,
        "ASH_OBI_TILT_SCALE": 0.75,
        "ASH_NARROWING_TILT_ENABLED": True,
        "ASH_NARROWING_TILT_MAGNITUDE": 0.25,
    },
    "tilt_EXTREME": {
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_DAILY_EXTREME_TILT_ENABLED": True,
        "ASH_DAILY_EXTREME_TILT_MAGNITUDE": 4.0,
    },
    # osmium-r2-hidden-pattern-hunt: asymmetric-make on NEW-extremum DE events.
    "asymmake_DE": {
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_ASYMMAKE_ENABLED": True,
        "ASH_ASYMMAKE_NEW_EXTREMUM_ONLY": True,
    },
    # Width variants for magnitude tuning.
    "asymmake_DE_W1": {
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_ASYMMAKE_ENABLED": True,
        "ASH_ASYMMAKE_WIDTH": 1,
    },
    "asymmake_DE_W5": {
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_ASYMMAKE_ENABLED": True,
        "ASH_ASYMMAKE_WIDTH": 5,
    },
    # Broad-DE (no new-extremum filter) for comparison.
    "asymmake_DE_BROAD": {
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_ASYMMAKE_ENABLED": True,
        "ASH_ASYMMAKE_NEW_EXTREMUM_ONLY": False,
    },
    # Buy-only variants (atlas: DE_SELL is much weaker than DE_BUY).
    "asymmake_BUY_ONLY": {
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_ASYMMAKE_ENABLED": True,
        "ASH_ASYMMAKE_SIDES": "buy_only",
    },
    "asymmake_BUY_ONLY_W1": {
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_ASYMMAKE_ENABLED": True,
        "ASH_ASYMMAKE_SIDES": "buy_only",
        "ASH_ASYMMAKE_WIDTH": 1,
    },
    "asymmake_BUY_ONLY_W5": {
        "IPR_CIRCUIT_BREAKER": True,
        "IPR_NO_UNWIND": True,
        "ASH_INVENTORY_EDGE_SCALING": "linear",
        "ASH_ASYMMAKE_ENABLED": True,
        "ASH_ASYMMAKE_SIDES": "buy_only",
        "ASH_ASYMMAKE_WIDTH": 5,
    },
}


def _read_template() -> str:
    if not TEMPLATE_PATH.exists():
        raise SystemExit(f"template missing: {TEMPLATE_PATH}")
    return TEMPLATE_PATH.read_text()


def _locate_sentinels(text: str) -> tuple[int, int]:
    begin = text.find(SENTINEL_BEGIN)
    end = text.find(SENTINEL_END)
    if begin == -1 or end == -1:
        raise SystemExit(
            f"template missing sentinels (BEGIN={begin}, END={end}). "
            f"Expected:\n  {SENTINEL_BEGIN}\n  {SENTINEL_END}"
        )
    if begin >= end:
        raise SystemExit("BEGIN sentinel appears at or after END sentinel")
    return begin, end


def _format_value(value: object) -> str:
    """Python-repr with one tweak: ints stay ints, floats keep trailing .0."""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    return repr(value)


def _substitute(block: str, overrides: dict[str, object]) -> str:
    """Replace `<KEY> = <anything>` lines inside the block with the override value.

    Only exact key matches at the start of a (possibly whitespace-prefixed) line
    are replaced. Leaves comments and blank lines alone.
    """
    lines = block.splitlines(keepends=True)
    out_lines: list[str] = []
    found: set[str] = set()
    for line in lines:
        stripped = line.lstrip()
        matched_key = None
        for key in overrides:
            prefix = f"{key} ="
            if stripped.startswith(prefix):
                matched_key = key
                break
        if matched_key is None:
            out_lines.append(line)
            continue
        # Preserve any inline trailing comment on the original line.
        original = line.rstrip("\n")
        if "#" in original:
            code_part, comment_part = original.split("#", 1)
            comment = "  #" + comment_part
        else:
            comment = ""
        indent = line[: len(line) - len(line.lstrip())]
        new_line = f"{indent}{matched_key} = {_format_value(overrides[matched_key])}{comment}\n"
        out_lines.append(new_line)
        found.add(matched_key)
    missing = set(overrides) - found
    if missing:
        raise SystemExit(
            f"override keys not found in constants block: {sorted(missing)}"
        )
    return "".join(out_lines)


def _read_logger_template() -> str | None:
    """Extract the text between LOGGER TEMPLATE BEGIN/END sentinels in
    `strategies/_logger_template.py`. Returns None if the file is absent."""
    if not LOGGER_TEMPLATE_PATH.exists():
        return None
    text = LOGGER_TEMPLATE_PATH.read_text()
    begin_marker = "# === BEGIN LOGGER TEMPLATE"
    end_marker = "# === END LOGGER TEMPLATE"
    b = text.find(begin_marker)
    e = text.find(end_marker)
    if b == -1 or e == -1:
        raise SystemExit(
            f"{LOGGER_TEMPLATE_PATH} missing BEGIN/END LOGGER TEMPLATE markers"
        )
    # Grab the lines between the markers (exclusive of the markers themselves)
    begin_line_end = text.find("\n", b) + 1
    end_line_start = text.rfind("\n", 0, e) + 1
    return text[begin_line_end:end_line_start].strip("\n") + "\n"


def _inline_logger_template(text: str) -> str:
    """If `text` contains LOGGER_BEGIN/LOGGER_END sentinels, replace the
    region with the current `_logger_template.py` content. Otherwise leave
    `text` unchanged (R1/R2 templates don't have these sentinels)."""
    begin = text.find(LOGGER_BEGIN)
    end = text.find(LOGGER_END)
    if begin == -1 and end == -1:
        return text  # No sentinels — template is pre-v2, leave it alone
    if begin == -1 or end == -1:
        raise SystemExit(
            f"template has only one LOGGER sentinel (BEGIN={begin}, END={end})"
        )
    if begin >= end:
        raise SystemExit("LOGGER BEGIN sentinel appears at or after END sentinel")

    inlined = _read_logger_template()
    if inlined is None:
        # Template wants v2 Logger but source is missing — fail loudly.
        raise SystemExit(
            f"{LOGGER_TEMPLATE_PATH} required by template but not found"
        )

    begin_line_end = text.find("\n", begin) + 1
    end_line_start = text.rfind("\n", 0, end) + 1
    return text[:begin_line_end] + inlined + text[end_line_start:]


def render_variant(
    variant_name: str,
    overrides: dict[str, object],
    template: str | None = None,
    extra_header: str = "",
) -> str:
    """Return the full source text for one variant (does not write to disk).

    If the template contains LOGGER TEMPLATE sentinels, the Logger region is
    replaced with `strategies/_logger_template.py` content. R1/R2 templates
    without these sentinels keep their existing Logger."""
    template = template if template is not None else _read_template()
    # Inline Logger first (before variant substitution) so the substituted
    # constants block appears in its usual position.
    template = _inline_logger_template(template)
    begin, end = _locate_sentinels(template)
    # Region to substitute runs from BEGIN sentinel line to END sentinel line,
    # exclusive of the sentinel lines themselves.
    begin_line_end = template.find("\n", begin) + 1
    end_line_start = template.rfind("\n", 0, end) + 1
    before = template[:begin_line_end]
    block = template[begin_line_end:end_line_start]
    after = template[end_line_start:]
    new_block = _substitute(block, overrides)
    variant_note = (
        f"# Variant: {variant_name}\n"
        f"# Overrides: {overrides}\n"
    )
    return BANNER + variant_note + extra_header + before + new_block + after


def write_variant(variant_name: str, overrides: dict[str, object]) -> Path:
    text = render_variant(variant_name, overrides)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"combined_{variant_name}.py"
    out_path.write_text(text)
    return out_path


# ---------------------------------------------------------------------------
# Factorial emit mode
# ---------------------------------------------------------------------------

def _load_matrix(path: Path) -> dict[str, object]:
    if not path.exists():
        raise SystemExit(f"matrix file missing: {path}")
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or "knobs" not in data or "prefix" not in data:
        raise SystemExit(
            "matrix JSON must contain 'prefix' (str) and 'knobs' "
            "(dict of CONST_NAME -> [values])"
        )
    return data


def _constants_block(template: str) -> str:
    begin, end = _locate_sentinels(template)
    begin_line_end = template.find("\n", begin) + 1
    end_line_start = template.rfind("\n", 0, end) + 1
    return template[begin_line_end:end_line_start]


def _known_constants(block: str) -> set[str]:
    """Return the set of CONST_NAME identifiers declared in the block."""
    names: set[str] = set()
    for line in block.splitlines():
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#"):
            continue
        # Lines look like `NAME = value ...` or `NAME: type = value`.
        head = stripped.split("=", 1)[0].strip()
        head = head.split(":", 1)[0].strip()
        if head and head.replace("_", "").isalnum() and head[0].isalpha():
            names.add(head)
    return names


def _factorial_cells(knobs: dict[str, list[object]]) -> list[dict[str, object]]:
    """Enumerate Cartesian product of knob value lists, preserving key order."""
    keys = list(knobs.keys())
    value_lists = [list(knobs[k]) for k in keys]
    cells: list[dict[str, object]] = []
    for combo in itertools.product(*value_lists):
        cells.append({k: v for k, v in zip(keys, combo)})
    return cells


def _factorial_header(index: int, total: int, coords: dict[str, object]) -> str:
    """Stamp one line per cell that the ingestor / reviewer can grep."""
    return f"# Factorial cell: {index} of {total}; coords: {json.dumps(coords, sort_keys=True)}\n"


def emit_factorial(matrix_path: Path) -> list[Path]:
    matrix = _load_matrix(matrix_path)
    prefix = str(matrix["prefix"])
    base = dict(matrix.get("base", {}))
    knobs = matrix["knobs"]
    if not isinstance(knobs, dict) or not knobs:
        raise SystemExit("matrix 'knobs' must be a non-empty dict")

    template = _read_template()
    block = _constants_block(template)
    known = _known_constants(block)

    referenced = set(knobs.keys()) | set(base.keys())
    unknown = sorted(referenced - known)
    if unknown:
        raise SystemExit(
            "matrix references constants not present in the template "
            f"between the VARIANT CONSTANTS sentinels: {unknown}"
        )

    cells = _factorial_cells(knobs)
    written: list[Path] = []
    for i, cell in enumerate(cells):
        overrides = {**base, **cell}
        variant_name = f"{prefix}_cell_{i}"
        header = _factorial_header(i, len(cells), cell)
        text = render_variant(variant_name, overrides, template=template, extra_header=header)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = OUT_DIR / f"combined_{variant_name}.py"
        out_path.write_text(text)
        written.append(out_path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        default=None,
        help="Generate only the named variant (must exist in VARIANTS).",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Generate all variants twice; fail if second run differs from first.",
    )
    parser.add_argument(
        "--factorial",
        default=None,
        help="Path to a matrix JSON; emit one file per Cartesian-product cell.",
    )
    args = parser.parse_args()

    if args.factorial is not None:
        paths = emit_factorial(Path(args.factorial))
        for p in paths:
            print(f"wrote {p}")
        return 0

    if args.selftest:
        # Snapshot existing generated files (if any), regenerate, compare.
        existing = {
            p.name: p.read_text() for p in OUT_DIR.glob("combined_*.py")
        } if OUT_DIR.exists() else {}
        for name, overrides in VARIANTS.items():
            write_variant(name, overrides)
        # Second pass — must be byte-identical.
        first_pass = {
            p.name: p.read_text() for p in OUT_DIR.glob("combined_*.py")
        }
        for name, overrides in VARIANTS.items():
            write_variant(name, overrides)
        second_pass = {
            p.name: p.read_text() for p in OUT_DIR.glob("combined_*.py")
        }
        if first_pass != second_pass:
            print("SELFTEST FAILED: non-deterministic output.", file=sys.stderr)
            for k in first_pass:
                if first_pass[k] != second_pass.get(k):
                    print(f"  differs: {k}", file=sys.stderr)
            return 2
        print(f"SELFTEST OK — {len(first_pass)} files are deterministic.")
        return 0

    if args.only is not None:
        if args.only not in VARIANTS:
            print(
                f"unknown variant '{args.only}'. Known: {sorted(VARIANTS)}",
                file=sys.stderr,
            )
            return 2
        selection = {args.only: VARIANTS[args.only]}
    else:
        selection = VARIANTS

    written: list[Path] = []
    for name, overrides in selection.items():
        path = write_variant(name, overrides)
        written.append(path)

    for p in written:
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
