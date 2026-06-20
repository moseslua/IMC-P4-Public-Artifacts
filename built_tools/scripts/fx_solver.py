"""FX cycle arbitrage solver for Prosperity manual rounds.

Brute-forces all K-step currency conversion cycles starting and ending
at SeaShells, finds the most profitable path.

Usage:
    python scripts/fx_solver.py                    # interactive: paste rate table
    python scripts/fx_solver.py --rates rates.json # from file
    python scripts/fx_solver.py --test             # run built-in test

Rate format (JSON dict of dicts):
{
    "SeaShells": {"Pizza": 1.5, "Wasabi": 0.48},
    "Pizza": {"SeaShells": 0.71, "Wasabi": 0.32},
    "Wasabi": {"SeaShells": 2.05, "Pizza": 3.12}
}
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import permutations


def find_best_cycles(
    rates: dict[str, dict[str, float]],
    start: str = "SeaShells",
    max_steps: int = 5,
    top_n: int = 10,
) -> list[tuple[list[str], float]]:
    """Find top N most profitable cycles starting/ending at `start`.

    Returns list of (path, multiplier) sorted by multiplier descending.
    multiplier > 1.0 means profitable.
    """
    currencies = list(rates.keys())
    if start not in currencies:
        raise ValueError(f"Start currency '{start}' not in rate table")

    others = [c for c in currencies if c != start]
    results: list[tuple[list[str], float]] = []

    for length in range(1, min(max_steps, len(others)) + 1):
        for perm in permutations(others, length):
            path = [start] + list(perm) + [start]
            multiplier = 1.0
            valid = True

            for i in range(len(path) - 1):
                src, dst = path[i], path[i + 1]
                rate = rates.get(src, {}).get(dst)
                if rate is None:
                    valid = False
                    break
                multiplier *= rate

            if valid:
                results.append((path, multiplier))

    results.sort(key=lambda x: -x[1])
    return results[:top_n]


def print_results(results: list[tuple[list[str], float]]) -> None:
    """Pretty-print cycle results."""
    print(f"\n{'Rank':<6} {'Profit%':>8} {'Multiplier':>12} {'Path'}")
    print("-" * 70)
    for i, (path, mult) in enumerate(results, 1):
        profit_pct = (mult - 1) * 100
        path_str = " → ".join(path)
        marker = " ★" if profit_pct > 0 else ""
        print(f"{i:<6} {profit_pct:>+7.2f}% {mult:>12.6f} {path_str}{marker}")

    profitable = [r for r in results if r[1] > 1.0]
    if profitable:
        best = profitable[0]
        print(f"\n  BEST: {' → '.join(best[0])} = {(best[1]-1)*100:+.2f}% profit")
    else:
        print(f"\n  No profitable cycles found.")


def run_test():
    """Verify on a known-answer example."""
    rates = {
        "SeaShells": {"Pizza": 1.5, "Wasabi": 0.48, "Snowballs": 0.95},
        "Pizza": {"SeaShells": 0.71, "Wasabi": 0.32, "Snowballs": 0.64},
        "Wasabi": {"SeaShells": 2.05, "Pizza": 3.12, "Snowballs": 1.98},
        "Snowballs": {"SeaShells": 1.07, "Pizza": 1.56, "Wasabi": 0.51},
    }
    print("=== TEST: 4-currency system ===")
    print(f"Currencies: {list(rates.keys())}")
    results = find_best_cycles(rates, max_steps=5, top_n=15)
    print_results(results)

    # Verify known cycle: SeaShells → Pizza → Wasabi → SeaShells = 1.5 * 0.32 * 2.05 = 0.984
    expected = 1.5 * 0.32 * 2.05
    print(f"\nManual check: S→P→W→S = 1.5 × 0.32 × 2.05 = {expected:.4f}")
    assert any(
        len(path) == 4 and path[1] == "Pizza" and path[2] == "Wasabi"
        for path, _ in results
    ), "Expected cycle not found"
    print("Test PASSED")


def main():
    parser = argparse.ArgumentParser(description="FX cycle arbitrage solver")
    parser.add_argument("--rates", type=str, help="JSON file with rate table")
    parser.add_argument("--start", type=str, default="SeaShells", help="Starting currency")
    parser.add_argument("--max-steps", type=int, default=5, help="Max cycle length")
    parser.add_argument("--top", type=int, default=10, help="Show top N results")
    parser.add_argument("--test", action="store_true", help="Run built-in test")
    args = parser.parse_args()

    if args.test:
        run_test()
        return

    if args.rates:
        with open(args.rates) as f:
            rates = json.load(f)
    else:
        print("Paste rate table as JSON (Ctrl+D when done):")
        raw = sys.stdin.read()
        rates = json.loads(raw)

    print(f"Currencies: {list(rates.keys())}")
    print(f"Searching cycles up to {args.max_steps} steps from {args.start}...")

    results = find_best_cycles(rates, start=args.start, max_steps=args.max_steps, top_n=args.top)
    print_results(results)


if __name__ == "__main__":
    main()
