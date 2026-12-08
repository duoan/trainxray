"""Overhead regression gate (RFC X1): fail when a benchmark result breaks a budget.

    python benchmarks/gate.py benchmarks/results/new.json [--budgets benchmarks/budgets.json]

Budgets are the RFC's acceptance bounds on mean overhead. A config FAILs when
even its lower 95% confidence bound (mean - ci95) exceeds the budget, i.e. the
regression is statistically significant; it WARNs when only the mean exceeds
it. Configs and modes absent from the result are skipped, not failed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_BUDGETS = Path(__file__).with_name("budgets.json")


def check(result: dict, budgets: dict) -> list[str]:
    failures = []
    for mode, configs in budgets.get("overhead_pct", {}).items():
        measured = result.get("modes", {}).get(mode, {}).get("configs", {})
        for config, limit in configs.items():
            row = measured.get(config)
            if row is None:
                continue
            mean = row["overhead_pct"]["mean"]
            ci95 = row["overhead_pct"].get("ci95", 0.0)
            status = "FAIL" if mean - ci95 > limit else "WARN" if mean > limit else "ok"
            print(
                f"{status:4} {mode:9} {config:22} overhead {mean:+.2f}% ± {ci95:.2f} "
                f"(budget {limit:.2f}%)"
            )
            if status == "FAIL":
                failures.append(
                    f"{mode}/{config}: {mean:.2f}% ± {ci95:.2f} > {limit:.2f}%"
                )
    for mode, configs in budgets.get("rss_delta_mb", {}).items():
        measured = result.get("modes", {}).get(mode, {}).get("configs", {})
        for config, limit in configs.items():
            row = measured.get(config)
            if row is None:
                continue
            delta = row.get("rss_delta_mb", 0.0)
            status = "ok" if delta <= limit else "FAIL"
            print(
                f"{status:4} {mode:9} {config:22} RSS +{delta:.0f} MB (budget {limit:.0f} MB)"
            )
            if delta > limit:
                failures.append(
                    f"{mode}/{config}: RSS +{delta:.0f} MB > {limit:.0f} MB"
                )
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--budgets", type=Path, default=DEFAULT_BUDGETS)
    args = parser.parse_args(argv)
    budgets = json.loads(args.budgets.read_text())
    failures = []
    for path in args.results:
        print(f"== {path}")
        failures += check(json.loads(path.read_text()), budgets)
    if failures:
        print("overhead gate failed:\n  " + "\n  ".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
