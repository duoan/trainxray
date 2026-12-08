import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gate", ROOT / "benchmarks" / "gate.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def result(mean, ci95, rss=10.0):
    return {
        "modes": {
            "compiled": {
                "configs": {
                    "flight": {
                        "overhead_pct": {"mean": mean, "ci95": ci95},
                        "rss_delta_mb": rss,
                    }
                }
            }
        }
    }


BUDGETS = {
    "overhead_pct": {"compiled": {"flight": 1.0, "absent": 1.0}},
    "rss_delta_mb": {"compiled": {"flight": 40}},
}


def test_noise_around_budget_passes_significant_regression_fails():
    assert gate.check(result(0.95, 0.1), BUDGETS) == []
    assert gate.check(result(1.05, 0.1), BUDGETS) == []  # WARN only: not significant
    (failure,) = gate.check(result(1.3, 0.1), BUDGETS)
    assert "compiled/flight" in failure
    assert gate.check(result(0.5, 0.1, rss=64), BUDGETS)[0].startswith(
        "compiled/flight: RSS"
    )


def test_committed_results_meet_budgets():
    import json

    budgets = json.loads((ROOT / "benchmarks" / "budgets.json").read_text())
    for path in sorted((ROOT / "benchmarks" / "results").glob("*.json")):
        assert gate.check(json.loads(path.read_text()), budgets) == [], path.name
