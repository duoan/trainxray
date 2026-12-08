"""X1: reproducible trainxray overhead benchmark.

Runs examples/train_transformer.py as independent processes, interleaving the
baseline and every capture configuration round-robin (so thermal / clock drift
hits all configurations equally), and reports steady-state ms/step with a 95%
confidence interval, overhead vs. the same-mode baseline, peak RSS of the
training process, and end-to-end wall time (including trainxray export).

    uv run python benchmarks/overhead.py --repeats 5 --out benchmarks/results/rtx5070ti.json

Exit status is non-zero when --max-overhead-pct is given and any configuration's
mean overhead exceeds it, so the script can gate CI on a GPU runner.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "train_transformer.py"

# Two-sided 95% Student-t critical values by degrees of freedom.
_T95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    15: 2.131,
    20: 2.086,
    30: 2.042,
}


def t95(dof: int) -> float:
    if dof <= 0:
        return float("nan")
    key = max(k for k in _T95 if k <= dof)
    return _T95[key] if dof < 30 else 1.96


@dataclass
class Config:
    name: str
    capture_args: list[str] | None  # None = baseline, no trainxray
    results: dict[str, list[float]] = field(default_factory=dict)


CONFIGS = {
    "baseline": None,
    "cupti": [],
    "layers": ["--layers", "--cpu-rate", "10"],
    "launch-stacks": ["--launch-stacks"],
    "launch-stacks-s16": ["--launch-stacks", "--launch-sample", "16"],
    "flight": ["--flight"],
    "flight-agent": ["--flight", "--agent", "auto"],
    # Step semantics: manual TrainingTimeline vs zero-code detection.
    "flight-manual-steps": ["--flight", "--layers", "--cpu-rate", "10"],
    "flight-auto-steps": ["--flight", "--auto-steps"],
    "memory": ["--memory"],
    "graph-trace": ["--graph-trace"],
}

# Extra workload arguments per config (the example's manual timeline is a
# no-op unless --layers or --auto-steps enables it; --no-timeline removes it).
WORKLOAD_ARGS = {"flight-auto-steps": ["--no-timeline"]}

MODES = {
    # Compiled: generous warmup covers Dynamo/Inductor compile and CUDA graph recording.
    "compiled": {"args": [], "steps": 80, "warmup": 20},
    "eager": {"args": ["--no-compile"], "steps": 45, "warmup": 5},
}


def run_once(mode: str, config: Config, workdir: Path) -> dict[str, float]:
    spec = MODES[mode]
    timing = workdir / "timing.json"
    timing.unlink(missing_ok=True)
    workload = [
        sys.executable,
        str(EXAMPLE),
        "--steps",
        str(spec["steps"]),
        "--warmup-steps",
        str(spec["warmup"]),
        "--log-every",
        "1000000",
        "--timing-json",
        str(timing),
        *spec["args"],
        *WORKLOAD_ARGS.get(config.name, []),
    ]
    if config.capture_args is None:
        command = workload
    else:
        output = workdir / "capture"
        shutil.rmtree(output, ignore_errors=True)
        command = [
            sys.executable,
            "-m",
            "trainxray",
            "capture",
            *config.capture_args,
            "--metrics-backend",
            "none",
            "--output",
            str(output),
            "--",
            *workload,
        ]
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    wall = time.perf_counter() - started
    if completed.returncode != 0 or not timing.exists():
        tail = (completed.stdout + completed.stderr)[-2000:]
        raise RuntimeError(
            f"{mode}/{config.name} failed ({completed.returncode}):\n{tail}"
        )
    data = json.loads(timing.read_text())
    result = {
        "ms_per_step": data["ms_per_step"],
        "peak_rss_mb": data["peak_rss_mb"],
        "wall_s": wall,
    }
    if config.capture_args is not None:
        summary = json.loads((workdir / "capture" / "summary.json").read_text())
        result["capture_valid"] = 1.0 if summary.get("valid_complete") else 0.0
        launch = summary.get("launch_stacks") or {}
        if launch.get("requested"):
            result["launch_attributed"] = launch.get("attributed_gpu_fraction", 0.0)
    return result


def describe(values: list[float]) -> dict[str, float]:
    n = len(values)
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if n > 1 else 0.0
    half = t95(n - 1) * sd / math.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "sd": sd, "ci95": half}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    parser.add_argument(
        "--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS)
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-overhead-pct", type=float, default=None)
    args = parser.parse_args()
    if "baseline" not in args.configs:
        args.configs.insert(0, "baseline")

    import torch  # environment record only; the benchmark itself runs subprocesses

    environment = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": sys.version.split()[0],
    }
    report: dict = {"environment": environment, "modes": {}}
    failed = False
    with tempfile.TemporaryDirectory(prefix="trainxray-bench-") as tmp:
        workdir = Path(tmp)
        for mode in args.modes:
            configs = [Config(name, CONFIGS[name]) for name in args.configs]
            # Untimed warm-up run fills the Inductor/Triton caches for every config.
            run_once(mode, configs[0], workdir)
            for repeat in range(args.repeats):
                for config in configs:  # round-robin interleaving
                    result = run_once(mode, config, workdir)
                    for key, value in result.items():
                        config.results.setdefault(key, []).append(value)
                    print(
                        f"[{mode}] repeat {repeat + 1}/{args.repeats} {config.name:18s} "
                        f"{result['ms_per_step']:.3f} ms/step  rss {result['peak_rss_mb']:.0f} MB  "
                        f"wall {result['wall_s']:.1f} s",
                        flush=True,
                    )
            base = describe(configs[0].results["ms_per_step"])
            base_rss = statistics.fmean(configs[0].results["peak_rss_mb"])
            rows = {}
            for config in configs:
                stats = {
                    key: describe(values) for key, values in config.results.items()
                }
                step = stats["ms_per_step"]
                overhead = (step["mean"] / base["mean"] - 1.0) * 100.0
                # Delta-method CI for the ratio of two independent means.
                rel = (
                    math.sqrt(
                        (step["ci95"] / step["mean"]) ** 2
                        + (base["ci95"] / base["mean"]) ** 2
                    )
                    if config.name != "baseline"
                    else 0.0
                )
                stats["overhead_pct"] = {
                    "mean": overhead,
                    "ci95": rel * (step["mean"] / base["mean"]) * 100.0,
                }
                stats["rss_delta_mb"] = (
                    statistics.fmean(config.results["peak_rss_mb"]) - base_rss
                )
                rows[config.name] = stats
                if (
                    args.max_overhead_pct is not None
                    and config.name != "baseline"
                    and overhead > args.max_overhead_pct
                ):
                    failed = True
            report["modes"][mode] = {"spec": MODES[mode], "configs": rows}

    print()
    for mode, data in report["modes"].items():
        print(
            f"## {mode}  ({data['spec']['steps'] - data['spec']['warmup']} measured steps, n={args.repeats})"
        )
        print(
            "| config | ms/step | overhead | ΔRSS | wall (incl. export) | launch-attributed |"
        )
        print("| --- | --- | --- | --- | --- | --- |")
        for name, stats in data["configs"].items():
            step, over = stats["ms_per_step"], stats["overhead_pct"]
            attributed = stats.get("launch_attributed")
            attributed_text = (
                "" if attributed is None else f"{attributed['mean'] * 100:.1f}%"
            )
            print(
                f"| {name} | {step['mean']:.3f} ± {step['ci95']:.3f} | "
                f"{over['mean']:+.2f}% ± {over['ci95']:.2f} | {stats['rss_delta_mb']:+.0f} MB | "
                f"{stats['wall_s']['mean']:.1f} s | "
                f"{attributed_text} |"
            )
        print()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
