"""Tests for lightweight multi-backend profile publishing (Trackio & W&B)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from trainxray.tracking import (
    ProfileMetricsOptions,
    WandbTracker,
    publish_benchmark,
    publish_cupti_capture,
)

ROOT = Path(__file__).resolve().parents[1]


def _write_synthetic_cupti_dir(capture_dir: Path) -> None:
    capture_dir.mkdir(parents=True, exist_ok=True)
    (capture_dir / "timeline.html").write_text("<html></html>", encoding="utf-8")
    (capture_dir / "trace.pftrace.gz").write_bytes(b"gz")
    (capture_dir / "capture.json").write_text(
        json.dumps(
            {
                "command": ["python", "train.py"],
                "layers": True,
                "operators": False,
                "provenance": False,
                "cpu_rate": 10.0,
                "buffer_mb": 2,
                "buffers": 8,
                "flush_ms": 1000,
                "returncode": 0,
                "workload_wall_seconds": 1.25,
            }
        ),
        encoding="utf-8",
    )
    summary = {
        "valid_complete": True,
        "analysis_complete": False,
        "capture_state": "complete",
        "health_issues": [],
        "event_count": 100,
        "gpu_devices": [
            {
                "pid": 1,
                "device": 0,
                "busy_ms": 50.0,
                "activity_span_ms": 100.0,
                "gaps": [
                    {"duration_ms": 1.0},
                    {"duration_ms": 3.0},
                    {"duration_ms": 5.0},
                ],
            }
        ],
        "native_status": [
            {
                "pid": 1,
                "status": {
                    "dropped_records": 2,
                    "buffer_starvation": 0,
                    "parse_errors": 0,
                    "counts": {
                        "kernel": 40,
                        "memcpy": 5,
                        "memset": 1,
                        "synchronization": 3,
                    },
                },
            }
        ],
        "synchronization_stats": [
            {
                "kind": "synchronization",
                "wait_ms": 2.5,
                "without_gpu_overlap_ms": 1.5,
            },
            {
                "kind": "runtime",
                "wait_ms": 99.0,
                "without_gpu_overlap_ms": 99.0,
            },
        ],
        "kernel_stats": [
            {
                "name": "flash_fwd_kernel",
                "device": 0,
                "stream": 7,
                "count": 10,
                "total_ms": 30.0,
                "p50_ms": 3.0,
                "p99_ms": 3.5,
            }
        ],
        "layers": {
            "semantic_intervals": [
                {
                    "step": 0,
                    "kind": "step",
                    "name": "step 0",
                    "timing": "GPU stream boundaries",
                    "duration_ms": 40.0,
                    "device_busy_ms": 20.0,
                },
                {
                    "step": 0,
                    "kind": "phase",
                    "name": "forward_loss",
                    "timing": "GPU stream boundaries",
                    "duration_ms": 25.0,
                },
                {
                    "step": 1,
                    "kind": "step",
                    "name": "step 1",
                    "timing": "GPU stream boundaries",
                    "duration_ms": 80.0,
                    "device_busy_ms": 40.0,
                },
            ],
            "iteration_phase_diagnostics": {
                "PID 1 GPU stream boundaries steps": {
                    "count": 2,
                    "median_ms": 40.0,
                    "mad_ms": 5.0,
                    "threshold_ms": 60.0,
                    "outliers": [
                        {
                            "step": 1,
                            "timing": "GPU stream boundaries",
                            "duration_ms": 80.0,
                        }
                    ],
                }
            },
        },
        "attribution": {
            "coverage": {
                "matched_kernel_fraction": 0.9,
                "matched_kernel_count": 36,
                "unmatched_kernel_count": 4,
            },
            "operator_stats": [
                {
                    "name": "aten::mm",
                    "module_path": "lm_head",
                    "count": 4,
                    "cpu_ms": 5.0,
                    "gpu_busy_ms": 12.0,
                    "kernel_count": 4,
                }
            ],
            "module_stats": [
                {
                    "module_path": "lm_head",
                    "module_type": "Linear",
                    "gpu_busy_ms": 12.0,
                    "cpu_ms": 5.0,
                    "kernel_count": 4,
                }
            ],
        },
    }
    (capture_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def _write_synthetic_benchmark_dir(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "device": "cuda",
                "gpu": "RTX 5070 Ti",
                "torch_version": "2.14.1+cu130",
                "cuda_version": "13.0",
                "model": {"name": "d8"},
                "parameter_count": 34_000_000,
                "batch_size": 8,
                "sequence_length": 1024,
                "precision": "mp",
                "compiled": True,
                "compile_mode": "reduce-overhead",
                "optimizer": "adamw",
                "mean_step_ms": 9.5,
                "tokens_per_second": 860000.0,
                "last_loss": 5.1,
                "cuda_peak_allocated_bytes": 1024**3,
                "cuda_peak_reserved_bytes": 2 * (1024**3),
            }
        ),
        encoding="utf-8",
    )
    (output_dir / "operators.txt").write_text(
        "\n".join(
            [
                "CUDA operators (self time)",
                "-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------",
                "                                                   Name    Self CPU %      Self CPU   CPU total %     CPU total  # of Calls",
                "-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------",
                "                                               aten::mm        40.00%       4.000ms        45.00%       4.500ms          12",
            ]
        ),
        encoding="utf-8",
    )


def test_publish_cupti_capture_to_trackio_and_idempotency(tmp_path, monkeypatch):
    from trackio.sqlite_storage import SQLiteStorage

    monkeypatch.setattr("trackio.sqlite_storage.TRACKIO_DIR", tmp_path / "trackio")
    capture_dir = tmp_path / "cupti-smoke"
    _write_synthetic_cupti_dir(capture_dir)

    options = ProfileMetricsOptions(
        backend="trackio",
        project="test-profile",
        tags=("smoke",),
    )
    run_id_1 = publish_cupti_capture(capture_dir, options)
    run_id_2 = publish_cupti_capture(capture_dir, options)
    assert run_id_1 is not None
    assert run_id_1 == run_id_2

    runs = SQLiteStorage.get_run_records("test-profile")
    assert len(runs) == 1
    assert runs[0]["name"] == "cupti-smoke"

    config = SQLiteStorage.get_run_config(
        "test-profile", run="cupti-smoke", run_id=run_id_1
    )
    assert config is not None
    assert config["source"] == "cupti"
    assert config["timeline_html"] == str((capture_dir / "timeline.html").resolve())
    assert config["_Group"] == "cupti"

    snapshot = SQLiteStorage.get_snapshot(
        "test-profile", run="cupti-smoke", run_id=run_id_1
    )
    assert snapshot["step/duration_ms"] == [
        {
            "step": 0,
            "value": 40.0,
            "timestamp": snapshot["step/duration_ms"][0]["timestamp"],
        },
        {
            "step": 1,
            "value": 80.0,
            "timestamp": snapshot["step/duration_ms"][1]["timestamp"],
        },
    ]
    assert snapshot["step/is_straggler"][-1]["value"] == 1
    assert snapshot["profile/gpu_busy_pct"][-1]["value"] == 50.0
    assert snapshot["profile/sync_wait_ms"][-1]["value"] == 1.5
    assert snapshot["profile/attribution_coverage_pct"][-1]["value"] == 90.0
    assert snapshot["profile/top_kernels"][-1]["value"]["_type"] == "trackio.table"
    assert snapshot["profile/top_operators"][-1]["value"]["_type"] == "trackio.table"
    assert snapshot["profile/top_modules"][-1]["value"]["_type"] == "trackio.table"
    assert snapshot["profile/straggler_steps"][-1]["value"]["_type"] == "trackio.table"

    alerts = SQLiteStorage.get_alerts("test-profile", run_id=run_id_1)
    titles = {a["title"] for a in alerts}
    assert titles == {
        "CUPTI collector drops/starvation",
        "CUPTI detailed analysis incomplete",
        "Steady-state step stragglers detected",
    }


def test_publish_benchmark_to_trackio(tmp_path, monkeypatch):
    from trackio.sqlite_storage import SQLiteStorage

    monkeypatch.setattr("trackio.sqlite_storage.TRACKIO_DIR", tmp_path / "trackio")
    bench_dir = tmp_path / "bench-smoke"
    _write_synthetic_benchmark_dir(bench_dir)

    options = ProfileMetricsOptions(backend="trackio", project="test-profile")
    run_id = publish_benchmark(bench_dir, options)
    assert run_id is not None

    snapshot = SQLiteStorage.get_snapshot(
        "test-profile", run="bench-smoke", run_id=run_id
    )
    assert snapshot["benchmark/mean_step_ms"][-1]["value"] == 9.5
    assert snapshot["benchmark/tokens_per_second"][-1]["value"] == 860000.0
    assert snapshot["benchmark/cuda_peak_allocated_gib"][-1]["value"] == 1.0
    assert snapshot["benchmark/cuda_peak_reserved_gib"][-1]["value"] == 2.0
    table_payload = snapshot["benchmark/top_operators"][-1]["value"]
    assert table_payload["_type"] == "trackio.table"
    assert table_payload["_value"][0]["name"] == "aten::mm"


def test_wandb_tracker_supports_group_table_and_alert(monkeypatch):
    fake_run = SimpleNamespace(id="wb123", url="https://wandb.test/run", summary={})
    fake_wandb = MagicMock()
    fake_wandb.init.return_value = fake_run
    fake_wandb.Table.side_effect = lambda *, columns, data: {
        "columns": columns,
        "data": data,
    }
    fake_wandb.AlertLevel = SimpleNamespace(INFO="INFO", WARN="WARN", ERROR="ERROR")
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    tracker = WandbTracker(
        project="trainxray-test",
        entity="test-entity",
        tags=("cupti",),
        name="run-1",
        metadata={"source": "cupti"},
        run_id=None,
        group="cupti",
    )
    tracker.log_table("profile/top_kernels", ["name"], [["k1"]], step=2, event="tbl")
    tracker.alert("Slow step", "step 2 took 80 ms", level="warn", step=2)
    tracker.finish({"profile/gpu_busy_ms": 50.0}, step=2, interrupted=False)

    fake_wandb.init.assert_called_once()
    assert fake_wandb.init.call_args.kwargs["group"] == "cupti"
    fake_wandb.log.assert_called_once_with(
        {
            "profile/top_kernels": {"columns": ["name"], "data": [["k1"]]},
            "optimizer_step": 2,
        }
    )
    fake_wandb.alert.assert_called_once_with(
        title="Slow step", text="step 2 took 80 ms", level="WARN"
    )
    fake_wandb.finish.assert_called_once_with(exit_code=0)


def test_cupti_publish_cli_auto_detects_both_formats(tmp_path):
    cupti_dir = tmp_path / "cupti-cli"
    bench_dir = tmp_path / "bench-cli"
    _write_synthetic_cupti_dir(cupti_dir)
    _write_synthetic_benchmark_dir(bench_dir)
    trackio_dir = tmp_path / "trackio-env"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "trainxray.cupti",
            "publish",
            "--metrics-project",
            "cli-profile",
            str(cupti_dir),
            str(bench_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "TRACKIO_DIR": str(trackio_dir)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Published" in result.stdout
    assert (trackio_dir / "cli-profile.db").is_file()
