"""Tests for CUPTI flight-recorder online aggregation, anomaly triggers, and live Trackio."""

from __future__ import annotations

import json
import shutil
import sys

import pytest

from trainxray.cupti_report import export_capture
from trainxray.semantics import is_straggler_duration
from trainxray.tracking import (
    LiveProfilePublisher,
    ProfileMetricsOptions,
    publish_cupti_capture,
)


def test_is_straggler_duration_rolling_mad():
    window = [10.0, 10.2, 9.9, 10.1, 10.0, 9.8, 10.1, 10.0]
    assert not is_straggler_duration(11.0, window)
    assert is_straggler_duration(18.0, window)
    assert not is_straggler_duration(50.0, window[:4])


def test_export_and_live_publish_flight_mode(tmp_path, monkeypatch):
    from trackio.sqlite_storage import SQLiteStorage

    monkeypatch.setattr("trackio.sqlite_storage.TRACKIO_DIR", tmp_path / "trackio")
    cap_dir = tmp_path / "flight-cap"
    cap_dir.mkdir()
    (cap_dir / "capture.json").write_text(
        json.dumps(
            {"command": ["python", "train.py"], "returncode": 0, "mode": "flight"}
        ),
        encoding="utf-8",
    )
    (cap_dir / "events-123.jsonl").write_text("", encoding="utf-8")
    (cap_dir / "markers-123.jsonl").write_text("", encoding="utf-8")
    (cap_dir / "status-123.json").write_text(
        json.dumps(
            {
                "initialized": True,
                "finished": True,
                "cupti_version": 130001,
                "records_written": 500,
                "dropped_records": 0,
                "buffer_starvation": 0,
                "parse_errors": 0,
                "error": "",
                "pid": 123,
                "counts": {
                    "kernel": 200,
                    "memcpy": 10,
                    "memset": 0,
                    "driver": 100,
                    "synchronization": 10,
                    "runtime": 180,
                },
            }
        ),
        encoding="utf-8",
    )
    (cap_dir / "aggregate-123.json").write_text(
        json.dumps(
            {
                "pid": 123,
                "finished": True,
                "mode": "flight",
                "records_seen": 500,
                "dumps_written": 1,
                "max_dumps": 5,
                "sync_wait_ms": 2.5,
                "counts": {
                    "kernel": 200,
                    "memcpy": 10,
                    "memset": 0,
                    "driver": 100,
                    "synchronization": 10,
                    "runtime": 180,
                },
                "gpu_devices": [
                    {
                        "pid": 123,
                        "device": 0,
                        "start_ns": 1000,
                        "end_ns": 101000000,
                        "busy_ms": 60.0,
                        "activity_span_ms": 100.0,
                        "gap_count": 4,
                        "gap_total_ms": 40.0,
                        "gap_p50_ms": 8.0,
                        "gap_p99_ms": 15.0,
                        "gap_max_ms": 15.0,
                    }
                ],
                "kernel_stats": [
                    {
                        "pid": 123,
                        "device": 0,
                        "stream": 7,
                        "name": "gemm_kernel",
                        "count": 200,
                        "total_ms": 60.0,
                        "min_ms": 0.2,
                        "max_ms": 0.5,
                        "p50_ms": 0.3,
                        "p99_ms": 0.48,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (cap_dir / "steps-123.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "step": 0,
                        "pid": 123,
                        "duration_ms": 12.0,
                        "phases": {"forward_loss": 8.0},
                        "is_straggler": False,
                    }
                ),
                json.dumps(
                    {
                        "step": 1,
                        "pid": 123,
                        "duration_ms": 45.0,
                        "phases": {"forward_loss": 40.0},
                        "is_straggler": True,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (cap_dir / "triggers-123.jsonl").write_text(
        json.dumps(
            {
                "dump_index": 0,
                "reason": "straggler",
                "step": 1,
                "events": 120,
                "pid": 123,
                "timestamp_ns": 1000,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    options = ProfileMetricsOptions(
        backend="trackio", project="test-flight", name="flight-run"
    )
    live = LiveProfilePublisher(
        cap_dir,
        options,
        run_name="flight-run",
        config={"source": "cupti", "mode": "flight"},
    )
    live.poll()
    live.close()

    summary = export_capture(cap_dir)
    assert summary["mode"] == "flight"
    assert summary["valid_complete"] is True
    assert summary["event_count"] == 500
    assert summary["dumps_written"] == 1
    assert summary["online_steps"]["straggler_count"] == 1
    (cap_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    run_id = publish_cupti_capture(cap_dir, options)
    assert run_id is not None

    snapshot = SQLiteStorage.get_snapshot(
        "test-flight", run="flight-run", run_id=run_id
    )
    assert len(snapshot["step/duration_ms"]) == 2
    assert snapshot["profile/gpu_busy_pct"][-1]["value"] == 60.0
    assert snapshot["profile/dumps_written"][-1]["value"] == 1
    assert snapshot["profile/top_kernels"][-1]["value"]["_type"] == "trackio.table"

    alerts = SQLiteStorage.get_alerts("test-flight", run_id=run_id)
    assert any(a["title"] == "Steady-state step straggler (live)" for a in alerts)


def test_real_cuda_flight_capture_and_live_trackio(tmp_path, monkeypatch):
    import torch
    from trackio.sqlite_storage import SQLiteStorage

    from trainxray.cupti import capture, discover_sdk

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if shutil.which("g++") is None:
        pytest.skip("g++ unavailable")
    try:
        discover_sdk()
    except RuntimeError as exc:
        pytest.skip(str(exc))

    trackio_dir = tmp_path / "trackio"
    monkeypatch.setattr("trackio.sqlite_storage.TRACKIO_DIR", trackio_dir)
    monkeypatch.setenv("TRACKIO_DIR", str(trackio_dir))

    output = tmp_path / "real-flight"
    code = (
        "import os, ctypes, torch; "
        "x = torch.randn(256, 256, device='cuda'); "
        "_ = (x @ x).sum(); torch.cuda.synchronize(); "
        "lib = ctypes.CDLL(os.environ['CUDA_INJECTION64_PATH']); "
        "lib.trainxray_trigger_dump(b'test_trigger', 1); "
        "_ = (x @ x).sum(); torch.cuda.synchronize()"
    )
    options = ProfileMetricsOptions(
        backend="trackio",
        project="real-flight-proj",
        name="real-flight-run",
    )
    rc = capture(
        [sys.executable, "-c", code],
        output,
        mode="flight",
        ring_events=5000,
        max_dumps=2,
        live_flush_s=0.1,
        metrics=options,
    )
    assert rc == 0
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["mode"] == "flight"
    assert summary["valid_complete"] is True
    assert summary["dumps_written"] >= 1
    assert any(output.glob("aggregate-*.json"))

    runs = SQLiteStorage.get_run_records("real-flight-proj")
    assert len(runs) == 1
    assert runs[0]["name"] == "real-flight-run"
