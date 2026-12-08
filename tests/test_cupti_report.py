"""Synthetic captures verify interval arithmetic and explicit capture health."""

import json
from pathlib import Path
from typing import Any

import pytest


def capture(path: Path, events: list[dict], **status_changes: object) -> None:
    (path / "events-42.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events)
    )
    status: dict[str, Any] = dict(
        initialized=True,
        finished=True,
        cupti_version=130000,
        records_written=len(events),
        dropped_records=0,
        buffer_starvation=0,
        parse_errors=0,
        error="",
    )
    status.update(status_changes)
    (path / "status-42.json").write_text(json.dumps(status))


def event(start: int, end: int, **changes: object) -> dict:
    result: dict[str, Any] = dict(
        kind="kernel",
        name="kernel",
        start_ns=start,
        end_ns=end,
        pid=42,
        device=0,
        context=1,
        stream=1,
        correlation=1,
    )
    result.update(changes)
    return result


def test_overlap_units_streams_and_device_groups(tmp_path: Path) -> None:
    from trainxray.cupti_report import export_capture

    capture(
        tmp_path,
        [
            event(1_000_000, 4_000_000),
            event(2_000_000, 3_000_000, stream=2),
            event(5_000_000, 7_000_000, kind="memcpy", bytes=64),
            event(2_000_000, 8_000_000, device=1),
        ],
    )
    report = export_capture(tmp_path)
    assert report["valid_complete"] is True
    device = report["gpu_devices"][0]
    assert device["busy_ms"] == 5
    assert device["activity_span_ms"] == 6
    assert device["gaps"] == [
        {"start_ns": 4_000_000, "end_ns": 5_000_000, "duration_ms": 1.0}
    ]
    assert len(report["kernel_stats"]) == 3
    trace = json.loads((tmp_path / "trace.json").read_text())
    intervals = [e for e in trace["traceEvents"] if e["ph"] == "X"]
    assert intervals[0]["ts"] == 0
    assert intervals[0]["dur"] == 3000
    assert intervals[0]["tid"] != intervals[1]["tid"]
    assert all(
        isinstance(e["pid"], int) and isinstance(e["tid"], int) for e in intervals
    )
    assert json.loads((tmp_path / "summary.json").read_text()) == report


def test_sync_wait_is_not_gpu_idle(tmp_path: Path) -> None:
    from trainxray.cupti_report import export_capture

    capture(
        tmp_path,
        [
            event(100, 300),
            event(200, 500, device=1),
            event(0, 600, kind="driver", name="cuCtxSynchronize", tid=7),
            event(100, 400, kind="synchronization", name="event", tid=7),
        ],
    )
    report = export_capture(tmp_path)
    sync = report["synchronization_stats"][0]
    assert sync["wait_ms"] == pytest.approx(0.0006)
    assert sync["gpu_overlap_ms"] == pytest.approx(0.0004)
    assert sync["without_gpu_overlap_ms"] == pytest.approx(0.0002)
    assert sync["gpu_scope"] == "same PID, all captured devices"


@pytest.mark.parametrize(
    "changes",
    [
        dict(dropped_records=2),
        dict(buffer_starvation=1),
        dict(parse_errors=1),
        dict(finished=False),
        dict(initialized=False),
        dict(error="failed"),
    ],
)
def test_native_loss_and_failure_never_complete(tmp_path: Path, changes: dict) -> None:
    from trainxray.cupti_report import export_capture

    capture(tmp_path, [event(0, 10)], **changes)
    report = export_capture(tmp_path)
    assert report["valid_complete"] is False
    assert report["health_issues"]
    for key, value in changes.items():
        assert report["native_status"][0]["status"][key] == value


def test_missing_status_and_malformed_record_are_explicit(tmp_path: Path) -> None:
    from trainxray.cupti_report import export_capture

    (tmp_path / "events-42.jsonl").write_text(json.dumps(event(1, 2)) + "\n{bad\n")
    report = export_capture(tmp_path)
    assert not report["valid_complete"]
    assert any("missing status" in issue for issue in report["health_issues"])
    assert any("line 2" in issue for issue in report["health_issues"])


def test_cpu_only_capture_is_not_valid_gpu_capture(tmp_path: Path) -> None:
    from trainxray.cupti_report import export_capture

    capture(tmp_path, [event(10, 20, kind="driver", name="cuInit", tid=9)])
    report = export_capture(tmp_path)
    assert report["native_complete"]
    assert not report["gpu_activity_present"]
    assert not report["valid_complete"]
    assert report["capture_state"] == "no_gpu_activity"


def test_native_sync_without_thread_uses_explicit_synthetic_lane(
    tmp_path: Path,
) -> None:
    from trainxray.cupti_report import export_capture

    sync = event(0, 100, kind="synchronization", name="event synchronize")
    del sync["device"]
    capture(tmp_path, [event(20, 80), sync])
    report = export_capture(tmp_path)
    assert report["valid_complete"]
    assert report["synchronization_stats"][0]["tid"] is None
    trace = json.loads((tmp_path / "trace.json").read_text())
    lane = trace["traceEvents"][1]
    assert any(
        e["name"] == "thread_name"
        and e["pid"] == lane["pid"]
        and e["tid"] == lane["tid"]
        and e["args"]["name"] == "synchronization (thread unavailable)"
        for e in trace["traceEvents"]
    )


def test_status_count_mismatch_and_status_without_events(tmp_path: Path) -> None:
    from trainxray.cupti_report import export_capture

    capture(tmp_path, [event(0, 10)], records_written=2)
    assert not export_capture(tmp_path)["valid_complete"]
    (tmp_path / "events-42.jsonl").unlink()
    report = export_capture(tmp_path)
    assert any("missing events" in issue for issue in report["health_issues"])


def test_kernel_quantiles_and_processes_remain_separate(tmp_path: Path) -> None:
    from trainxray.cupti_report import export_capture

    capture(tmp_path, [event(0, 1_000_000), event(2_000_000, 5_000_000)])
    other = event(0, 10_000_000, pid=99)
    (tmp_path / "events-99.jsonl").write_text(json.dumps(other) + "\n")
    status = json.loads((tmp_path / "status-42.json").read_text())
    status["records_written"] = 1
    (tmp_path / "status-99.json").write_text(json.dumps(status))
    report = export_capture(tmp_path)
    assert report["valid_complete"]
    first, second = report["kernel_stats"]
    assert first["count"] == 2
    assert first["p50_ms"] == 2
    assert first["p99_ms"] == pytest.approx(2.98)
    assert first["total_ms"] == 4
    assert second["pid"] == 99
    assert second["total_ms"] == 10
    assert len(report["gpu_devices"]) == 2


@pytest.mark.parametrize("returncode", [7, -9, None])
def test_reexport_preserves_failed_or_unfinished_workload(
    tmp_path: Path, returncode
) -> None:
    from trainxray.cupti_report import export_capture

    capture(tmp_path, [event(0, 100)])
    (tmp_path / "capture.json").write_text(json.dumps({"returncode": returncode}))
    for _ in range(2):
        report = export_capture(tmp_path)
        assert not report["valid_complete"]
        assert report["native_complete"]
        assert report["workload_returncode"] == returncode
        assert any("workload returncode" in issue for issue in report["health_issues"])
        assert not json.loads((tmp_path / "summary.json").read_text())["valid_complete"]


def test_sync_intersection_across_multiple_disjoint_intervals(tmp_path: Path) -> None:
    from trainxray.cupti_report import export_capture

    ranges = [
        (0, 100, 0),
        (100, 200, 100),
        (200, 300, 0),
        (0, 600, 200),
        (110, 390, 180),
        (0, 150, 50),
        (450, 600, 0),
        (150, 150, 0),
    ]
    capture(
        tmp_path,
        [event(100, 200), event(300, 400)]
        + [
            event(start, end, kind="driver", name="cuCtxSynchronize", tid=7)
            for start, end, _ in ranges
        ],
    )
    report = export_capture(tmp_path)
    for stat, (start, end, overlap) in zip(report["synchronization_stats"], ranges):
        assert stat["gpu_overlap_ms"] == pytest.approx(overlap / 1e6)
        assert stat["without_gpu_overlap_ms"] == pytest.approx(
            (end - start - overlap) / 1e6
        )


@pytest.mark.parametrize("manifest", ['{"returncode": 0}', "{}", "{bad", "[]"])
def test_manifest_validation(tmp_path: Path, manifest: str) -> None:
    from trainxray.cupti_report import export_capture

    capture(tmp_path, [event(0, 100)])
    (tmp_path / "capture.json").write_text(manifest)
    report = export_capture(tmp_path)
    assert report["valid_complete"] is (manifest == '{"returncode": 0}')
    assert report["native_complete"]
    assert report["capture_manifest_present"]
