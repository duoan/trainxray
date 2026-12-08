import json

from trainxray.aligned import align_capture
from trainxray.semantics import TrainingTimeline


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_clock_join_preserves_cpu_gpu_distinction_and_stack_uncertainty(tmp_path):
    write(
        tmp_path / "markers-12.jsonl",
        [
            {
                "kind": "clock",
                "realtime_ns": 100000,
                "cupti_ns": 200000,
                "uncertainty_ns": 7,
            },
            {"kind": "external", "correlation": 1, "external_id": 5},
            {"kind": "external", "correlation": 2, "external_id": 6},
            {
                "kind": "cuda_event",
                "correlation": 1,
                "timestamp_ns": 220000,
                "device": 0,
                "context": 1,
                "stream": 7,
            },
            {
                "kind": "cuda_event",
                "correlation": 2,
                "timestamp_ns": 240000,
                "device": 0,
                "context": 1,
                "stream": 7,
            },
        ],
    )
    write(
        tmp_path / "semantics-12.jsonl",
        [
            {
                "kind": "step",
                "name": "step 0",
                "step": 0,
                "tid": 12,
                "start_ns": 110000,
                "end_ns": 130000,
                "begin_marker": 5,
                "end_marker": 6,
            },
        ],
    )
    write(
        tmp_path / "cpu-12.jsonl",
        [
            {
                "tid": 12,
                "start_ns": 115000,
                "end_ns": 117000,
                "frames": [{"name": "train", "filename": "train.py", "line": 10}],
            },
        ],
    )
    (tmp_path / "cpu-status-12.json").write_text(json.dumps({"state": "complete"}))
    events, summary = align_capture(tmp_path, 200000)
    spans = {e["cat"]: e for e in events if e["ph"] != "M"}
    assert spans["step"]["ts"] == 10
    assert spans["gpu_step"]["ts"] == 20
    assert spans["cpu_stack"]["ts"] == 16
    assert spans["cpu_stack"]["args"]["sampling_uncertainty_ns"] == 1000
    assert summary["health_issues"] == []


def test_missing_gpu_marker_is_reported_without_fabricating_gpu_phase(tmp_path):
    write(
        tmp_path / "markers-1.jsonl",
        [{"kind": "clock", "realtime_ns": 100, "cupti_ns": 100, "uncertainty_ns": 0}],
    )
    write(
        tmp_path / "semantics-1.jsonl",
        [
            {
                "kind": "phase",
                "name": "forward",
                "step": 0,
                "tid": 1,
                "start_ns": 110,
                "end_ns": 120,
            }
        ],
    )
    events, summary = align_capture(tmp_path, 100)
    assert not any(e.get("cat") == "gpu_phase" for e in events)
    assert "missing GPU boundary" in summary["health_issues"][0]


def test_disabled_semantics_has_no_cuda_import_or_file_effect(monkeypatch):
    monkeypatch.delenv("TRAINXRAY_LAYERS", raising=False)
    with TrainingTimeline("cpu") as timeline:
        timeline.begin_step(0)
        timeline.phase("forward")
        timeline.end_step()
    assert timeline.pending == []


def test_invalid_marker_schema_is_health_issue(tmp_path):
    write(
        tmp_path / "markers-1.jsonl",
        [{"kind": "clock"}, {"kind": "external", "correlation": "bad"}],
    )
    events, summary = align_capture(tmp_path, 0)
    assert events == []
    assert "invalid marker schema" in summary["health_issues"][0]


def test_malformed_cpu_frames_and_status_preserve_export(tmp_path):
    write(
        tmp_path / "markers-1.jsonl",
        [{"kind": "clock", "realtime_ns": 100, "cupti_ns": 100, "uncertainty_ns": 0}],
    )
    write(
        tmp_path / "cpu-1.jsonl",
        [{"start_ns": 110, "end_ns": 120, "tid": 1, "frames": ["bad"]}],
    )
    (tmp_path / "cpu-status-1.json").write_text("[]")
    events, summary = align_capture(tmp_path, 100)
    assert not events
    assert any(
        "invalid CPU stack frames" in issue for issue in summary["health_issues"]
    )
    assert any("status object" in issue for issue in summary["health_issues"])
