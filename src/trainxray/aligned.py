"""Join independent observation layers in the CUPTI clock domain."""

from __future__ import annotations

import json
import statistics
from bisect import bisect_left
from pathlib import Path
from typing import Any


def _read(path: Path, issues: list[str]) -> list[dict[str, Any]]:
    result = []
    try:
        for number, line in enumerate(path.read_text().splitlines(), 1):
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("expected object")
                result.append(record)
            except ValueError as exc:
                issues.append(f"{path.name}:{number}: {exc}")
    except OSError as exc:
        issues.append(str(exc))
    return result


def _rank(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Robust within-process diagnostic ranking; compilation remains visible."""
    values = [row["duration_ms"] for row in rows if not row.get("incomplete")]
    if not values:
        return {"count": 0, "outliers": []}
    median = statistics.median(values)
    mad = statistics.median(abs(value - median) for value in values)
    threshold = median + max(6 * 1.4826 * mad, median * 0.2, 0.001)
    return {
        "count": len(values),
        "median_ms": median,
        "mad_ms": mad,
        "threshold_ms": threshold,
        "outliers": [
            row
            for row in rows
            if row["duration_ms"] > threshold and not row.get("incomplete")
        ],
    }


def align_capture(
    directory: Path, origin: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return Chrome events and layer diagnostics; never infer absent GPU markers."""
    issues: list[str] = []
    output: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    anchors_summary = []
    lane_ids: dict[tuple[int, str], int] = {}

    def append(
        pid: int,
        lane: str,
        name: str,
        kind: str,
        start: int,
        end: int,
        args: dict[str, Any],
        instant: bool = False,
    ):
        key = (pid, lane)
        if key not in lane_ids:
            # A separate numeric process namespace avoids native exporter IDs.
            lane_ids[key] = len(lane_ids) + 1
            output.append(
                {
                    "ph": "M",
                    "name": "process_name",
                    "pid": 1000000 + pid,
                    "args": {"name": f"PID {pid} aligned layers"},
                }
            )
            output.append(
                {
                    "ph": "M",
                    "name": "thread_name",
                    "pid": 1000000 + pid,
                    "tid": lane_ids[key],
                    "args": {"name": lane},
                }
            )
        output.append(
            {
                "ph": "i" if instant else "X",
                "s": "t",
                "pid": 1000000 + pid,
                "tid": lane_ids[key],
                "cat": kind,
                "name": name,
                "ts": (start - origin) / 1000,
                "dur": max(0, end - start) / 1000,
                "args": args,
            }
        )

    marker_paths = set(directory.glob("markers-*.jsonl"))
    for pattern in ("semantics-*.jsonl", "cpu-*.jsonl"):
        for sidecar in directory.glob(pattern):
            marker_paths.add(
                directory / f"markers-{sidecar.stem.split('-', 1)[1]}.jsonl"
            )
    for path in sorted(marker_paths):
        try:
            pid = int(path.stem.split("-", 1)[1])
        except ValueError:
            issues.append(f"{path.name}: invalid PID filename")
            continue
        records = []
        required = {
            "clock": ("cupti_ns", "realtime_ns", "uncertainty_ns"),
            "external": ("correlation", "external_id"),
            "cuda_event": (
                "correlation",
                "timestamp_ns",
                "device",
                "context",
                "stream",
            ),
        }
        for record in _read(path, issues):
            fields = required.get(str(record.get("kind")))
            if fields is None or not all(
                type(record.get(key)) is int and record[key] >= 0 for key in fields
            ):
                issues.append(f"{path.name}: invalid marker schema")
                continue
            records.append(record)
        anchors = sorted(
            (r for r in records if r.get("kind") == "clock"),
            key=lambda r: r["realtime_ns"],
        )
        if not anchors:
            issues.append(f"PID {pid}: no clock calibration; CPU layers omitted")
            continue
        anchor_times = [r["realtime_ns"] for r in anchors]
        max_uncertainty = max(r["uncertainty_ns"] for r in anchors)
        offsets = [r["cupti_ns"] - r["realtime_ns"] for r in anchors]
        anchors_summary.append(
            {
                "pid": pid,
                "anchors": len(anchors),
                "max_uncertainty_ns": max_uncertainty,
                "offset_range_ns": max(offsets) - min(offsets),
            }
        )

        def convert(stamp: int) -> tuple[int, int]:
            index = bisect_left(anchor_times, stamp)
            nearby = anchors[max(0, index - 1) : min(len(anchors), index + 1)]
            anchor = min(nearby, key=lambda r: abs(r["realtime_ns"] - stamp))
            return stamp + anchor["cupti_ns"] - anchor["realtime_ns"], anchor[
                "uncertainty_ns"
            ]

        external = {
            r["correlation"]: r["external_id"]
            for r in records
            if r.get("kind") == "external"
        }
        markers = {
            external[r["correlation"]]: r
            for r in records
            if r.get("kind") == "cuda_event"
            and r.get("timestamp_ns", 0) > 0
            and r["correlation"] in external
        }
        semantic_path = directory / f"semantics-{pid}.jsonl"
        if semantic_path.exists():
            for record in _read(semantic_path, issues):
                try:
                    start, uncertainty = convert(record["start_ns"])
                    end, end_uncertainty = convert(record["end_ns"])
                    if end < start or record["kind"] not in {"step", "phase"}:
                        raise ValueError("invalid semantic interval")
                    args = {
                        **record,
                        "calibration_uncertainty_ns": max(uncertainty, end_uncertainty),
                        "calibration_offset_range_ns": max(offsets) - min(offsets),
                        "calibration_anchor_distance_ns": min(
                            abs(record["start_ns"] - t) for t in anchor_times
                        ),
                        "clock_domain": "CUPTI",
                        "timing": "CPU submission",
                    }
                    append(
                        pid,
                        f"CPU {record['kind']} thread {record['tid']}",
                        record["name"],
                        record["kind"],
                        start,
                        end,
                        args,
                    )
                    row = {
                        "pid": pid,
                        "step": record["step"],
                        "name": record["name"],
                        "kind": record["kind"],
                        "timing": "CPU submission",
                        "start_ns": start,
                        "end_ns": end,
                        "duration_ms": (end - start) / 1e6,
                        "incomplete": record.get("incomplete", False),
                    }
                    rows.append(row)
                    begin = markers.get(record.get("begin_marker"))
                    finish = markers.get(record.get("end_marker"))
                    if (
                        begin
                        and finish
                        and finish["timestamp_ns"] >= begin["timestamp_ns"]
                    ):
                        if (begin["device"], begin["context"], begin["stream"]) != (
                            finish["device"],
                            finish["context"],
                            finish["stream"],
                        ):
                            raise ValueError("GPU marker device/stream mismatch")
                        gpu_args = {
                            **args,
                            "timing": "GPU stream boundaries",
                            "device": begin["device"],
                            "context": begin["context"],
                            "stream": begin["stream"],
                        }
                        append(
                            pid,
                            f"GPU {begin['device']} context {begin['context']} {record['kind']} stream {begin['stream']}",
                            record["name"],
                            "gpu_" + record["kind"],
                            begin["timestamp_ns"],
                            finish["timestamp_ns"],
                            gpu_args,
                        )
                        rows.append(
                            {
                                **row,
                                "timing": "GPU stream boundaries",
                                "device": begin["device"],
                                "context": begin["context"],
                                "stream": begin["stream"],
                                "start_ns": begin["timestamp_ns"],
                                "end_ns": finish["timestamp_ns"],
                                "duration_ms": (
                                    finish["timestamp_ns"] - begin["timestamp_ns"]
                                )
                                / 1e6,
                            }
                        )
                    else:
                        issues.append(
                            f"PID {pid} step {record['step']} {record['name']}: missing GPU boundary"
                        )
                except (KeyError, TypeError, ValueError) as exc:
                    issues.append(f"{semantic_path.name}: {exc}")
        cpu_path = directory / f"cpu-{pid}.jsonl"
        if cpu_path.exists():
            if not (directory / f"cpu-status-{pid}.json").exists():
                issues.append(f"PID {pid}: missing CPU sampling status")
            for sample in _read(cpu_path, issues):
                try:
                    midpoint, uncertainty = convert(
                        sample.get(
                            "timestamp_ns", (sample["start_ns"] + sample["end_ns"]) // 2
                        )
                    )
                    frames = sample["frames"]
                    if (
                        not isinstance(frames, list)
                        or not frames
                        or not all(
                            isinstance(frame, dict)
                            and isinstance(frame.get("name"), str)
                            for frame in frames
                        )
                    ):
                        raise ValueError("invalid CPU stack frames")
                    args = {
                        **sample,
                        "calibration_uncertainty_ns": uncertainty,
                        "sampling_uncertainty_ns": (
                            sample["end_ns"] - sample["start_ns"]
                        )
                        // 2,
                        "timing": "sampled CPU stack; bracket is collection uncertainty",
                    }
                    append(
                        pid,
                        f"CPU stack {sample.get('tid_source', 'unknown')} thread {sample['tid']}",
                        frames[0].get("name", "CPU stack") if frames else "CPU stack",
                        "cpu_stack",
                        midpoint,
                        midpoint,
                        args,
                        instant=True,
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    issues.append(f"{cpu_path.name}: {exc}")
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        group = f"PID {row['pid']} {row['timing']} " + (
            "steps" if row["kind"] == "step" else row["name"]
        )
        groups.setdefault(group, []).append(row)
    cpu_status = []
    for path in sorted(directory.glob("cpu-status-*.json")):
        try:
            status = json.loads(path.read_text())
            if not isinstance(status, dict) or status.get("state") not in {
                "complete",
                "partial",
                "failed",
            }:
                raise ValueError("invalid CPU sampling status object")
            cpu_status.append(status)
        except (ValueError, OSError) as exc:
            issues.append(f"{path.name}: {exc}")
    return output, {
        "clock_calibration": anchors_summary,
        "health_issues": issues,
        "semantic_intervals": rows,
        "iteration_phase_diagnostics": {
            key: _rank(value) for key, value in groups.items()
        },
        "cpu_sampling": cpu_status,
        "method": "Local temporal median/MAD ranking; includes compilation and evaluation; no cross-rank inference.",
    }
