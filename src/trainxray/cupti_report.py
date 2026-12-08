"""Export native CUPTI JSONL without conflating overlapping work with utilization.

All gaps are internal to the first/last observed GPU activity on one device.
They exclude capture edges and say nothing about whole-run utilization or occupancy.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from typing import Any

GPU_KINDS = {"kernel", "memcpy", "memset"}
API_KINDS = {"driver", "runtime", "synchronization"}


def _union(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _percentile(values: list[int], fraction: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    low, high = math.floor(index), math.ceil(index)
    return (ordered[low] + (ordered[high] - ordered[low]) * (index - low)) / 1e6


def _coverage_index(
    intervals: list[tuple[int, int]],
) -> tuple[list[int], list[int], list[int]]:
    """Index disjoint intervals for logarithmic cumulative-coverage queries."""
    merged = _union(intervals)
    prefix = [0]
    for start, end in merged:
        prefix.append(prefix[-1] + end - start)
    return [start for start, _ in merged], [end for _, end in merged], prefix


def _covered_before(
    index: tuple[list[int], list[int], list[int]], timestamp: int
) -> int:
    starts, ends, prefix = index
    position = bisect_right(starts, timestamp) - 1
    if position < 0:
        return 0
    return prefix[position] + min(timestamp, ends[position]) - starts[position]


def _integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _validate_event(event: Any, pid: int) -> bool:
    if not isinstance(event, dict):
        return False
    if event.get("kind") not in GPU_KINDS | API_KINDS:
        return False
    if not isinstance(event.get("name"), str) or event.get("pid") != pid:
        return False
    if not all(_integer(event.get(key)) for key in ("pid", "start_ns", "end_ns")):
        return False
    if event["end_ns"] < event["start_ns"]:
        return False
    if event["kind"] in GPU_KINDS:
        fields = ("device", "context", "stream", "correlation")
    elif event["kind"] == "synchronization":
        fields = ("context", "stream", "correlation")
        if "tid" in event and not _integer(event["tid"]):
            return False
    else:
        fields = ("tid", "correlation")
    return all(_integer(event.get(key)) for key in fields)


def export_capture(capture_dir: Path) -> dict[str, Any]:
    """Write trace.json/summary.json and return summary, retaining unhealthy evidence.

    ``valid_complete`` requires healthy native status for every file and at least
    one GPU record. When capture.json exists, the workload must have exited zero.
    Malformed/truncated records are skipped and make the report incomplete.
    """
    capture_dir = Path(capture_dir)
    issues: list[str] = []
    events: list[dict[str, Any]] = []
    statuses: list[dict[str, Any]] = []
    paths = sorted(
        set(capture_dir.glob("events-*.jsonl"))
        | set(capture_dir.glob("status-*.json"))
        | set(capture_dir.glob("aggregate-*.json"))
    )
    pids: set[int] = set()
    aggregates: list[dict[str, Any]] = []
    aggregate_by_pid: dict[int, dict[str, Any]] = {}
    for path in paths:
        try:
            pids.add(int(path.stem.split("-", 1)[1]))
        except ValueError:
            issues.append(f"unrecognized capture file: {path.name}")
    if not pids:
        issues.append("no native capture files")
    for pid in sorted(pids):
        event_path = capture_dir / f"events-{pid}.jsonl"
        status_path = capture_dir / f"status-{pid}.json"
        aggregate_path = capture_dir / f"aggregate-{pid}.json"
        agg: dict[str, Any] | None = None
        if aggregate_path.exists():
            try:
                loaded_agg = json.loads(aggregate_path.read_text(encoding="utf-8"))
                if not isinstance(loaded_agg, dict):
                    raise ValueError("aggregate must be an object")
                agg = loaded_agg
                aggregates.append(agg)
                aggregate_by_pid[pid] = agg
            except (ValueError, OSError, UnicodeError) as exc:
                issues.append(f"PID {pid}: invalid aggregate: {exc}")
        record_count = 0
        if not event_path.exists():
            if agg is None:
                issues.append(f"PID {pid}: missing events file")
        else:
            try:
                with event_path.open(encoding="utf-8") as handle:
                    for number, line in enumerate(handle, 1):
                        try:
                            event = json.loads(line)
                            if not _validate_event(event, pid):
                                raise ValueError("invalid event schema")
                        except (ValueError, TypeError):
                            issues.append(f"PID {pid}: invalid event at line {number}")
                            continue
                        events.append(event)
                        record_count += 1
            except (OSError, UnicodeError) as exc:
                issues.append(f"PID {pid}: cannot read events: {exc}")
        if not status_path.exists():
            issues.append(f"PID {pid}: missing status file")
            continue
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if not isinstance(status, dict):
                raise ValueError("status must be an object")
        except (ValueError, OSError, UnicodeError) as exc:
            issues.append(f"PID {pid}: invalid status: {exc}")
            continue
        statuses.append({"pid": pid, "status": status})
        for field in ("initialized", "finished"):
            if status.get(field) is not True:
                issues.append(f"PID {pid}: {field} is not true")
        for field in ("dropped_records", "buffer_starvation", "parse_errors"):
            if not _integer(status.get(field)) or status[field] != 0:
                issues.append(f"PID {pid}: {field}={status.get(field)!r}")
        if not _integer(status.get("cupti_version")) or status["cupti_version"] == 0:
            issues.append(f"PID {pid}: missing or invalid cupti_version")
        if status.get("error") != "":
            issues.append(f"PID {pid}: native error={status.get('error')!r}")
        if agg is not None:
            if not _integer(status.get("records_written")) or status[
                "records_written"
            ] != agg.get("records_seen"):
                issues.append(
                    f"PID {pid}: records_written does not match aggregate records_seen"
                )
        elif (
            not _integer(status.get("records_written"))
            or status["records_written"] != record_count
        ):
            issues.append(
                f"PID {pid}: records_written does not match readable records ({record_count})"
            )

    native_complete = not issues
    manifest_path = capture_dir / "capture.json"
    workload_returncode = None
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                manifest = {}
                raise ValueError("capture manifest must be an object")
            workload_returncode = manifest.get("returncode")
            if type(workload_returncode) is not int or workload_returncode != 0:
                issues.append(
                    f"workload returncode={workload_returncode!r}; capture failed or unfinished"
                )
        except (ValueError, OSError, UnicodeError) as exc:
            issues.append(f"invalid capture manifest: {exc}")

    origin = min((e["start_ns"] for e in events), default=0)
    trace_events: list[dict[str, Any]] = []
    from trainxray.distributed import rank_identities

    identities = rank_identities(capture_dir)
    rank_of = {
        pid: ident["rank"]
        for pid, ident in identities.items()
        if ident["rank"] is not None
    }

    def rank_suffix(pid: int) -> str:
        return f" · rank {rank_of[pid]}" if pid in rank_of else ""

    lanes: set[tuple[str, str]] = set()
    gpu: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    gpu_by_pid: dict[int, list[tuple[int, int]]] = defaultdict(list)
    kernels: dict[tuple[int, int, int, str], list[int]] = defaultdict(list)
    sync_events: list[dict[str, Any]] = []
    for event in events:
        pid, kind = event["pid"], event["kind"]
        start, end = event["start_ns"], event["end_ns"]
        if kind in GPU_KINDS:
            process = f"PID {pid} GPU {event['device']}{rank_suffix(pid)}"
            lane = f"context {event['context']} stream {event['stream']}"
            gpu[(pid, event["device"])].append((start, end))
            gpu_by_pid[pid].append((start, end))
            if kind == "kernel":
                kernels[(pid, event["device"], event["stream"], event["name"])].append(
                    end - start
                )
        else:
            process = f"PID {pid} CPU{rank_suffix(pid)}"
            lane = (
                f"thread {event['tid']}"
                if "tid" in event
                else "synchronization (thread unavailable)"
            )
            if kind == "synchronization" or "synchroniz" in event["name"].lower():
                sync_events.append(event)
        lanes.add((process, lane))
        trace_events.append(
            {
                "ph": "X",
                "cat": kind,
                "name": event["name"],
                "pid": process,
                "tid": lane,
                "ts": (start - origin) / 1000,
                "dur": (end - start) / 1000,
                "args": {
                    key: value
                    for key, value in event.items()
                    if key not in {"kind", "name", "start_ns", "end_ns"}
                },
            }
        )

    # Chrome's pid/tid identifiers are numeric. Metadata carries the readable
    # original PID/device/context/stream labels; event args preserve native IDs.
    def process_order(name: str) -> tuple[int, str]:
        rank = name.rsplit("· rank ", 1)[1] if "· rank " in name else ""
        return (int(rank) if rank.isdigit() else 1 << 30, name)

    process_ids = {
        name: index
        for index, name in enumerate(
            sorted({p for p, _ in lanes}, key=process_order), 1
        )
    }
    lane_ids = {key: index for index, key in enumerate(sorted(lanes), 1)}
    for trace_event in trace_events:
        process, lane = trace_event["pid"], trace_event["tid"]
        trace_event["pid"] = process_ids[process]
        trace_event["tid"] = lane_ids[(process, lane)]
    for process, process_id in process_ids.items():
        trace_events.append(
            {
                "ph": "M",
                "name": "process_name",
                "pid": process_id,
                "args": {"name": process},
            }
        )
    for process, lane in sorted(lanes):
        trace_events.append(
            {
                "ph": "M",
                "name": "thread_name",
                "pid": process_ids[process],
                "tid": lane_ids[(process, lane)],
                "args": {"name": lane},
            }
        )
    devices = []
    for (pid, device), intervals in sorted(gpu.items()):
        merged = _union(intervals)
        devices.append(
            {
                "pid": pid,
                "device": device,
                "start_ns": merged[0][0],
                "end_ns": merged[-1][1],
                "busy_ms": sum(end - start for start, end in merged) / 1e6,
                "activity_span_ms": (merged[-1][1] - merged[0][0]) / 1e6,
                "gaps": [
                    {
                        "start_ns": left[1],
                        "end_ns": right[0],
                        "duration_ms": (right[0] - left[1]) / 1e6,
                    }
                    for left, right in zip(merged, merged[1:])
                ],
            }
        )
    kernel_stats = [
        {
            "pid": pid,
            "device": device,
            "stream": stream,
            "name": name,
            "count": len(durations),
            "p50_ms": _percentile(durations, 0.5),
            "p99_ms": _percentile(durations, 0.99),
            "total_ms": sum(durations) / 1e6,
        }
        for (pid, device, stream, name), durations in sorted(kernels.items())
    ]
    coverage_by_pid = {
        pid: _coverage_index(intervals) for pid, intervals in gpu_by_pid.items()
    }
    empty_coverage = ([], [], [0])
    sync_stats = []
    for event in sync_events:
        start, end = event["start_ns"], event["end_ns"]
        coverage = coverage_by_pid.get(event["pid"], empty_coverage)
        overlap = _covered_before(coverage, end) - _covered_before(coverage, start)
        sync_stats.append(
            {
                "pid": event["pid"],
                "tid": event.get("tid"),
                "name": event["name"],
                "kind": event["kind"],
                "start_ns": start,
                "end_ns": end,
                "wait_ms": (end - start) / 1e6,
                "gpu_overlap_ms": overlap / 1e6,
                "without_gpu_overlap_ms": (end - start - overlap) / 1e6,
                "gpu_scope": "same PID, all captured devices",
            }
        )
    flight_mode = bool(aggregates)
    triggers: list[dict[str, Any]] = []
    for tpath in sorted(capture_dir.glob("triggers-*.jsonl")):
        try:
            for line in tpath.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    triggers.append(json.loads(line))
        except (ValueError, OSError, UnicodeError) as exc:
            issues.append(f"invalid triggers file {tpath.name}: {exc}")

    online_steps: list[dict[str, Any]] = []
    for spath in sorted(capture_dir.glob("steps-*.jsonl")):
        try:
            for line in spath.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    online_steps.append(json.loads(line))
        except (ValueError, OSError, UnicodeError) as exc:
            issues.append(f"invalid steps file {spath.name}: {exc}")

    agg_gpu_present = any(
        (d.get("busy_ms") or 0) > 0
        for a in aggregates
        for d in (a.get("gpu_devices") or [])
        if isinstance(d, dict)
    ) or any(int((a.get("counts") or {}).get("kernel") or 0) > 0 for a in aggregates)
    gpu_present = bool(gpu) or agg_gpu_present

    if flight_mode:
        merged_devices: list[dict[str, Any]] = []
        merged_kernels: list[dict[str, Any]] = []
        for agg in aggregates:
            merged_devices.extend(agg.get("gpu_devices") or [])
            merged_kernels.extend(agg.get("kernel_stats") or [])
        devices = merged_devices
        kernel_stats = sorted(
            merged_kernels,
            key=lambda k: float(k.get("total_ms") or 0.0),
            reverse=True,
        )[:200]
        event_count = sum(int(a.get("records_seen") or 0) for a in aggregates)
    else:
        event_count = len(events)

    summary: dict[str, Any] = {
        "mode": "flight" if flight_mode else "full",
        "valid_complete": not issues and gpu_present,
        "native_complete": native_complete,
        "workload_returncode": workload_returncode,
        "capture_manifest_present": manifest_path.exists(),
        "gpu_activity_present": gpu_present,
        "capture_state": "incomplete"
        if issues
        else "complete"
        if gpu_present
        else "no_gpu_activity",
        "health_issues": issues,
        "native_status": statuses,
        "event_count": event_count,
        "timestamp_origin_ns": origin,
        "gpu_devices": devices,
        "kernel_stats": kernel_stats,
        "synchronization_stats": sync_stats,
        "limitations": [
            "GPU busy time is an interval union, not utilization or occupancy.",
            "Gaps cover only internal gaps in each device's observed activity span; capture edges are excluded.",
            "Synchronization wait_ms is recorded API/activity duration, not a measurement of CPU scheduling or GPU idle time.",
            "GPU overlap covers the same PID across all captured devices; context and dependency attribution is unavailable.",
            "Workload exit status is verified when capture.json is present; native-only exports cannot verify it.",
            "Kernel KDE and temporal drift are bounded local estimates, not the ARGUS cross-rank production detector.",
        ],
    }
    if flight_mode:
        summary["dumps_written"] = sum(
            int(a.get("dumps_written") or 0) for a in aggregates
        )
        summary["triggers"] = triggers
        summary["sync_wait_ms"] = sum(
            float(a.get("sync_wait_ms") or 0.0) for a in aggregates
        )
        if online_steps:
            import statistics

            durations = [
                float(s["duration_ms"])
                for s in online_steps
                if isinstance(s.get("duration_ms"), (int, float))
            ]
            stragglers = [s for s in online_steps if s.get("is_straggler")]
            med = float(statistics.median(durations)) if durations else 0.0
            mad = (
                float(statistics.median([abs(x - med) for x in durations]))
                if durations
                else 0.0
            )
            summary["online_steps"] = {
                "count": len(online_steps),
                "median_ms": med,
                "mad_ms": mad,
                "straggler_count": len(stragglers),
                "straggler_steps": stragglers[:50],
            }
    from trainxray.aligned import align_capture

    aligned_events, layer_summary = align_capture(capture_dir, origin)
    trace_events.extend(aligned_events)
    device_coverage = {key: _coverage_index(value) for key, value in gpu.items()}
    kernel_starts: dict[tuple[int, int], list[int]] = defaultdict(list)
    for event in events:
        if event["kind"] == "kernel":
            kernel_starts[(event["pid"], event["device"])].append(event["start_ns"])
    for starts in kernel_starts.values():
        starts.sort()
    for interval in layer_summary["semantic_intervals"]:
        if interval["timing"] != "GPU stream boundaries":
            continue
        key = (interval["pid"], interval["device"])
        coverage = device_coverage.get(key, empty_coverage)
        start, end = interval["start_ns"], interval["end_ns"]
        busy = _covered_before(coverage, end) - _covered_before(coverage, start)
        interval["device_busy_ms"] = busy / 1e6
        interval["device_without_observed_activity_ms"] = (
            max(0, end - start - busy) / 1e6
        )
        starts = kernel_starts.get(key, [])
        interval["kernel_start_count"] = bisect_left(starts, end) - bisect_left(
            starts, start
        )
        interval["coverage_scope"] = (
            "same PID/device, all streams; temporal association, not causal attribution"
        )
    summary["layers"] = layer_summary
    from trainxray.distributions import kernel_distributions

    summary["kernel_distributions"] = kernel_distributions(events)
    agent_path = capture_dir / "agent-summary.json"
    if agent_path.exists():
        try:
            agent_summary = json.loads(agent_path.read_text(encoding="utf-8"))
            summary["agent"] = {
                key: agent_summary.get(key)
                for key in (
                    "processes",
                    "messages",
                    "invalid_messages",
                    "windows_closed",
                    "kernel_groups",
                    "cross_process_scores",
                    "anomaly_counts",
                    "recent_anomalies",
                    "triggers_sent",
                )
            }
        except (ValueError, OSError, UnicodeError) as exc:
            summary["health_issues"].append(f"invalid agent summary: {exc}")
    if len(identities) >= 2 or len(list(capture_dir.glob("steps-*.jsonl"))) >= 2:
        from trainxray.distributed import diagnose_capture, write_heatmap_html

        try:
            distributed = diagnose_capture(
                capture_dir,
                None if flight_mode else layer_summary["semantic_intervals"],
                events,
            )
            if distributed.get("present"):
                write_heatmap_html(distributed, capture_dir / "distributed.html")
                distributed.pop("heatmap", None)
            summary["distributed"] = distributed
        except Exception as exc:  # analysis must not invalidate the capture
            summary["health_issues"].append(f"distributed analysis failed: {exc!r}")
    from trainxray.windows import kernel_windows, read_native_windows

    if flight_mode:
        summary["kernel_windows"] = read_native_windows(
            sorted(capture_dir.glob("windows-*.jsonl")), issues
        )
    else:
        summary["kernel_windows"] = kernel_windows(events)
    if manifest_path.exists():
        layer_summary["requested"] = bool(manifest.get("layers", False))
    else:
        layer_summary["requested"] = False
    layer_summary["semantic_intervals_present"] = bool(
        layer_summary["semantic_intervals"]
    )
    layer_summary["cpu_stacks_present"] = any(
        e.get("cat") == "cpu_stack" for e in aligned_events
    )
    if layer_summary["requested"] and not flight_mode:
        for field in ("semantic_intervals_present", "cpu_stacks_present"):
            if not layer_summary[field]:
                layer_summary["health_issues"].append(
                    f"requested layer missing: {field}"
                )
    layer_summary["complete"] = bool(
        layer_summary["requested"]
        and not layer_summary["health_issues"]
        and (
            flight_mode
            or (
                bool(layer_summary["cpu_sampling"])
                and all(
                    s.get("state") == "complete" for s in layer_summary["cpu_sampling"]
                )
            )
        )
    )
    from trainxray.attribution import enrich_capture
    from trainxray.compiler import enrich_compiler

    summary["attribution"] = enrich_capture(capture_dir, trace_events, origin)
    summary["compiler_provenance"] = enrich_compiler(capture_dir, trace_events)
    coverage = summary["attribution"]["coverage"]
    kernels_with_source = [
        event for event in trace_events if event.get("cat") == "kernel"
    ]
    compiler_only = sum(
        bool(event["args"].get("compiler_provenance"))
        and not bool(event["args"].get("operator"))
        for event in kernels_with_source
    )
    any_source = sum(
        bool(event["args"].get("compiler_provenance") or event["args"].get("operator"))
        for event in kernels_with_source
    )
    coverage.update(
        compiler_source_only_kernel_count=compiler_only,
        any_source_kernel_count=any_source,
        any_source_kernel_fraction=any_source / len(kernels_with_source)
        if kernels_with_source
        else 0,
        unknown_source_kernel_count=len(kernels_with_source) - any_source,
    )
    for key, flag, present in (
        (
            "attribution",
            "operators",
            bool(summary["attribution"]["coverage"]["operator_count"]),
        ),
        (
            "compiler_provenance",
            "provenance",
            bool(summary["compiler_provenance"]["fx_nodes"])
            and summary["compiler_provenance"]["origin_symbol_count"] > 0,
        ),
    ):
        report = summary[key]
        report["requested"] = bool(manifest.get(flag, False))
        if report["requested"] and not present:
            report["health_issues"].append(
                f"requested {flag} metadata missing; capture the workload with the matching training integration"
            )
        report["complete"] = bool(
            report["requested"] and present and not report["health_issues"]
        )
    from trainxray.device_metrics import (
        device_condition,
        load_device_metrics,
        summarize_device_metrics,
    )
    from trainxray.launch_profile import export_launch_profile

    device_rows = load_device_metrics(capture_dir)
    if device_rows or manifest.get("hardware_profiling"):
        period = (manifest.get("device_metrics_period_ms") or 100) / 1000
        summary["device"] = {
            **summarize_device_metrics(device_rows, period),
            "hardware_profiling": manifest.get("hardware_profiling"),
            "error": manifest.get("device_metrics_error"),
        }
    if device_rows:
        # Explain detector findings by device state at the time.
        windows = summary.get("kernel_windows") or {}
        width = windows.get("window_ns")
        origin = windows.get("origin_ns")
        if width:
            for row in windows.get("window_ranking", []):
                start = row.get("start_ns")
                if start is None and origin is not None:
                    start = origin + row["window"] * width
                if start is not None:
                    row["device_condition"] = device_condition(
                        device_rows, start, start + width
                    )
        for episode in (summary.get("distributed") or {}).get("episodes", []):
            span = episode.get("span_ns")
            if span:
                episode["device_condition"] = device_condition(
                    device_rows, span[0], span[1]
                )
    if any(capture_dir.glob("memory-*.pickle")):
        from trainxray.memory import summarize_memory

        memory_issues: list[str] = []
        summary["memory"] = summarize_memory(capture_dir, memory_issues)
        summary["health_issues"].extend(memory_issues)
    from trainxray.nccl import summarize_nccl

    nccl_summary = summarize_nccl(capture_dir)
    if nccl_summary["present"] or (manifest.get("nccl_plugin") or {}).get("enabled"):
        nccl_summary["plugin"] = manifest.get("nccl_plugin")
        summary["nccl"] = nccl_summary
    if manifest.get("cpu_backend"):
        summary["cpu_backend"] = manifest["cpu_backend"]
    from trainxray.conflicts import read_conflicts

    conflicts = read_conflicts(capture_dir)
    if conflicts:
        summary["conflicts"] = conflicts[:50]
        if any(c["kind"] == "kineto_cuda_allowed" for c in conflicts):
            summary["health_issues"].append(
                "torch.profiler CUDA tracing ran during capture: CUPTI records lost while it ran"
            )
    launch_data: dict[str, Any] = {}
    summary["launch_stacks"] = export_launch_profile(
        capture_dir, events, bool(manifest.get("launch_stacks", False)), launch_data
    )
    if any(capture_dir.glob("compiled-modules-*.jsonl")):
        from trainxray.launch_profile import launch_sites
        from trainxray.static_provenance import load_static_origins, static_attribution

        static_issues: list[str] = []
        origins = load_static_origins(capture_dir, static_issues)
        sites = (
            launch_sites(
                launch_data["stacks_by_pid"],
                launch_data["kernel_stacks"],
                origins["files"],
            )
            if launch_data.get("kernel_stacks")
            else None
        )
        static = static_attribution(events, origins, sites)
        static["launch_sites_used"] = sites is not None
        static["issues"] = static_issues[:20]
        summary["static_provenance"] = static
    summary["analysis_complete"] = all(
        not summary[key]["requested"] or summary[key]["complete"]
        for key in ("attribution", "compiler_provenance", "launch_stacks")
    )
    if manifest.get("provenance") and summary["attribution"]["health_issues"]:
        summary["analysis_complete"] = False
    from trainxray.trace_format import compact_operator_references

    compact_operator_references(trace_events)
    summary["trace_operator_metadata"] = (
        "Full CPU operator records; kernel/API records reference exact PID:operator ID"
    )
    (capture_dir / "trace.json").write_text(
        json.dumps({"traceEvents": trace_events, "displayTimeUnit": "ms"}),
        encoding="utf-8",
    )
    (capture_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    from trainxray.perfetto_export import write_perfetto_trace
    from trainxray.timeline import write_timeline

    write_perfetto_trace(capture_dir, trace_events=trace_events, summary=summary)
    write_timeline(capture_dir)
    return summary
