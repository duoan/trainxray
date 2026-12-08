"""Exact PID-scoped CUPTI external-correlation joins and CPU operator lanes."""

from __future__ import annotations

import json
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from typing import Any

from trainxray.compiler_sources import CompiledSourceLookup
from trainxray.symbols import describe_kernel


def _integer(value: Any) -> bool:
    return type(value) is int and value >= 0


def _read(path: Path, issues: list[str]) -> list[dict]:
    records = []
    try:
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                try:
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError("expected object")
                    records.append(record)
                except (ValueError, TypeError):
                    issues.append(f"{path.name}: invalid record at line {number}")
    except (OSError, UnicodeError) as exc:
        issues.append(f"{path.name}: cannot read: {exc}")
    return records


def _graph_sources(directory: Path, issues: list[str]):
    """Resolve exact clone edges lazily; unrelated unowned nodes are expected."""
    graph_pids: set[int] = set()
    sources: dict[tuple[int, int], int] = {}
    parents: dict[tuple[int, int], tuple[int, int]] = {}
    invalid: set[tuple[int, int]] = set()
    resolved: dict[tuple[int, int], int | None] = {}
    for path in sorted(directory.glob("graphnodes-*.jsonl")):
        try:
            pid = int(path.stem.split("-", 1)[1])
        except ValueError:
            issues.append(f"{path.name}: invalid PID")
            continue
        graph_pids.add(pid)
        for record in _read(path, issues):
            kind = record.get("kind")
            field = "external_id" if kind == "node" else "original_graph_node_id"
            if (
                kind not in {"node", "clone"}
                or record.get("pid", pid) != pid
                or not _integer(record.get("graph_node_id"))
                or record["graph_node_id"] == 0
                or not _integer(record.get(field))
                or (kind == "clone" and record[field] == 0)
            ):
                issues.append(f"{path.name}: invalid graph node schema")
                continue
            key = (pid, record["graph_node_id"])
            if kind == "node":
                if sources.get(key) and record[field] and sources[key] != record[field]:
                    invalid.add(key)
                    issues.append(
                        f"{path.name}: conflicting graph node source {key[1]}"
                    )
                if record[field] or key not in sources:
                    sources[key] = record[field]
            else:
                parent = (pid, record[field])
                if key in parents and parents[key] != parent:
                    invalid.add(key)
                    issues.append(f"{path.name}: conflicting graph clone {key[1]}")
                parents[key] = parent

    def resolve(pid: int, node: int) -> int | None:
        if pid not in graph_pids:
            return None
        key = (pid, node)
        path: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        value = None
        while key not in resolved:
            if key in invalid:
                break
            if key in seen:
                issues.append(f"PID {pid}: graph clone cycle at node {key[1]}")
                break
            seen.add(key)
            path.append(key)
            if key in parents:
                key = parents[key]
            elif key in sources:
                value = sources[key] or None
                break
            else:
                # CREATED nodes without an active wrapper are intentionally
                # absent from native source output. Clone chains may end there.
                # That is a coverage gap, not evidence of damaged data.
                break
        else:
            value = resolved[key]
        for item in reversed(path):
            if sources.get(item) and value is not None and sources[item] != value:
                issues.append(
                    f"PID {pid}: conflicting graph clone/source at node {item[1]}"
                )
                value = None
            resolved[item] = value
        return value

    return resolve, graph_pids


def _busy(intervals: dict) -> float:
    total = 0.0
    for ranges in intervals.values():
        end = None
        for start, stop in sorted(ranges):
            total += max(0, stop - max(start, end if end is not None else start))
            end = max(stop, end if end is not None else stop)
    # Trace events use microseconds.
    return total / 1000


def enrich_capture(directory: Path, trace_events: list[dict], origin: int) -> dict:
    """Enrich kernels in place, returning explicit join coverage and diagnostics.

    Only (native PID, correlation ID) -> external ID -> operator ID is causal
    evidence. Clock-aligned CPU lanes do not establish an operator/GPU match.
    """
    directory = Path(directory)
    issues: list[str] = []
    graph_source, graph_source_pids = _graph_sources(directory, issues)
    operators: dict[tuple[int, int], dict] = {}
    external: dict[tuple[int, int], int] = {}
    conflicts: set[tuple[int, int]] = set()
    clocks: dict[int, list[dict]] = {}
    module_records: list[dict] = []
    compiled_lookups: dict[int, CompiledSourceLookup] = {}
    for path in sorted(directory.glob("markers-*.jsonl")):
        try:
            pid = int(path.stem.split("-", 1)[1])
        except ValueError:
            issues.append(f"{path.name}: invalid PID")
            continue
        anchors = []
        for record in _read(path, issues):
            kind = record.get("kind")
            if kind == "clock":
                if all(
                    _integer(record.get(k))
                    for k in ("cupti_ns", "realtime_ns", "uncertainty_ns")
                ):
                    anchors.append(record)
                else:
                    issues.append(f"{path.name}: invalid clock schema")
            elif kind == "external" or (
                "correlation" in record and "external_id" in record
            ):
                if not all(
                    _integer(record.get(k)) for k in ("correlation", "external_id")
                ):
                    issues.append(f"{path.name}: invalid external correlation schema")
                    continue
                key = (pid, record["correlation"])
                if key in external and external[key] != record["external_id"]:
                    conflicts.add(key)
                    issues.append(f"{path.name}: conflicting correlation {key[1]}")
                external[key] = record["external_id"]
        clocks[pid] = sorted(anchors, key=lambda r: r["realtime_ns"])
    for key in conflicts:
        external.pop(key, None)

    for prefix in ("operators", "modules"):
        for path in sorted(directory.glob(f"{prefix}-*.jsonl")):
            try:
                pid = int(path.stem.split("-", 1)[1])
            except ValueError:
                issues.append(f"{path.name}: invalid PID")
                continue
            for record in _read(path, issues):
                is_operator = prefix == "operators" and record.get("kind") != "module"
                if (
                    record.get("pid", pid) != pid
                    or not all(
                        _integer(record.get(k)) for k in ("start_ns", "end_ns", "tid")
                    )
                    or record["end_ns"] < record["start_ns"]
                    or (
                        is_operator
                        and (
                            not _integer(record.get("id"))
                            or record["id"] < (1 << 40)
                            or not isinstance(record.get("name"), str)
                        )
                    )
                ):
                    issues.append(f"{path.name}: invalid {prefix} schema")
                    continue
                record["pid"] = pid
                if is_operator and str(record.get("execution", "")).startswith(
                    "compiled "
                ):
                    record = dict(record)
                    source_fields = (
                        "module_path",
                        "module_type",
                        "source_nodes",
                        "comment_source_nodes",
                        "original_aten",
                        "aot_id",
                        "provenance_handle",
                        "provenance_mapping_files",
                        "source_status",
                        "module_origin_status",
                        "module_candidates",
                        "origin_nodes",
                        "codegen_origin_nodes",
                        "source_module_invocation",
                        "source_module_invocations",
                        "seq_nr",
                    )
                    captured = {key: record.get(key) for key in source_fields}
                    record["capture_source_metadata"] = captured
                    generated = record.get("generated_source")
                    metadata = {
                        "source_status": "source_unavailable",
                        "module_origin_status": "unavailable",
                        "module_path": None,
                        "module_type": None,
                        "source_nodes": [],
                        "provenance_handle": None,
                        "provenance_mapping_files": [],
                        "aot_id": [],
                    }
                    if (
                        isinstance(generated, dict)
                        and isinstance(generated.get("filename"), str)
                        and _integer(generated.get("line"))
                        and generated["line"] > 0
                    ):
                        if pid not in compiled_lookups:
                            compiled_lookups[pid] = CompiledSourceLookup(directory, pid)
                        metadata = compiled_lookups[pid].resolve(
                            generated["filename"], generated["line"]
                        )
                    record["offline_source_status"] = metadata.get("source_status")
                    # Captured authoritative evidence remains valid when its
                    # source cache has disappeared. Broad historical comments
                    # never preserve a guessed module owner.
                    if str(metadata.get("source_status", "")).startswith(
                        "authoritative_"
                    ) or not str(captured.get("source_status", "")).startswith(
                        "authoritative_"
                    ):
                        record.update(metadata)
                for key in ("module_path", "module_type"):
                    if not isinstance(record.get(key, ""), str):
                        record[key] = None
                if is_operator:
                    key = (pid, record["id"])
                    if key in operators:
                        issues.append(f"{path.name}: duplicate operator ID {key[1]}")
                        # An ambiguous operator ID must never supply exact attribution.
                        operators[key]["_ambiguous"] = True
                    else:
                        operators[key] = record
                else:
                    module_records.append(record)

    op_groups: dict[tuple, dict] = {}
    module_groups: dict[tuple, dict] = {}
    op_ranges: dict[tuple, dict] = defaultdict(lambda: defaultdict(list))
    module_ranges: dict[tuple, dict] = defaultdict(lambda: defaultdict(list))
    for op in operators.values():
        key = (op["name"], op.get("module_path", ""), op.get("module_type", ""))
        group = op_groups.setdefault(
            key,
            dict(
                name=key[0],
                module_path=key[1],
                module_type=key[2],
                count=0,
                cpu_ms=0.0,
                kernel_count=0,
                estimated_flops=0,
                known_flop_operator_count=0,
                estimated_tensor_bytes=0,
                known_tensor_bytes_operator_count=0,
            ),
        )
        group["count"] += 1
        group["cpu_ms"] += (op["end_ns"] - op["start_ns"]) / 1e6
        if _integer(op.get("estimated_flops")):
            group["estimated_flops"] += op["estimated_flops"]
            group["known_flop_operator_count"] += 1
        if _integer(op.get("estimated_tensor_bytes")):
            group["estimated_tensor_bytes"] += op["estimated_tensor_bytes"]
            group["known_tensor_bytes_operator_count"] += 1
    for record in module_records:
        key = (record.get("module_path", ""), record.get("module_type", ""))
        group = module_groups.setdefault(
            key,
            dict(
                module_path=key[0],
                module_type=key[1],
                count=0,
                cpu_ms=0.0,
                kernel_count=0,
            ),
        )
        group["count"] += 1
        group["cpu_ms"] += (record["end_ns"] - record["start_ns"]) / 1e6

    metadata = {}
    kernel_count = matched = module_matched = direct_matched = graph_matched = 0
    graph_source_missing = 0
    graph_groups: set[tuple] = set()
    matched_by_group: dict[tuple, set[tuple[int, int]]] = defaultdict(set)
    matched_ops: set[tuple[int, int]] = set()
    for event in trace_events:
        if (
            event.get("cat") not in {"kernel", "runtime", "driver"}
            or event.get("ph") != "X"
        ):
            continue
        is_kernel = event["cat"] == "kernel"
        args = event.setdefault("args", {})
        if is_kernel:
            kernel_count += 1
            raw = args.get("raw_name", event.get("name", ""))
            if not isinstance(raw, str):
                raw = str(raw)
            if raw not in metadata:
                metadata[raw] = describe_kernel(raw)
            description = metadata[raw]
            event["name"] = description["display_name"]
            args.update(
                raw_name=raw,
                demangled_name=description["demangled_name"],
                kernel_description=description,
            )
        pid = args.get("pid")
        external_id = external.get((pid, args.get("correlation")))
        op = (
            operators.get((pid, external_id))
            if isinstance(pid, int) and external_id is not None
            else None
        )
        from_graph = False
        if (
            is_kernel
            and (op is None or op.get("_ambiguous"))
            and _integer(pid)
            and _integer(args.get("graph_node_id"))
            and args["graph_node_id"] > 0
        ):
            external_id = graph_source(pid, args["graph_node_id"])
            from_graph = external_id is not None
            if not from_graph and pid in graph_source_pids:
                graph_source_missing += 1
            op = operators.get((pid, external_id)) if external_id is not None else None
        if op is None or op.get("_ambiguous"):
            args.update(attribution_method="unmatched", confidence="unavailable")
            continue
        source = {key: value for key, value in op.items() if not key.startswith("_")}
        if from_graph:
            source["captured_in_cuda_graph"] = True
            args["captured_operator"] = source
            args["runtime_ownership_note"] = (
                "Exact CUDA graph node capture source; this operator record describes "
                "the captured call, not a new CPU operator invocation during replay."
            )
        args.update(
            operator=source,
            module_path=op.get("module_path", ""),
            input_tensors=op.get("input_tensors", []),
            output_tensors=op.get("output_tensors", []),
            stack=op.get("stack", []),
            attribution_method="CUPTI CUDA graph node capture source"
            if from_graph
            else "CUPTI external correlation",
            confidence="graph_node_source" if from_graph else "exact",
        )
        if not is_kernel:
            continue
        matched += 1
        matched_ops.add((op["pid"], op["id"]))
        key = (op["name"], op.get("module_path", ""), op.get("module_type", ""))
        op_groups[key]["kernel_count"] += 1
        if from_graph:
            graph_matched += 1
            graph_groups.add(key)
        else:
            direct_matched += 1
        matched_by_group[key].add((op["pid"], op["id"]))
        interval = (event["ts"], event["ts"] + event["dur"])
        device_key = (pid, args.get("device"))
        op_ranges[key][device_key].append(interval)
        module_key = key[1:]
        if module_key[0] is not None and (module_key[0] or module_key[1]):
            module_matched += 1
            group = module_groups.setdefault(
                module_key,
                dict(
                    module_path=module_key[0],
                    module_type=module_key[1],
                    count=0,
                    cpu_ms=0.0,
                    kernel_count=0,
                ),
            )
            group["kernel_count"] += 1
            module_ranges[module_key][device_key].append(interval)

    # CPU clocks are converted once per span using the nearest paired anchor.
    clock_times = {
        pid: [a["realtime_ns"] for a in anchors] for pid, anchors in clocks.items()
    }
    cpu_pids: set[int] = set()
    missing_clocks: set[int] = set()
    for category, records in (
        ("operator", operators.values()),
        ("module", module_records),
    ):
        for record in records:
            pid = record["pid"]
            anchors = clocks.get(pid, [])
            if not anchors:
                missing_clocks.add(pid)
                continue
            stamp = record["start_ns"]
            index = bisect_left(clock_times[pid], stamp)
            anchor = min(
                anchors[max(0, index - 1) : index + 1],
                key=lambda a: abs(a["realtime_ns"] - stamp),
            )
            start = stamp + anchor["cupti_ns"] - anchor["realtime_ns"]
            args = {
                key: value for key, value in record.items() if not key.startswith("_")
            }
            args.update(
                clock_uncertainty_ns=anchor["uncertainty_ns"], clock_domain="CUPTI"
            )
            trace_events.append(
                dict(
                    ph="X",
                    cat=category,
                    name=record.get("name", record.get("module_path", "module")),
                    pid=2_000_000 + pid,
                    tid=record["tid"],
                    ts=(start - origin) / 1000,
                    dur=(record["end_ns"] - stamp) / 1000,
                    args=args,
                )
            )
            cpu_pids.add(pid)
    for pid in sorted(cpu_pids):
        trace_events.append(
            dict(
                ph="M",
                name="process_name",
                pid=2_000_000 + pid,
                args={"name": f"PID {pid} operators and modules"},
            )
        )
    issues.extend(
        f"PID {pid}: no clock calibration; operator/module CPU spans omitted"
        for pid in sorted(missing_clocks)
    )
    for key, group in op_groups.items():
        group["gpu_busy_ms"] = _busy(op_ranges[key])
        group["matched_operator_count"] = len(matched_by_group[key])
        group["estimated_tflops"] = (
            group["estimated_flops"] / (group["gpu_busy_ms"] * 1e9)
            if group["known_flop_operator_count"] == group["count"]
            and group["matched_operator_count"] == group["count"]
            and group["gpu_busy_ms"] > 0
            and key not in graph_groups
            else None
        )
        group["graph_node_source_present"] = key in graph_groups
        group["estimate_scope"] = (
            "FLOPs and logical input/output tensor bytes are operator estimates; "
            "bytes are not memory traffic. TFLOP/s uses attributed GPU interval unions "
            "only when every call has known FLOPs and matched kernels; not a measured hardware metric. "
            "TFLOP/s is unavailable for graph source groups because captured call counts are not replay invocation counts."
        )
    for key, group in module_groups.items():
        group["gpu_busy_ms"] = _busy(module_ranges[key])
    stats = sorted(
        op_groups.values(),
        key=lambda row: (-row["gpu_busy_ms"], row["name"], row["module_path"] or ""),
    )
    coverage = dict(
        kernel_count=kernel_count,
        matched_kernel_count=matched,
        unmatched_kernel_count=kernel_count - matched,
        matched_kernel_fraction=matched / kernel_count if kernel_count else 0.0,
        direct_exact_kernel_count=direct_matched,
        direct_exact_kernel_fraction=direct_matched / kernel_count
        if kernel_count
        else 0.0,
        graph_node_source_kernel_count=graph_matched,
        graph_node_source_missing_kernel_count=graph_source_missing,
        graph_node_source_kernel_fraction=graph_matched / kernel_count
        if kernel_count
        else 0.0,
        module_attributed_kernel_count=module_matched,
        module_unattributed_kernel_count=kernel_count - module_matched,
        module_attributed_kernel_fraction=module_matched / kernel_count
        if kernel_count
        else 0.0,
        operator_count=len(operators),
        operators_with_kernels=len(matched_ops),
        operators_without_kernels=len(operators) - len(matched_ops),
    )
    return dict(
        coverage=coverage,
        matched_kernel_count=matched,
        unmatched_kernel_count=kernel_count - matched,
        direct_exact_kernel_count=direct_matched,
        graph_node_source_kernel_count=graph_matched,
        operator_stats=stats,
        module_stats=sorted(module_groups.values(), key=lambda r: -r["gpu_busy_ms"]),
        kernel_metadata=metadata,
        top_bottlenecks=stats[:20],
        health_issues=issues,
        limitations=[
            "Direct attribution requires exact same-PID CUPTI external correlation; graph replay source uses exact captured node IDs and clone edges, not replay CPU invocation ownership.",
            "GPU busy time unions overlapping kernel intervals per PID/device; sums across devices represent device time, not elapsed wall time.",
            "CPU operator/module durations can nest and overlap; summed CPU time is not exclusive time.",
            "Bottlenecks rank observed attributed GPU busy time; these durations do not measure occupancy, utilization, or prove a resource bottleneck.",
        ],
    )
