"""Export captures as compact Perfetto protobuf traces (.pftrace.gz).

Zero external protobuf dependencies: encodes Perfetto's wire format directly for
TrackDescriptor hierarchies, interned TrackEvents, CPU->GPU causal flows,
GPU concurrency counter tracks, and native PerfSample CPU stack flamegraphs.
"""

from __future__ import annotations

import gzip
import json
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any

# Protobuf wire types
_WIRE_VARINT = 0
_WIRE_FIXED64 = 1
_WIRE_LEN = 2

# TracePacket.SequenceFlags
_SEQ_INCREMENTAL_STATE_CLEARED = 1
_SEQ_NEEDS_INCREMENTAL_STATE = 2

# TrackEvent.Type
_TYPE_SLICE_BEGIN = 1
_TYPE_SLICE_END = 2
_TYPE_INSTANT = 3
_TYPE_COUNTER = 4

# TrackDescriptor.ChildTracksOrdering
_ORDER_EXPLICIT = 3

# CounterDescriptor.Unit
_UNIT_COUNT = 2

_GPU_CATS = {"kernel", "memcpy", "memset"}
_API_CATS = {"runtime", "driver", "synchronization"}


def _varint_slow(value: int) -> bytes:
    if value < 0:
        value &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


# Field tags, small IDs, lengths and counters dominate: serve them from a table.
_SMALL_VARINTS = [_varint_slow(value) for value in range(1 << 14)]


def _varint(value: int) -> bytes:
    if 0 <= value < 16384:
        return _SMALL_VARINTS[value]
    return _varint_slow(value)


def _tag(field_number: int, wire_type: int) -> bytes:
    return _varint((field_number << 3) | wire_type)


def _f_varint(field: int, value: int) -> bytes:
    return _tag(field, _WIRE_VARINT) + _varint(value)


def _f_fixed64(field: int, value: int) -> bytes:
    return _tag(field, _WIRE_FIXED64) + struct.pack("<Q", value & 0xFFFFFFFFFFFFFFFF)


def _f_double(field: int, value: float) -> bytes:
    return _tag(field, _WIRE_FIXED64) + struct.pack("<d", value)


def _f_bytes(field: int, data: bytes) -> bytes:
    return _tag(field, _WIRE_LEN) + _varint(len(data)) + data


def _f_str(field: int, text: str) -> bytes:
    return _f_bytes(field, text.encode("utf-8", errors="replace"))


def _wrap_packet(packet_bytes: bytes) -> bytes:
    """Wrap a serialized TracePacket inside Trace { repeated TracePacket packet = 1; }."""
    return _f_bytes(1, packet_bytes)


def _encode_interned_string(iid: int, text: str) -> bytes:
    return _f_varint(1, iid) + _f_str(2, text)


def _encode_debug_annotation(name_iid: int, value: Any) -> bytes:
    parts = [_f_varint(1, name_iid)]
    if isinstance(value, bool):
        parts.append(_f_varint(2, 1 if value else 0))
    elif isinstance(value, int):
        if value >= 0:
            parts.append(_f_varint(3, value))
        else:
            parts.append(_f_varint(4, value))
    elif isinstance(value, float):
        parts.append(_f_double(5, value))
    else:
        parts.append(_f_str(6, str(value)))
    return b"".join(parts)


class _InternTable:
    """Incremental Perfetto InternedData builder for a single packet sequence."""

    def __init__(self) -> None:
        self.categories: dict[str, int] = {}
        self.event_names: dict[str, int] = {}
        self.annotation_names: dict[str, int] = {}
        self.function_names: dict[str, int] = {}
        self.mapping_paths: dict[str, int] = {}
        self.mappings: dict[str, int] = {}
        self.frames: dict[tuple[str, str], int] = {}
        self.callstacks: dict[tuple[int, ...], int] = {}
        self._pending: list[bytes] = []

    def category(self, name: str) -> int:
        iid = self.categories.get(name)
        if iid is None:
            iid = len(self.categories) + 1
            self.categories[name] = iid
            self._pending.append(_f_bytes(1, _encode_interned_string(iid, name)))
        return iid

    def event_name(self, name: str) -> int:
        iid = self.event_names.get(name)
        if iid is None:
            iid = len(self.event_names) + 1
            self.event_names[name] = iid
            self._pending.append(_f_bytes(2, _encode_interned_string(iid, name)))
        return iid

    def annotation_name(self, name: str) -> int:
        iid = self.annotation_names.get(name)
        if iid is None:
            iid = len(self.annotation_names) + 1
            self.annotation_names[name] = iid
            self._pending.append(_f_bytes(3, _encode_interned_string(iid, name)))
        return iid

    def _function_name(self, name: str) -> int:
        iid = self.function_names.get(name)
        if iid is None:
            iid = len(self.function_names) + 1
            self.function_names[name] = iid
            self._pending.append(_f_bytes(5, _encode_interned_string(iid, name)))
        return iid

    def _mapping_path(self, path: str) -> int:
        iid = self.mapping_paths.get(path)
        if iid is None:
            iid = len(self.mapping_paths) + 1
            self.mapping_paths[path] = iid
            self._pending.append(_f_bytes(17, _encode_interned_string(iid, path)))
        return iid

    def _mapping(self, path: str) -> int:
        iid = self.mappings.get(path)
        if iid is None:
            iid = len(self.mappings) + 1
            self.mappings[path] = iid
            path_iid = self._mapping_path(path)
            # Mapping { iid = 1; path_string_ids = 7; }
            msg = _f_varint(1, iid) + _f_varint(7, path_iid)
            self._pending.append(_f_bytes(19, msg))
        return iid

    def _frame(self, func_label: str, filename: str) -> int:
        key = (func_label, filename)
        iid = self.frames.get(key)
        if iid is None:
            iid = len(self.frames) + 1
            self.frames[key] = iid
            fn_iid = self._function_name(func_label)
            mapping_iid = self._mapping(filename or "<python>")
            # Frame { iid = 1; function_name_id = 2; mapping_id = 3; rel_pc = 4; }
            msg = (
                _f_varint(1, iid)
                + _f_varint(2, fn_iid)
                + _f_varint(3, mapping_iid)
                + _f_varint(4, iid)
            )
            self._pending.append(_f_bytes(6, msg))
        return iid

    def callstack(self, frames: list[dict[str, Any]]) -> int:
        """Intern a root-to-leaf frame list and return callstack_iid."""
        frame_iids: list[int] = []
        for frame in frames:
            name = str(frame.get("name") or frame.get("function") or "<frame>")
            filename = str(frame.get("filename") or frame.get("file") or "<python>")
            line = frame.get("line")
            short_file = Path(filename).name if "/" in filename else filename
            label = (
                f"{name} ({short_file}:{line})" if line else f"{name} ({short_file})"
            )
            frame_iids.append(self._frame(label, filename))
        key = tuple(frame_iids)
        iid = self.callstacks.get(key)
        if iid is None:
            iid = len(self.callstacks) + 1
            self.callstacks[key] = iid
            # Callstack { iid = 1; repeated uint64 frame_ids = 2; }
            parts = [_f_varint(1, iid)]
            for fid in frame_iids:
                parts.append(_f_varint(2, fid))
            self._pending.append(_f_bytes(7, b"".join(parts)))
        return iid

    def flush(self) -> bytes:
        if not self._pending:
            return b""
        data = b"".join(self._pending)
        self._pending.clear()
        return data


def _original_pid(event: dict[str, Any], process_names: dict[int, str]) -> int:
    args = event.get("args") or {}
    pid = args.get("pid")
    if isinstance(pid, int) and not isinstance(pid, bool) and pid >= 0:
        return pid
    pname = process_names.get(event.get("pid", 0), "")
    if pname.startswith("PID "):
        head = pname.split()[1]
        if head.isdigit():
            return int(head)
    raw_pid = event.get("pid", 0)
    return int(raw_pid) if isinstance(raw_pid, int) else 0


def _shape_summary(tensors: Any) -> str:
    if not isinstance(tensors, list) or not tensors:
        return ""
    items = []
    for item in tensors[:8]:
        if isinstance(item, dict):
            shape = item.get("shape", item.get("sizes"))
            dtype = str(item.get("dtype") or item.get("type") or "").replace(
                "torch.", ""
            )
            if shape is not None:
                items.append(f"{shape} {dtype}".strip())
        else:
            items.append(str(item))
    if len(tensors) > 8:
        items.append(f"+{len(tensors) - 8} more")
    return ", ".join(items)


def _event_annotations(event: dict[str, Any], intern: _InternTable) -> list[bytes]:
    """Extract concise, high-signal DebugAnnotations without duplicating huge JSON."""
    args = event.get("args") or {}
    cat = str(event.get("cat") or "")
    kv: list[tuple[str, Any]] = []

    if cat in _GPU_CATS:
        op = args.get("operator") if isinstance(args.get("operator"), dict) else None
        if op:
            if op.get("module_path"):
                kv.append(("module_path", op["module_path"]))
            if op.get("module_type"):
                kv.append(("module_type", op["module_type"]))
            if op.get("name"):
                kv.append(("operator", op["name"]))
            if op.get("execution"):
                kv.append(("execution", op["execution"]))
            shapes = _shape_summary(op.get("input_tensors"))
            if shapes:
                kv.append(("input_tensors", shapes))
            out_shapes = _shape_summary(op.get("output_tensors"))
            if out_shapes:
                kv.append(("output_tensors", out_shapes))
        elif args.get("module_path"):
            kv.append(("module_path", args["module_path"]))
        if args.get("attribution_method"):
            kv.append(("attribution_method", args["attribution_method"]))
        if args.get("confidence"):
            kv.append(("confidence", args["confidence"]))
        if args.get("correlation") is not None:
            kv.append(("correlation", args["correlation"]))
        if args.get("stream") is not None:
            kv.append(("stream", args["stream"]))
        if args.get("grid") is not None:
            kv.append(("grid", json.dumps(args["grid"])))
        if args.get("block") is not None:
            kv.append(("block", json.dumps(args["block"])))
        if args.get("registers_per_thread") is not None:
            kv.append(("registers_per_thread", args["registers_per_thread"]))
        if args.get("static_shared_bytes") is not None:
            kv.append(("static_shared_bytes", args["static_shared_bytes"]))
        if args.get("dynamic_shared_bytes") is not None:
            kv.append(("dynamic_shared_bytes", args["dynamic_shared_bytes"]))
        if args.get("graph_id"):
            kv.append(("graph_id", args["graph_id"]))
        if args.get("graph_node_id"):
            kv.append(("graph_node_id", args["graph_node_id"]))
        if args.get("bytes") is not None:
            kv.append(("bytes", args["bytes"]))
        raw_name = args.get("raw_name")
        if raw_name and raw_name != event.get("name"):
            kv.append(("raw_name", raw_name))
    elif cat in {"operator", "module"}:
        if args.get("module_path"):
            kv.append(("module_path", args["module_path"]))
        if args.get("module_type"):
            kv.append(("module_type", args["module_type"]))
        if args.get("id") is not None:
            kv.append(("operator_id", args["id"]))
        if args.get("parent_module_id") is not None:
            kv.append(("parent_module_id", args["parent_module_id"]))
        shapes = _shape_summary(args.get("input_tensors"))
        if shapes:
            kv.append(("input_tensors", shapes))
        out_shapes = _shape_summary(args.get("output_tensors"))
        if out_shapes:
            kv.append(("output_tensors", out_shapes))
        if args.get("estimated_flops") is not None:
            kv.append(("estimated_flops", args["estimated_flops"]))
        if args.get("estimated_tensor_bytes") is not None:
            kv.append(("estimated_tensor_bytes", args["estimated_tensor_bytes"]))
    elif cat in {"step", "phase", "gpu_step", "gpu_phase"}:
        if args.get("step") is not None:
            kv.append(("step", args["step"]))
        if args.get("timing"):
            kv.append(("timing", args["timing"]))
    elif cat in _API_CATS:
        if args.get("correlation") is not None:
            kv.append(("correlation", args["correlation"]))

    return [
        _encode_debug_annotation(intern.annotation_name(k), v)
        for k, v in kv
        if v is not None and v != ""
    ]


def _track_spec(
    event: dict[str, Any],
    orig_pid: int,
    thread_names: dict[tuple[int, int], str],
) -> tuple[str, int, str]:
    """Return (stable_track_key, sibling_order_rank, human_readable_name)."""
    cat = str(event.get("cat") or "")
    args = event.get("args") or {}
    if cat == "step":
        return (f"step_cpu:{orig_pid}", 10, "Training Steps · CPU")
    if cat == "gpu_step":
        dev = args.get("device", 0)
        stream = args.get("stream", "?")
        return (
            f"step_gpu:{orig_pid}:{dev}:{stream}",
            11,
            f"Training Steps · GPU {dev} stream {stream}",
        )
    if cat == "phase":
        return (f"phase_cpu:{orig_pid}", 20, "Training Phases · CPU")
    if cat == "gpu_phase":
        dev = args.get("device", 0)
        stream = args.get("stream", "?")
        return (
            f"phase_gpu:{orig_pid}:{dev}:{stream}",
            21,
            f"Training Phases · GPU {dev} stream {stream}",
        )
    if cat == "module":
        tid = args.get("tid", event.get("tid", 0))
        return (f"module:{orig_pid}:{tid}", 30, f"Model Modules · tid {tid}")
    if cat == "operator":
        tid = args.get("tid", event.get("tid", 0))
        return (f"operator:{orig_pid}:{tid}", 40, f"ATen / Compiled Ops · tid {tid}")
    if cat in _GPU_CATS:
        dev = args.get("device", 0)
        ctx = args.get("context", 0)
        stream = args.get("stream", 0)
        rank = 100 + int(dev) * 100 + (int(stream) % 90)
        return (
            f"gpu:{orig_pid}:{dev}:{ctx}:{stream}",
            rank,
            f"GPU {dev} · stream {stream} (ctx {ctx})",
        )
    if cat == "synchronization":
        return (f"sync:{orig_pid}", 300, "CUDA Synchronization")
    if cat in {"runtime", "driver"}:
        tid = args.get("tid", event.get("tid", 0))
        return (
            f"api:{orig_pid}:{tid}",
            400 + (int(tid) % 1000),
            f"CUDA API · tid {tid}",
        )
    label = thread_names.get(
        (event.get("pid", 0), event.get("tid", 0)), f"Track {event.get('tid', 0)}"
    )
    return (f"other:{orig_pid}:{event.get('tid', 0)}:{cat}", 900, label)


def _display_name(event: dict[str, Any]) -> str:
    cat = str(event.get("cat") or "")
    args = event.get("args") or {}
    if cat == "kernel":
        desc = args.get("kernel_description")
        if isinstance(desc, dict) and desc.get("display_name"):
            op = args.get("operator")
            if isinstance(op, dict) and op.get("name"):
                op_short = str(op["name"]).removeprefix("aten::")
                return f"{desc['display_name']} [{op_short}]"
            return str(desc["display_name"])
    return str(event.get("name") or "(unnamed)")


def build_perfetto_bytes(
    trace_events: list[dict[str, Any]],
    summary: dict[str, Any] | None = None,
    device_rows: list[dict[str, Any]] | None = None,
) -> bytes:
    """Serialize Chrome trace events + summary into Perfetto binary protobuf bytes."""
    summary = summary or {}
    process_names: dict[int, str] = {}
    thread_names: dict[tuple[int, int], str] = {}
    for ev in trace_events:
        if ev.get("ph") == "M":
            name = ev.get("name")
            args = ev.get("args") or {}
            if name == "process_name" and isinstance(ev.get("pid"), int):
                process_names[ev["pid"]] = str(args.get("name", ""))
            elif (
                name == "thread_name"
                and isinstance(ev.get("pid"), int)
                and isinstance(ev.get("tid"), int)
            ):
                thread_names[(ev["pid"], ev["tid"])] = str(args.get("name", ""))

    # Index flow relationships:
    #   CPU runtime/driver (pid, correlation) -> GPU activity (pid, correlation)
    #   Direct CPU operator (pid, op_id) -> GPU kernel (pid, op_id) when confidence == exact
    corr_sources: set[tuple[int, int]] = set()
    corr_targets: set[tuple[int, int]] = set()
    op_sources: set[tuple[int, int]] = set()
    op_targets: set[tuple[int, int]] = set()

    for ev in trace_events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat") or "")
        args = ev.get("args") or {}
        orig_pid = _original_pid(ev, process_names)
        corr = args.get("correlation")
        if isinstance(corr, int) and corr > 0:
            if cat in {"runtime", "driver"}:
                corr_sources.add((orig_pid, corr))
            elif cat in _GPU_CATS:
                corr_targets.add((orig_pid, corr))
        if cat == "operator" and isinstance(args.get("id"), int):
            op_sources.add((orig_pid, args["id"]))
        elif cat == "kernel" and args.get("confidence") == "exact":
            op = args.get("operator")
            if isinstance(op, dict) and isinstance(op.get("id"), int):
                op_targets.add((orig_pid, op["id"]))

    matched_corr = corr_sources & corr_targets
    matched_ops = op_sources & op_targets
    corr_flow_id: dict[tuple[int, int], int] = {}
    op_flow_id: dict[tuple[int, int], int] = {}
    next_flow_id = 1
    for key in sorted(matched_corr):
        corr_flow_id[key] = next_flow_id
        next_flow_id += 1
    for key in sorted(matched_ops):
        op_flow_id[key] = next_flow_id
        next_flow_id += 1

    # Assign UUIDs for root process group tracks & child tracks
    next_uuid = 100
    pid_group_uuid: dict[int, int] = {}
    track_uuid_by_key: dict[str, int] = {}
    track_descriptors: list[bytes] = []
    # Also register ProcessDescriptor + ThreadDescriptor for PerfSample CPU profiling
    registered_perf_pids: set[int] = set()
    registered_perf_tids: set[tuple[int, int]] = set()

    def ensure_pid_group(orig_pid: int) -> int:
        uuid = pid_group_uuid.get(orig_pid)
        if uuid is None:
            nonlocal next_uuid
            uuid = next_uuid
            next_uuid += 1
            pid_group_uuid[orig_pid] = uuid
            # TrackDescriptor { uuid=1, name=2, child_ordering=11 (EXPLICIT=3) }
            td = (
                _f_varint(1, uuid)
                + _f_str(2, f"PID {orig_pid}")
                + _f_varint(11, _ORDER_EXPLICIT)
            )
            track_descriptors.append(_wrap_packet(_f_bytes(60, td)))
        return uuid

    def ensure_track(orig_pid: int, key: str, rank: int, name: str) -> int:
        uuid = track_uuid_by_key.get(key)
        if uuid is None:
            nonlocal next_uuid
            parent = ensure_pid_group(orig_pid)
            uuid = next_uuid
            next_uuid += 1
            track_uuid_by_key[key] = uuid
            td = (
                _f_varint(1, uuid)
                + _f_str(2, name)
                + _f_varint(5, parent)
                + _f_varint(12, rank)
            )
            track_descriptors.append(_wrap_packet(_f_bytes(60, td)))
        return uuid

    def ensure_perf_thread(orig_pid: int, tid: int) -> None:
        nonlocal next_uuid
        if orig_pid not in registered_perf_pids:
            registered_perf_pids.add(orig_pid)
            proc_uuid = next_uuid
            next_uuid += 1
            # ProcessDescriptor { pid = 1; process_name = 6; }
            pdesc = _f_varint(1, orig_pid) + _f_str(6, f"PID {orig_pid} (CPU Samples)")
            td = _f_varint(1, proc_uuid) + _f_bytes(3, pdesc)
            track_descriptors.append(_wrap_packet(_f_bytes(60, td)))
        if (orig_pid, tid) not in registered_perf_tids:
            registered_perf_tids.add((orig_pid, tid))
            thr_uuid = next_uuid
            next_uuid += 1
            # ThreadDescriptor { pid = 1; tid = 2; thread_name = 5; }
            tdesc = (
                _f_varint(1, orig_pid)
                + _f_varint(2, tid)
                + _f_str(5, f"Python thread {tid}")
            )
            td = _f_varint(1, thr_uuid) + _f_bytes(4, tdesc)
            track_descriptors.append(_wrap_packet(_f_bytes(60, td)))

    # Collect timeline items sorted by timestamp (Perfetto prefers chronological packets)
    # Item tuples: (ts_ns, priority, tie_breaker, kind, payload)
    #   priority: 0 = SLICE_END (close before opening at same ts), 1 = COUNTER,
    #             2 = SLICE_BEGIN (longer enclosing slices open first via -dur_ns),
    #             3 = INSTANT, 4 = PERF_SAMPLE
    scheduled: list[tuple[int, int, int, str, Any]] = []
    gpu_edges: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)

    for ev in trace_events:
        ph = ev.get("ph")
        if ph not in {"X", "i", "I"}:
            continue
        ts_us = ev.get("ts")
        if not isinstance(ts_us, (int, float)):
            continue
        ts_ns = max(0, int(round(ts_us * 1000)))
        cat = str(ev.get("cat") or "")
        args = ev.get("args") or {}
        orig_pid = _original_pid(ev, process_names)

        if (
            cat == "cpu_stack"
            and isinstance(args.get("frames"), list)
            and args["frames"]
        ):
            raw_tid = (
                args.get("os_thread_id") or args.get("tid") or ev.get("tid") or orig_pid
            )
            tid_int = (
                int(raw_tid) & 0x7FFFFFFF if isinstance(raw_tid, int) else orig_pid
            )
            if tid_int <= 0:
                tid_int = orig_pid or 1
            ensure_perf_thread(orig_pid or 1, tid_int)
            # py-spy records frames innermost-first; Perfetto Callstack expects root-to-leaf.
            ordered_frames = list(reversed(args["frames"]))
            scheduled.append(
                (ts_ns, 4, 0, "perf_sample", (orig_pid or 1, tid_int, ordered_frames))
            )
            continue

        key, rank, track_name = _track_spec(ev, orig_pid, thread_names)
        track_uuid = ensure_track(orig_pid, key, rank, track_name)

        if ph == "X":
            dur_us = ev.get("dur", 0)
            if not isinstance(dur_us, (int, float)) or dur_us < 0:
                dur_us = 0
            dur_ns = max(0, int(round(dur_us * 1000)))
            end_ns = ts_ns + dur_ns

            if cat in _GPU_CATS and dur_ns > 0:
                dev = int(args.get("device", 0))
                gpu_edges[(orig_pid, dev)].append((ts_ns, 1))
                gpu_edges[(orig_pid, dev)].append((end_ns, -1))

            flow_out: list[int] = []
            flow_in: list[int] = []
            corr = args.get("correlation")
            if isinstance(corr, int) and (orig_pid, corr) in corr_flow_id:
                fid = corr_flow_id[(orig_pid, corr)]
                if cat in {"runtime", "driver"}:
                    flow_out.append(fid)
                elif cat in _GPU_CATS:
                    flow_in.append(fid)
            if cat == "operator" and isinstance(args.get("id"), int):
                fid = op_flow_id.get((orig_pid, args["id"]))
                if fid is not None:
                    flow_out.append(fid)
            elif cat == "kernel" and args.get("confidence") == "exact":
                op = args.get("operator")
                if isinstance(op, dict) and isinstance(op.get("id"), int):
                    fid = op_flow_id.get((orig_pid, op["id"]))
                    if fid is not None:
                        flow_in.append(fid)

            scheduled.append(
                (
                    ts_ns,
                    2,
                    -dur_ns,
                    "begin",
                    (
                        track_uuid,
                        cat or "trace",
                        _display_name(ev),
                        ev,
                        flow_out,
                        flow_in,
                    ),
                )
            )
            scheduled.append((end_ns, 0, dur_ns, "end", track_uuid))
        else:
            scheduled.append(
                (
                    ts_ns,
                    3,
                    0,
                    "instant",
                    (track_uuid, cat or "trace", _display_name(ev), ev),
                )
            )

    # Add GPU Concurrency / Activity Counter track per (pid, device)
    for (orig_pid, dev), edges in sorted(gpu_edges.items()):
        parent = ensure_pid_group(orig_pid)
        counter_uuid = next_uuid
        next_uuid += 1
        # CounterDescriptor { unit = 3 (UNIT_COUNT=2), unit_name = 6 }
        cdesc = _f_varint(3, _UNIT_COUNT) + _f_str(6, "ops")
        td = (
            _f_varint(1, counter_uuid)
            + _f_str(2, f"GPU {dev} · Active Ops")
            + _f_varint(5, parent)
            + _f_bytes(8, cdesc)
            + _f_varint(12, 90 + dev)
        )
        track_descriptors.append(_wrap_packet(_f_bytes(60, td)))
        edges.sort(key=lambda item: item[0])
        active = 0
        idx = 0
        n_edges = len(edges)
        while idx < n_edges:
            t = edges[idx][0]
            while idx < n_edges and edges[idx][0] == t:
                active += edges[idx][1]
                idx += 1
            scheduled.append((t, 1, 0, "counter", (counter_uuid, max(0, active))))

    # NVML device metrics (RFC P5): top-level integer counter tracks per device.
    device_series = (
        ("sm_clock_mhz", "SM clock", "MHz"),
        ("power_w", "Power", "W"),
        ("util_gpu", "Utilization", "%"),
        ("temp_c", "Temperature", "C"),
    )
    devices = sorted({row["device"] for row in device_rows or []})
    for dev in devices:
        uuids = {}
        for key, label, unit in device_series:
            uuids[key] = next_uuid
            next_uuid += 1
            cdesc = _f_varint(3, _UNIT_COUNT) + _f_str(6, unit)
            td = (
                _f_varint(1, uuids[key])
                + _f_str(2, f"GPU {dev} · {label} ({unit}) [NVML]")
                + _f_bytes(8, cdesc)
            )
            track_descriptors.append(_wrap_packet(_f_bytes(60, td)))
        slow_uuid = next_uuid
        next_uuid += 1
        track_descriptors.append(
            _wrap_packet(
                _f_bytes(
                    60,
                    _f_varint(1, slow_uuid)
                    + _f_str(2, f"GPU {dev} · clock slowdown reasons [NVML]"),
                )
            )
        )
        open_reason = None
        last_ns = 0
        for row in device_rows or []:
            if row["device"] != dev:
                continue
            t = int(row["timestamp_ns"])
            last_ns = t
            for key, _label, _unit in device_series:
                value = row.get(key)
                if value is not None:
                    scheduled.append(
                        (t, 1, 0, "counter", (uuids[key], int(round(value))))
                    )
            from trainxray.device_metrics import SLOWDOWN_REASONS

            reasons = ",".join(
                sorted(SLOWDOWN_REASONS & set(row.get("clock_reasons") or []))
            )
            if reasons != (open_reason or ""):
                if open_reason:
                    scheduled.append((t, 0, 0, "end", slow_uuid))
                if reasons:
                    scheduled.append(
                        (t, 2, 0, "begin", (slow_uuid, "device", reasons, {}, (), ()))
                    )
                open_reason = reasons or None
        if open_reason:
            scheduled.append((last_ns + 1, 0, 0, "end", slow_uuid))

    scheduled.sort(key=lambda item: (item[0], item[1], item[2]))

    intern = _InternTable()
    seq_id = 1
    first_seq_packet = True
    packets: list[bytes] = list(track_descriptors)

    for ts_ns, _prio, _tie, kind, payload in scheduled:
        seq_flags = (
            _SEQ_INCREMENTAL_STATE_CLEARED
            if first_seq_packet
            else _SEQ_NEEDS_INCREMENTAL_STATE
        )
        if kind == "begin":
            track_uuid, cat, name, ev, flow_out, flow_in = payload
            cat_iid = intern.category(cat)
            name_iid = intern.event_name(name)
            te_parts = [
                _f_varint(3, cat_iid),
                _f_varint(9, _TYPE_SLICE_BEGIN),
                _f_varint(10, name_iid),
                _f_varint(11, track_uuid),
            ]
            for ann in _event_annotations(ev, intern):
                te_parts.append(_f_bytes(4, ann))
            for fid in flow_out:
                te_parts.append(_f_fixed64(47, fid))
            for fid in flow_in:
                te_parts.append(_f_fixed64(48, fid))
            body = _f_bytes(11, b"".join(te_parts))
        elif kind == "end":
            track_uuid = payload
            te = _f_varint(9, _TYPE_SLICE_END) + _f_varint(11, track_uuid)
            body = _f_bytes(11, te)
        elif kind == "instant":
            track_uuid, cat, name, ev = payload
            cat_iid = intern.category(cat)
            name_iid = intern.event_name(name)
            te_parts = [
                _f_varint(3, cat_iid),
                _f_varint(9, _TYPE_INSTANT),
                _f_varint(10, name_iid),
                _f_varint(11, track_uuid),
            ]
            for ann in _event_annotations(ev, intern):
                te_parts.append(_f_bytes(4, ann))
            body = _f_bytes(11, b"".join(te_parts))
        elif kind == "counter":
            counter_uuid, value = payload
            te = (
                _f_varint(9, _TYPE_COUNTER)
                + _f_varint(11, counter_uuid)
                + _f_varint(30, value)
            )
            body = _f_bytes(11, te)
        elif kind == "perf_sample":
            orig_pid, tid_int, ordered_frames = payload
            cs_iid = intern.callstack(ordered_frames)
            # PerfSample { cpu = 1; pid = 2; tid = 3; callstack_iid = 4; }
            ps = (
                _f_varint(1, 0)
                + _f_varint(2, orig_pid)
                + _f_varint(3, tid_int)
                + _f_varint(4, cs_iid)
            )
            body = _f_bytes(66, ps)
        else:
            continue

        intern_chunk = intern.flush()
        pkt_parts = [
            _f_varint(8, ts_ns),
            _f_varint(10, seq_id),
            _f_varint(13, seq_flags),
            body,
        ]
        if intern_chunk:
            pkt_parts.append(_f_bytes(12, intern_chunk))
        packets.append(_wrap_packet(b"".join(pkt_parts)))
        first_seq_packet = False

    return b"".join(packets)


def write_perfetto_trace(
    capture_dir: Path,
    trace_events: list[dict[str, Any]] | None = None,
    summary: dict[str, Any] | None = None,
) -> Path:
    """Write ``trace.pftrace.gz`` beside ``trace.json`` and return its path."""
    capture_dir = Path(capture_dir)
    if trace_events is None:
        raw = json.loads((capture_dir / "trace.json").read_text(encoding="utf-8"))
        trace_events = raw if isinstance(raw, list) else raw.get("traceEvents", [])
    if summary is None:
        summary_path = capture_dir / "summary.json"
        summary = (
            json.loads(summary_path.read_text(encoding="utf-8"))
            if summary_path.exists()
            else {}
        )
    # Expand compacted operator references on a shallow copy if needed so
    # Perfetto debug annotations retain shapes & module names.
    from trainxray.trace_format import expand_operator_references

    expanded = [
        {**ev, "args": dict(ev["args"])} if isinstance(ev.get("args"), dict) else ev
        for ev in trace_events
    ]
    expand_operator_references(expanded)
    from trainxray.device_metrics import load_device_metrics

    proto_bytes = build_perfetto_bytes(
        expanded, summary, load_device_metrics(capture_dir)
    )
    output_path = capture_dir / "trace.pftrace.gz"
    output_path.write_bytes(gzip.compress(proto_bytes, compresslevel=6, mtime=0))
    return output_path
