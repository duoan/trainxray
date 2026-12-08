"""Wire-level verification of the zero-dependency Perfetto protobuf exporter."""

from __future__ import annotations

import gzip
import json
import struct
from pathlib import Path
from typing import Any

from trainxray.perfetto_export import build_perfetto_bytes, write_perfetto_trace
from trainxray.trace_format import compact_operator_references


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7


def _decode_fields(buf: bytes) -> list[tuple[int, int, Any]]:
    """Decode raw protobuf fields into (field_number, wire_type, value) tuples."""
    pos = 0
    fields: list[tuple[int, int, Any]] = []
    while pos < len(buf):
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            fields.append((field_num, wire_type, val))
        elif wire_type == 1:
            val = struct.unpack("<Q", buf[pos : pos + 8])[0]
            pos += 8
            fields.append((field_num, wire_type, val))
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            val = buf[pos : pos + length]
            pos += length
            fields.append((field_num, wire_type, val))
        elif wire_type == 5:
            val = struct.unpack("<I", buf[pos : pos + 4])[0]
            pos += 4
            fields.append((field_num, wire_type, val))
        else:
            raise AssertionError(f"unexpected wire type {wire_type}")
    assert pos == len(buf)
    return fields


def test_perfetto_protobuf_hierarchy_flows_counters_and_native_perf_samples(
    tmp_path: Path,
) -> None:
    op = {
        "pid": 42,
        "id": 77,
        "name": "aten::mm",
        "module_path": "model.layers.0.self_attn.q_proj",
        "module_type": "Linear",
        "input_tensors": [{"shape": [8, 512], "dtype": "torch.bfloat16"}],
        "output_tensors": [{"shape": [8, 512], "dtype": "torch.bfloat16"}],
        "stack": [{"filename": "model.py", "line": 10, "name": "forward"}],
    }
    events: list[dict[str, Any]] = [
        {"ph": "M", "name": "process_name", "pid": 1, "args": {"name": "PID 42 CPU"}},
        {"ph": "M", "name": "process_name", "pid": 2, "args": {"name": "PID 42 GPU 0"}},
        {
            "ph": "M",
            "name": "thread_name",
            "pid": 1,
            "tid": 10,
            "args": {"name": "thread 100"},
        },
        {
            "ph": "X",
            "cat": "step",
            "name": "step 0",
            "pid": 1000042,
            "tid": 1,
            "ts": 0.0,
            "dur": 500.0,
            "args": {"pid": 42, "step": 0, "kind": "step"},
        },
        {
            "ph": "X",
            "cat": "operator",
            "name": "aten::mm",
            "pid": 2000042,
            "tid": 100,
            "ts": 10.0,
            "dur": 40.0,
            "args": {**op, "tid": 100, "clock_domain": "CUPTI"},
        },
        {
            "ph": "X",
            "cat": "runtime",
            "name": "cudaLaunchKernel",
            "pid": 1,
            "tid": 10,
            "ts": 20.0,
            "dur": 5.0,
            "args": {"pid": 42, "tid": 100, "correlation": 9001},
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": "raw_gemm_symbol",
            "pid": 2,
            "tid": 20,
            "ts": 100.0,
            "dur": 50.0,
            "args": {
                "pid": 42,
                "device": 0,
                "context": 1,
                "stream": 7,
                "correlation": 9001,
                "raw_name": "raw_gemm_symbol",
                "kernel_description": {"display_name": "BF16 GEMM"},
                "operator": op,
                "stack": op["stack"],
                "attribution_method": "recorded_correlation_id",
                "confidence": "exact",
                "grid": [64, 1, 1],
                "registers_per_thread": 128,
            },
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": "overlap_kernel",
            "pid": 2,
            "tid": 21,
            "ts": 120.0,
            "dur": 50.0,
            "args": {
                "pid": 42,
                "device": 0,
                "context": 1,
                "stream": 8,
                "correlation": 9002,
            },
        },
        {
            "ph": "i",
            "cat": "cpu_stack",
            "name": "leaf_fn",
            "pid": 1000042,
            "tid": 5,
            "ts": 30.0,
            "args": {
                "pid": 42,
                "os_thread_id": 100,
                # py-spy emits innermost (leaf) first, outermost (root) last
                "frames": [
                    {"name": "leaf_fn", "filename": "/app/model.py", "line": 88},
                    {"name": "train_step", "filename": "/app/train.py", "line": 42},
                    {"name": "main", "filename": "/app/run.py", "line": 10},
                ],
            },
        },
    ]

    compact_operator_references(events)
    (tmp_path / "trace.json").write_text(json.dumps({"traceEvents": events}))
    out = write_perfetto_trace(tmp_path)
    assert out == tmp_path / "trace.pftrace.gz"
    raw = gzip.decompress(out.read_bytes())

    top = _decode_fields(raw)
    assert all(fnum == 1 and wtype == 2 for fnum, wtype, _ in top)

    track_descriptors: list[dict[int, list[Any]]] = []
    flow_starts: list[int] = []
    flow_ends: list[int] = []
    counter_values: list[int] = []
    perf_samples: list[dict[int, Any]] = []
    interned_fn_names: dict[int, str] = {}
    interned_frames: dict[int, int] = {}
    interned_callstacks: dict[int, list[int]] = {}
    interned_ann_names: dict[int, str] = {}
    seen_annotations: dict[str, set[Any]] = {}
    seq_flags_seen: list[int] = []

    for _, _, pkt_bytes in top:
        pkt = _decode_fields(pkt_bytes)
        pkt_map: dict[int, list[Any]] = {}
        for fnum, _, val in pkt:
            pkt_map.setdefault(fnum, []).append(val)
        if 13 in pkt_map:
            seq_flags_seen.append(pkt_map[13][0])
        if 60 in pkt_map:
            td: dict[int, list[Any]] = {}
            for fnum, _, val in _decode_fields(pkt_map[60][0]):
                td.setdefault(fnum, []).append(val)
            track_descriptors.append(td)
        if 12 in pkt_map:
            for fnum, _, val in _decode_fields(pkt_map[12][0]):
                if fnum == 3:  # debug_annotation_names
                    sub = dict((k, v) for k, _, v in _decode_fields(val))
                    interned_ann_names[sub[1]] = sub[2].decode()
                elif fnum == 5:  # function_names
                    sub = dict((k, v) for k, _, v in _decode_fields(val))
                    interned_fn_names[sub[1]] = sub[2].decode()
                elif fnum == 6:  # frames
                    sub = dict((k, v) for k, _, v in _decode_fields(val))
                    interned_frames[sub[1]] = sub[2]
                elif fnum == 7:  # callstacks
                    cs_id = None
                    fids: list[int] = []
                    for sf, _, sv in _decode_fields(val):
                        if sf == 1:
                            cs_id = sv
                        elif sf == 2:
                            fids.append(sv)
                    assert cs_id is not None
                    interned_callstacks[cs_id] = fids
        if 11 in pkt_map:
            te_fields = _decode_fields(pkt_map[11][0])
            te_type = next((v for f, _, v in te_fields if f == 9), None)
            for f, wt, v in te_fields:
                if f == 47:
                    assert wt == 1  # fixed64!
                    flow_starts.append(v)
                elif f == 48:
                    assert wt == 1  # fixed64!
                    flow_ends.append(v)
                elif f == 30 and te_type == 4:
                    counter_values.append(v)
                elif f == 4:
                    ann = dict((k, av) for k, _, av in _decode_fields(v))
                    name = interned_ann_names[ann[1]]
                    val_str = ann[6].decode() if 6 in ann else ann.get(3, ann.get(4))
                    seen_annotations.setdefault(name, set()).add(val_str)
        if 66 in pkt_map:
            ps = dict((k, v) for k, _, v in _decode_fields(pkt_map[66][0]))
            perf_samples.append(ps)

    # First sequence packet clears incremental state; subsequent require it
    assert seq_flags_seen[0] == 1
    assert all(flag == 2 for flag in seq_flags_seen[1:])

    # Explicit parent child_ordering=EXPLICIT(3) present
    assert any(11 in td and td[11][0] == 3 for td in track_descriptors)
    # Process & Thread descriptors emitted for PerfSample
    assert any(3 in td for td in track_descriptors)
    assert any(4 in td for td in track_descriptors)

    # Both runtime->kernel (correlation 9001) and operator->kernel (exact op 77) flows matched
    assert len(flow_starts) == 2
    assert set(flow_starts) == set(flow_ends)

    # GPU concurrency counter reflects overlap: 1 -> 2 -> 1 -> 0
    assert counter_values == [1, 2, 1, 0]

    # Native PerfSample callstack reversed to root -> leaf!
    assert len(perf_samples) == 1
    cs_iid = perf_samples[0][4]
    ordered_labels = [
        interned_fn_names[interned_frames[fid]] for fid in interned_callstacks[cs_iid]
    ]
    assert ordered_labels == [
        "main (run.py:10)",
        "train_step (train.py:42)",
        "leaf_fn (model.py:88)",
    ]

    # Expanded compacted operator metadata survived into Perfetto DebugAnnotations
    assert "model.layers.0.self_attn.q_proj" in seen_annotations.get(
        "module_path", set()
    )
    assert "[8, 512] bfloat16" in seen_annotations.get("input_tensors", set())
    assert 128 in seen_annotations.get("registers_per_thread", set())


def test_empty_trace_builds_valid_empty_perfetto_bytes() -> None:
    assert build_perfetto_bytes([], {}) == b""
