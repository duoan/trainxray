"""CPU launch stack -> GPU kernel time profiles from ``--launch-stacks`` captures.

The native collector records, for each CUDA kernel/graph launch, the launching
thread's Python stack keyed by CUPTI correlation ID (``launches-PID.bin``), and
for each CUDA graph node created during stream capture, the capture-time stack
(``stacks-PID.jsonl``). This module joins those with kernel activity records:

1. Graph-replayed kernels use their node's capture-time stack (resolved through
   instantiation clone edges): the model code that produced the kernel.
2. Other kernels use the stack recorded for their launch correlation ID.
3. Graph kernels whose node has no capture stack fall back to the stack of the
   ``cudaGraphLaunch`` call that replayed them.

Outputs: ``gpu_launch.folded`` (flamegraph.pl / speedscope), ``gpu_launch.pb.gz``
(pprof; Pyroscope / Parca / ``go tool pprof``) and a summary dict. Kernels that
cannot be joined are counted, never guessed.
"""

from __future__ import annotations

import gzip
import json
import struct
import sysconfig
from array import array
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

NO_PYTHON_STACK = 1
# Derived stacks for eager backward kernels: BACKWARD_BASE + forward stack id,
# with BACKWARD_FRAME as the innermost frame above the forward op's stack.
BACKWARD_BASE = 1 << 40
BACKWARD_FRAME = ["<autograd>", "[backward]", 0]
SOURCES = (
    "graph_capture",
    "graph_node",
    "launch",
    "backward_seq",
    "graph_launch",
    "unattributed",
)
_FWD = struct.Struct("<QII")  # seq, forward thread, stack id
_BWD = struct.Struct("<IIQ")  # correlation, forward thread, seq
_STDLIB = tuple(str(Path(p)) for p in {sysconfig.get_paths()["stdlib"]} if p)


def _is_user_frame(filename: str) -> bool:
    return not (
        filename.startswith("<")
        or "site-packages" in filename
        or "dist-packages" in filename
        or "torchinductor_" in filename
        or filename.startswith(_STDLIB)
    )


_SOURCE_MARK = "# Topologically Sorted Source Nodes:"
_generated_cache: dict[str, list[str] | None] = {}


def generated_origin(filename: str, line: int) -> str | None:
    """For an Inductor wrapper call site, the nearest preceding source comment.

    Inductor writes ``# Topologically Sorted Source Nodes: [...], Original ATen:
    [...]`` above each kernel call in the generated wrapper. Returns the ATen
    list (e.g. ``aten.mm``), or None when the file is gone or has no comment.
    """
    if "torchinductor_" not in filename or line <= 0:
        return None
    if filename not in _generated_cache:
        try:
            _generated_cache[filename] = (
                Path(filename).read_text(encoding="utf-8").splitlines()
            )
        except (OSError, UnicodeError):
            _generated_cache[filename] = None
    lines = _generated_cache[filename]
    if not lines:
        return None
    for index in range(min(line, len(lines)) - 1, max(-1, line - 40), -1):
        text = lines[index].strip()
        if text.startswith(_SOURCE_MARK):
            _, _, aten = text.partition("Original ATen: ")
            return aten.strip() or None
        if text.startswith("def "):
            break
    return None


def _frame_label(frame: list) -> str:
    filename, name, line = frame
    origin = generated_origin(filename, line)
    suffix = f" {origin}" if origin else ""
    return f"{name} ({Path(filename).name}:{line}){suffix}"


def _load_pid(directory: Path, pid: int, issues: list[str]):
    stacks: dict[int, list[list]] = {NO_PYTHON_STACK: []}
    node_stack: dict[int, int] = {}
    weak_node_stack: dict[int, int] = {}
    clone_parent: dict[int, int] = {}
    stack_path = directory / f"stacks-{pid}.jsonl"
    try:
        with stack_path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                try:
                    record = json.loads(line)
                    kind = record["kind"]
                    if kind == "stack":
                        stacks[int(record["stack_id"])] = record["frames"]
                    elif kind == "graph_node":
                        target = (
                            node_stack
                            if record.get("captured", True)
                            else weak_node_stack
                        )
                        target[int(record["graph_node_id"])] = int(record["stack_id"])
                    elif kind == "graph_clone":
                        clone_parent[int(record["graph_node_id"])] = int(
                            record["original_graph_node_id"]
                        )
                except (ValueError, KeyError, TypeError):
                    issues.append(f"{stack_path.name}: invalid record at line {number}")
    except (OSError, UnicodeError) as exc:
        issues.append(f"{stack_path.name}: cannot read: {exc}")
    correlation_stack: dict[int, int] = {}
    launch_path = directory / f"launches-{pid}.bin"
    try:
        raw = launch_path.read_bytes()
        if len(raw) % 8:
            issues.append(f"{launch_path.name}: truncated trailing record")
        packed = array("Q")
        packed.frombytes(raw[: len(raw) - len(raw) % 8])
        for value in packed:
            correlation_stack[value >> 32] = value & 0xFFFFFFFF
    except OSError as exc:
        issues.append(f"{launch_path.name}: cannot read: {exc}")
    forward: dict[tuple[int, int], int] = {}
    backward: dict[int, tuple[int, int]] = {}
    for name, layout in (("fwdseq", _FWD), ("bwdseq", _BWD)):
        path = directory / f"{name}-{pid}.bin"
        if not path.exists():
            continue
        try:
            raw = path.read_bytes()
        except OSError as exc:
            issues.append(f"{path.name}: cannot read: {exc}")
            continue
        if len(raw) % layout.size:
            issues.append(f"{path.name}: truncated trailing record")
        for record in layout.iter_unpack(raw[: len(raw) - len(raw) % layout.size]):
            if name == "fwdseq":
                seq, thread, stack = record
                forward.setdefault((thread, seq), stack)  # first launch owns the node
            else:
                correlation, thread, seq = record
                backward[correlation] = (thread, seq)
    return (
        stacks,
        (node_stack, weak_node_stack),
        clone_parent,
        correlation_stack,
        forward,
        backward,
    )


def _node_resolver(
    node_stacks: tuple[dict[int, int], dict[int, int]], clone_parent: dict[int, int]
):
    """Resolve a node to a stack: captured stack, else clone parent, else weak stack.

    Returns (stack_id, captured) or None.
    """
    node_stack, weak_node_stack = node_stacks
    cache: dict[int, tuple[int, bool] | None] = {}

    def resolve(node: int) -> tuple[int, bool] | None:
        path = []
        seen = set()
        value = None
        weak = None
        while node not in cache:
            if node in seen:  # defensive: a clone cycle is damaged data
                break
            seen.add(node)
            path.append(node)
            if node in node_stack:
                value = (node_stack[node], True)
                break
            if weak is None and node in weak_node_stack:
                weak = (weak_node_stack[node], False)
            if node not in clone_parent:
                break
            node = clone_parent[node]
        else:
            value = cache[node]
        if value is None or (not value[1] and weak is not None):
            value = weak if weak is not None else value
        for item in path:
            cache[item] = value
        return value

    return resolve


def build_launch_profile(
    directory: Path,
    events: Iterable[dict[str, Any]],
    kernel_stacks: dict[tuple[int, int, int], int] | None = None,
) -> tuple[dict[str, Any], dict[tuple[int, int, str], list[int]], dict]:
    """Join kernels to launch stacks. Returns (summary, aggregate, stacks_by_pid)."""
    directory = Path(directory)
    issues: list[str] = []
    pids = sorted(
        int(path.stem.split("-", 1)[1]) for path in directory.glob("stacks-*.jsonl")
    )
    loaded = {pid: _load_pid(directory, pid, issues) for pid in pids}
    resolvers = {
        pid: _node_resolver(node_stack, clone_parent)
        for pid, (_, node_stack, clone_parent, *_rest) in loaded.items()
    }
    # (pid, stack_id, kernel name) -> [gpu_ns, kernel_count]
    aggregate: dict[tuple[int, int, str], list[int]] = defaultdict(lambda: [0, 0])
    by_source = {source: [0, 0] for source in SOURCES}
    backward_unmatched = [0, 0]
    for event in events:
        if event.get("kind") != "kernel":
            continue
        pid = event["pid"]
        duration = event["end_ns"] - event["start_ns"]
        stack_id = None
        source = "unattributed"
        if pid in loaded:
            stacks, _, _, correlation_stack, forward, backward = loaded[pid]
            node = event.get("graph_node_id") or 0
            if node:
                resolved = resolvers[pid](node)
                if resolved is not None:
                    stack_id = resolved[0]
                    source = "graph_capture" if resolved[1] else "graph_node"
            if stack_id is None:
                stack_id = correlation_stack.get(event.get("correlation", 0))
                source = "graph_launch" if node else "launch"
            correlation = event.get("correlation", 0)
            if stack_id == NO_PYTHON_STACK and correlation in backward:
                forward_stack = forward.get(backward[correlation])
                if forward_stack is not None and forward_stack in stacks:
                    stack_id = BACKWARD_BASE + forward_stack
                    if stack_id not in stacks:
                        stacks[stack_id] = [BACKWARD_FRAME, *stacks[forward_stack]]
                    source = "backward_seq"
                else:
                    backward_unmatched[0] += duration
                    backward_unmatched[1] += 1
            if stack_id is not None and stack_id not in stacks:
                issues.append(f"PID {pid}: stack {stack_id} referenced but undefined")
                stack_id = None
            if stack_id is None:
                source = "unattributed"
        by_source[source][0] += duration
        by_source[source][1] += 1
        if stack_id is not None:
            if kernel_stacks is not None:
                key = (
                    pid,
                    event.get("correlation", 0),
                    event.get("graph_node_id") or 0,
                )
                kernel_stacks[key] = stack_id
            entry = aggregate[(pid, stack_id, event["name"])]
            entry[0] += duration
            entry[1] += 1

    total_ns = sum(v[0] for v in by_source.values())
    total_kernels = sum(v[1] for v in by_source.values())
    attributed_ns = total_ns - by_source["unattributed"][0]
    no_python_ns = sum(
        v[0] for (_, stack_id, _), v in aggregate.items() if stack_id == NO_PYTHON_STACK
    )
    stacks_by_pid = {pid: data[0] for pid, data in loaded.items()}

    user_lines: dict[str, dict[str, Any]] = {}
    generated_sites: dict[str, list[int]] = {}
    for (pid, stack_id, kernel), (gpu_ns, count) in aggregate.items():
        frames = stacks_by_pid[pid].get(stack_id, [])
        user = next((f for f in frames if _is_user_frame(f[0])), None)
        generated = next((f for f in frames if "torchinductor_" in f[0]), None)
        if stack_id == NO_PYTHON_STACK:
            key = "[no Python frames]"
        elif user:
            key = f"{user[0]}:{user[2]} ({user[1]})"
            if stack_id >= BACKWARD_BASE:
                key = f"[backward] {key}"
        else:
            key = "[library frames only]"
        line = user_lines.setdefault(
            key,
            {"user_frame": key, "gpu_ns": 0, "kernels": 0, "top": defaultdict(int)},
        )
        if generated is not None:
            origin = generated_origin(generated[0], generated[2])
            site = f"{Path(generated[0]).name}:{generated[2]} {origin or ''}".strip()
            gen = generated_sites.setdefault(site, [0, 0])
            gen[0] += gpu_ns
            gen[1] += count
        line["gpu_ns"] += gpu_ns
        line["kernels"] += count
        line["top"][kernel] += gpu_ns
    top_user_lines = []
    for line in sorted(user_lines.values(), key=lambda v: v["gpu_ns"], reverse=True)[
        :25
    ]:
        top = sorted(line["top"].items(), key=lambda kv: kv[1], reverse=True)[:3]
        top_user_lines.append(
            {
                "user_frame": line["user_frame"],
                "gpu_ms": line["gpu_ns"] / 1e6,
                "gpu_fraction": line["gpu_ns"] / total_ns if total_ns else 0.0,
                "kernel_count": line["kernels"],
                "top_kernels": [{"name": name, "gpu_ms": ns / 1e6} for name, ns in top],
            }
        )
    summary = {
        "present": bool(pids),
        "kernel_count": total_kernels,
        "kernel_gpu_ms": total_ns / 1e6,
        "attributed_gpu_fraction": attributed_ns / total_ns if total_ns else 0.0,
        "no_python_frames_gpu_fraction": no_python_ns / total_ns if total_ns else 0.0,
        "by_source": {
            source: {"kernel_count": count, "gpu_ms": ns / 1e6}
            for source, (ns, count) in by_source.items()
        },
        "unique_stacks": sum(
            sum(1 for sid in s if NO_PYTHON_STACK < sid < BACKWARD_BASE)
            for s in stacks_by_pid.values()
        ),
        "backward_unmatched": {
            "kernel_count": backward_unmatched[1],
            "gpu_ms": backward_unmatched[0] / 1e6,
        },
        "top_user_lines": top_user_lines,
        "top_compiled_call_sites": [
            {
                "site": site,
                "gpu_ms": ns / 1e6,
                "gpu_fraction": ns / total_ns if total_ns else 0.0,
                "kernel_count": count,
            }
            for site, (ns, count) in sorted(
                generated_sites.items(), key=lambda kv: kv[1][0], reverse=True
            )[:25]
        ],
        "health_issues": issues,
        "limitations": [
            "graph_capture attributes replayed kernels to the Python stack at CUDA graph capture time; graph_node uses the stack where a node was created outside stream capture (explicit node APIs or instantiation).",
            "Eager backward kernels are joined to the forward op's stack through the autograd node sequence number (backward_seq); kernels without a matching node, e.g. AccumulateGrad or C++-only threads, stay in [no Python frames].",
            "backward_seq takes the first kernel launch after a node is created as that node's forward op; ops that launch nothing before the next node may shift attribution to a neighbouring line.",
            "Frames are identified by code object address and bytecode offset; a freed and reused code object can mislabel a stack.",
            "With --launch-sample N, only every Nth top-level launch is attributed; graph capture is always attributed.",
        ],
    }
    return summary, aggregate, stacks_by_pid


def _root_first(frames: list[list]) -> list[str]:
    return [_frame_label(frame) for frame in reversed(frames)]


def write_folded(path: Path, aggregate, stacks_by_pid) -> None:
    lines = []
    for (pid, stack_id, kernel), (gpu_ns, _) in sorted(aggregate.items()):
        frames = stacks_by_pid[pid].get(stack_id, [])
        names = _root_first(frames) or ["[no Python frames]"]
        names.append(f"[gpu] {kernel}")
        lines.append(";".join(n.replace(";", ",") for n in names) + f" {gpu_ns}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


# --- minimal pprof (profile.proto) encoder, no protobuf dependency -----------


def _varint(value: int) -> bytes:
    out = bytearray()
    value &= (1 << 64) - 1
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _field_varint(number: int, value: int) -> bytes:
    return _varint(number << 3) + _varint(value)


def _field_bytes(number: int, payload: bytes) -> bytes:
    return _varint((number << 3) | 2) + _varint(len(payload)) + payload


def _packed(number: int, values: Iterable[int]) -> bytes:
    return _field_bytes(number, b"".join(_varint(v) for v in values))


def encode_pprof(aggregate, stacks_by_pid) -> bytes:
    strings: dict[str, int] = {"": 0}

    def s(text: str) -> int:
        return strings.setdefault(text, len(strings))

    functions: dict[tuple[str, str], int] = {}
    locations: dict[tuple[str, str, int], int] = {}
    body = bytearray()
    body += _field_bytes(
        1, _field_varint(1, s("gpu_time")) + _field_varint(2, s("nanoseconds"))
    )
    body += _field_bytes(
        1, _field_varint(1, s("kernels")) + _field_varint(2, s("count"))
    )

    def location(filename: str, name: str, line: int) -> int:
        key = (filename, name, line)
        if key not in locations:
            fkey = (filename, name)
            if fkey not in functions:
                functions[fkey] = len(functions) + 1
            locations[key] = len(locations) + 1
        return locations[key]

    for (pid, stack_id, kernel), (gpu_ns, count) in sorted(aggregate.items()):
        frames = stacks_by_pid[pid].get(stack_id, [])
        ids = [location("<gpu>", f"[gpu] {kernel}", 0)]  # leaf first
        ids += [location(f[0], f[1], int(f[2])) for f in frames]
        if not frames:
            ids.append(location("<native>", "[no Python frames]", 0))
        sample = _packed(1, ids) + _packed(2, [gpu_ns, count])
        sample += _field_bytes(3, _field_varint(1, s("pid")) + _field_varint(3, pid))
        body += _field_bytes(2, sample)
    for (filename, name, line), loc_id in locations.items():
        line_msg = _field_varint(1, functions[(filename, name)]) + _field_varint(
            2, max(line, 0)
        )
        body += _field_bytes(4, _field_varint(1, loc_id) + _field_bytes(4, line_msg))
    for (filename, name), fn_id in functions.items():
        body += _field_bytes(
            5,
            _field_varint(1, fn_id)
            + _field_varint(2, s(name))
            + _field_varint(3, s(name))
            + _field_varint(4, s(filename)),
        )
    for text in strings:  # dicts preserve insertion order == index order
        body += _field_bytes(6, text.encode("utf-8"))
    return bytes(body)


def launch_sites(
    stacks_by_pid: dict, kernel_stacks: dict[tuple[int, int, int], int], files: set[str]
) -> dict[tuple[int, int, int], tuple[str, int]]:
    """(pid, correlation, graph node) -> innermost frame inside a generated module."""
    sites: dict[tuple[int, int, int], tuple[str, int]] = {}
    memo: dict[tuple[int, int], tuple[str, int] | None] = {}
    for key, stack_id in kernel_stacks.items():
        memo_key = (key[0], stack_id)
        if memo_key not in memo:
            frames = stacks_by_pid.get(key[0], {}).get(stack_id, [])
            frame = next((f for f in frames if f[0] in files), None)
            memo[memo_key] = (frame[0], int(frame[2])) if frame else None
        if memo[memo_key] is not None:
            sites[key] = memo[memo_key]
    return sites


def export_launch_profile(
    directory: Path,
    events: Iterable[dict[str, Any]],
    requested: bool,
    collect: dict[str, Any] | None = None,
) -> dict[str, Any]:
    directory = Path(directory)
    kernel_stacks: dict[tuple[int, int, int], int] | None = (
        {} if collect is not None else None
    )
    summary, aggregate, stacks_by_pid = build_launch_profile(
        directory, events, kernel_stacks
    )
    if collect is not None:
        collect["kernel_stacks"] = kernel_stacks
        collect["stacks_by_pid"] = stacks_by_pid
    summary["requested"] = requested
    if requested and not summary["present"]:
        summary["health_issues"].append(
            "launch stacks requested but no stacks-*.jsonl was written; see native_status launch_stacks.reason"
        )
    if summary["present"]:
        write_folded(directory / "gpu_launch.folded", aggregate, stacks_by_pid)
        (directory / "gpu_launch.pb.gz").write_bytes(
            gzip.compress(encode_pprof(aggregate, stacks_by_pid), mtime=0)
        )
        summary["outputs"] = ["gpu_launch.folded", "gpu_launch.pb.gz"]
    summary["complete"] = bool(
        requested and summary["present"] and not summary["health_issues"]
    )
    return summary
