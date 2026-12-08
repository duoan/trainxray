"""NCCL profiler plugin: build, and summarize its nccl-PID.jsonl records (RFC P3).

The plugin (``nccl_profiler/plugin.cpp``, NCCL profiler ABI v5) is loaded by
NCCL via ``NCCL_PROFILER_PLUGIN`` and records each collective / p2p op as NCCL
sees it: function, bytes, algorithm, protocol, channels, sequence number, and
host enqueue/completion times. Across ranks, collectives with the same
communicator and sequence number are the same operation, so their start
times show who arrived last -- the rank every other rank waited for.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

SOURCE = Path(__file__).with_name("nccl_profiler") / "plugin.cpp"
DTYPE_BYTES = {
    "ncclInt8": 1,
    "ncclUint8": 1,
    "ncclInt32": 4,
    "ncclUint32": 4,
    "ncclInt64": 8,
    "ncclUint64": 8,
    "ncclFloat16": 2,
    "ncclFloat32": 4,
    "ncclFloat64": 8,
    "ncclBfloat16": 2,
    "ncclFloat8e4m3": 1,
    "ncclFloat8e5m2": 1,
}


def build_nccl_profiler() -> tuple[Path | None, str]:
    """Compile the plugin (no NCCL link needed: headers are vendored)."""
    from trainxray.cupti import _build_dir

    compiler = shutil.which("g++")
    if compiler is None:
        return None, "g++ is required to build the NCCL profiler plugin"
    headers = sorted((SOURCE.parent / "nccl").glob("*.h"))
    digest = hashlib.sha256(
        SOURCE.read_bytes() + b"".join(h.read_bytes() for h in headers)
    ).hexdigest()[:16]
    build_dir = _build_dir()
    build_dir.mkdir(parents=True, exist_ok=True)
    destination = build_dir / f"libtrainxray_nccl-{digest}.so"
    if destination.exists():
        return destination.resolve(), ""
    temporary = destination.with_suffix(f".{os.getpid()}.tmp.so")
    completed = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-shared",
            "-fPIC",
            "-pthread",
            str(SOURCE),
            "-o",
            str(temporary),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        temporary.unlink(missing_ok=True)
        return None, "NCCL profiler plugin build failed: " + completed.stderr.strip()[
            -2000:
        ]
    temporary.replace(destination)
    return destination.resolve(), ""


def read_nccl(capture_dir: Path) -> dict[int, list[dict[str, Any]]]:
    rows: dict[int, list[dict[str, Any]]] = {}
    for path in sorted(capture_dir.glob("nccl-*.jsonl")):
        try:
            pid = int(path.stem.split("-", 1)[1])
        except ValueError:
            continue
        items = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # torn final line after a crash
        rows[pid] = items
    return rows


def _bytes(op: dict[str, Any]) -> int:
    return int(op.get("count", 0)) * DTYPE_BYTES.get(op.get("datatype", ""), 0)


def summarize_nccl(capture_dir: Path) -> dict[str, Any]:
    by_pid = read_nccl(capture_dir)
    if not by_pid:
        return {"present": False}
    ops = [r for rows in by_pid.values() for r in rows if r.get("kind") == "nccl"]
    ends = [r for rows in by_pid.values() for r in rows if r.get("kind") == "comm_end"]
    comms = {
        r["comm_id"]: r
        for rows in by_pid.values()
        for r in rows
        if r.get("kind") == "comm"
    }
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for op in ops:
        groups[(op["op"], op["func"], op.get("algo", ""), op.get("proto", ""))].append(
            op
        )
    table = []
    for (kind, func, algo, proto), items in groups.items():
        done = [o for o in items if o.get("complete")]
        latency = [(o["end_ns"] - o["start_ns"]) / 1e6 for o in done]
        gpu = [
            (o["gpu_timer_end"] - o["gpu_timer_start"]) / 1e6
            for o in done
            if o["gpu_timer_end"] > o["gpu_timer_start"] > 0
        ]
        total_bytes = sum(_bytes(o) for o in items)
        table.append(
            {
                "op": kind,
                "func": func,
                "algo": algo,
                "proto": proto,
                "count": len(items),
                "complete": len(done),
                "total_mb": round(total_bytes / 1e6, 3),
                "median_ms": round(statistics.median(latency), 4) if latency else None,
                "p95_ms": round(sorted(latency)[int(0.95 * (len(latency) - 1))], 4)
                if latency
                else None,
                "gpu_median_ms": round(statistics.median(gpu), 4) if gpu else None,
                "busbw_gbps": round(total_bytes / 1e9 / (sum(gpu) / 1e3), 2)
                if gpu and sum(gpu) > 0
                else None,
            }
        )
    table.sort(key=lambda r: -r["count"])
    return {
        "present": True,
        "ranks": sorted({o["rank"] for o in ops}),
        "communicators": len(comms),
        "ops": len(ops),
        "incomplete": sum(r.get("incomplete", 0) for r in ends),
        "dropped": sum(r.get("dropped", 0) for r in ends),
        "by_function": table[:20],
        "arrival": arrival_skew(ops),
    }


def arrival_skew(ops: list[dict[str, Any]], min_skew_ms: float = 0.0) -> dict[str, Any]:
    """Per collective instance (comm, seq): last arriving rank and its lead over the first.

    Ranks share one clock only within a host (CLOCK_REALTIME); across hosts
    the skew includes clock offset, so it is reported per host-local comm.
    """
    by_instance: dict[tuple, dict[int, int]] = defaultdict(dict)
    for op in ops:
        if op.get("op") == "coll" and "seq" in op:
            by_instance[(op["comm_id"], op["seq"])][op["rank"]] = op["start_ns"]
    skews = []
    last_counts: dict[int, int] = defaultdict(int)
    wait_ms: dict[int, float] = defaultdict(float)
    for starts in by_instance.values():
        if len(starts) < 2:
            continue
        last = max(starts, key=starts.get)
        skew = (starts[last] - min(starts.values())) / 1e6
        if skew < min_skew_ms:
            continue
        skews.append(skew)
        last_counts[last] += 1
        for rank, start in starts.items():
            wait_ms[rank] += (starts[last] - start) / 1e6
    if not skews:
        return {"instances": 0}
    total = sum(last_counts.values())
    laggard = max(last_counts, key=last_counts.get)
    return {
        "instances": len(skews),
        "median_skew_ms": round(statistics.median(skews), 4),
        "p95_skew_ms": round(sorted(skews)[int(0.95 * (len(skews) - 1))], 4),
        "last_arrival_share": {
            str(r): round(n / total, 3) for r, n in sorted(last_counts.items())
        },
        "wait_ms_by_rank": {str(r): round(v, 3) for r, v in sorted(wait_ms.items())},
        "laggard_rank": laggard if last_counts[laggard] / total >= 0.5 else None,
    }
