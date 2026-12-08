"""CUDA memory profiling (RFC X2), opt-in with ``capture --memory``.

Zero-code: the injected sitecustomize enables PyTorch's caching-allocator
history (``torch.cuda.memory._record_memory_history``, Python stacks only,
bounded ring of ``TRAINXRAY_MEMORY_ENTRIES`` events) once torch is imported.
A snapshot is written at exit and, through the allocator's OOM observer, at
the moment of an out-of-memory error, before the exception unwinds. That one
is the snapshot people need and usually do not have.

The report reconstructs from each snapshot:
* the allocated-bytes timeline: walking the trace backwards from the final
  segment state, so a truncated ring still gives correct absolute levels;
* the peak, reserved vs allocated at the peak (fragmentation), and the live
  allocations at the peak grouped by innermost user source line;
* OOM events with the requested size and free memory.

Snapshots are PyTorch's own pickle format, so they also open in
``torch.cuda._memory_viz`` / pytorch.org/memory_viz.
"""

from __future__ import annotations

import atexit
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

_dumps = 0


def _dump(reason: str) -> None:
    global _dumps
    import torch

    directory = os.environ.get("TRAINXRAY_DIR")
    if not directory or not torch.cuda.is_initialized():
        return
    _dumps += 1
    snapshot = torch.cuda.memory._snapshot()
    snapshot["trainxray"] = {
        "reason": reason,
        "pid": os.getpid(),
        "timestamp_ns": time.time_ns(),
    }
    path = Path(directory) / f"memory-{os.getpid()}-{_dumps}-{reason}.pickle"
    with path.open("wb") as handle:
        pickle.dump(snapshot, handle)


def install() -> None:
    import torch

    if not torch.cuda.is_available():
        return
    entries = int(os.environ.get("TRAINXRAY_MEMORY_ENTRIES", "200000"))
    torch.cuda.memory._record_memory_history(max_entries=entries, stacks="python")
    budget = {"oom": int(os.environ.get("TRAINXRAY_MEMORY_OOM_DUMPS", "1"))}

    def on_oom(
        device: int, alloc: int, device_allocated: int, device_free: int
    ) -> None:
        if budget["oom"] <= 0:
            return
        budget["oom"] -= 1
        try:
            _dump("oom")
        except Exception as exc:  # never mask the OOM itself
            print(f"trainxray: OOM memory snapshot failed: {exc!r}", file=sys.stderr)

    torch._C._cuda_attach_out_of_memory_observer(on_oom)

    def at_exit() -> None:
        try:
            _dump("exit")
        except Exception as exc:
            print(f"trainxray: exit memory snapshot failed: {exc!r}", file=sys.stderr)

    atexit.register(at_exit)


# -- analysis ------------------------------------------------------------------------

_LIBRARY = ("/torch/", "/site-packages/", "/lib/python", "<frozen", "??")


def _site(frames: list[dict[str, Any]]) -> str:
    for frame in frames or []:
        filename = str(frame.get("filename", ""))
        if filename and not any(part in filename for part in _LIBRARY):
            return f"{filename}:{frame.get('line')} ({frame.get('name')})"
    for frame in frames or []:
        if frame.get("filename") not in (None, "??"):
            return f"{frame.get('filename')}:{frame.get('line')} ({frame.get('name')}) [library]"
    return "<no Python frames>"


def analyze_snapshot(snapshot: dict[str, Any], top: int = 15) -> dict[str, Any]:
    devices: dict[str, Any] = {}
    segments_by_device: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for segment in snapshot.get("segments", []):
        segments_by_device[segment["device"]].append(segment)
    for device, trace in enumerate(snapshot.get("device_traces", [])):
        segments = segments_by_device.get(device, [])
        end_allocated = sum(
            block["size"]
            for segment in segments
            for block in segment.get("blocks", [])
            if block.get("state") == "active_allocated"
        )
        end_reserved = sum(segment["total_size"] for segment in segments)
        if not trace and not segments:
            continue
        # Backward walk: level before each event from the known final state.
        allocated, reserved = end_allocated, end_reserved
        levels = [0] * len(trace)
        reserved_levels = [0] * len(trace)
        for index in range(len(trace) - 1, -1, -1):
            levels[index], reserved_levels[index] = allocated, reserved
            event = trace[index]
            action, size = event["action"], event.get("size", 0)
            if action == "alloc":
                allocated -= size
            elif action == "free_completed":
                allocated += size
            elif action == "segment_alloc":
                reserved -= size
            elif action == "segment_free":
                reserved += size
        start_allocated = allocated
        peak_index = max(range(len(trace)), key=levels.__getitem__) if trace else None
        peak = max([start_allocated, *levels]) if trace else end_allocated
        # Forward walk to the peak: live allocations made inside the window.
        live: dict[int, tuple[int, str]] = {}
        if peak_index is not None and levels[peak_index] >= start_allocated:
            for event in trace[: peak_index + 1]:
                if event["action"] == "alloc":
                    live[event["addr"]] = (
                        event.get("size", 0),
                        _site(event.get("frames")),
                    )
                elif event["action"] == "free_completed":
                    live.pop(event["addr"], None)
        sites: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for size, site in live.values():
            sites[site][0] += size
            sites[site][1] += 1
        in_window = sum(size for size, _ in live.values())
        top_sites = sorted(sites.items(), key=lambda kv: kv[1][0], reverse=True)[:top]
        ooms = [
            {
                "requested_bytes": event.get("size", 0),
                "device_free_bytes": event.get("device_free"),
                "site": _site(event.get("frames")),
                "time_us": event.get("time_us"),
            }
            for event in trace
            if event["action"] == "oom"
        ]
        devices[str(device)] = {
            "trace_events": len(trace),
            "trace_window_us": [trace[0]["time_us"], trace[-1]["time_us"]]
            if trace
            else None,
            "peak_allocated_mb": peak / 2**20,
            "reserved_at_peak_mb": (
                reserved_levels[peak_index] if peak_index is not None else end_reserved
            )
            / 2**20,
            "fragmentation_at_peak_mb": (
                (reserved_levels[peak_index] - levels[peak_index])
                if peak_index is not None
                else end_reserved - end_allocated
            )
            / 2**20,
            "end_allocated_mb": end_allocated / 2**20,
            "end_reserved_mb": end_reserved / 2**20,
            "allocated_before_trace_window_mb": max(0, peak - in_window) / 2**20
            if peak_index is not None
            else None,
            "peak_sites": [
                {"site": site, "mb": size / 2**20, "allocations": count}
                for site, (size, count) in top_sites
            ],
            "ooms": ooms,
        }
    return devices


def summarize_memory(capture_dir: Path, issues: list[str]) -> dict[str, Any]:
    snapshots = []
    for path in sorted(capture_dir.glob("memory-*.pickle")):
        try:
            with path.open("rb") as handle:
                snapshot = pickle.load(handle)  # written by this capture's own process
        except (OSError, pickle.UnpicklingError, EOFError) as exc:
            issues.append(f"{path.name}: unreadable memory snapshot: {exc}")
            continue
        meta = snapshot.get("trainxray", {})
        snapshots.append(
            {
                "file": path.name,
                "reason": meta.get("reason"),
                "pid": meta.get("pid"),
                "devices": analyze_snapshot(snapshot),
            }
        )
    return {"present": bool(snapshots), "snapshots": snapshots}
