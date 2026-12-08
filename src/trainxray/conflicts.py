"""CUPTI single-subscriber conflict guard (RFC X3).

CUPTI allows one activity-buffer owner per process. When ``torch.profiler``
(Kineto) starts CUDA tracing under a trainxray capture, it re-registers the
activity callbacks: trainxray then loses *every* kernel record of the run, and
Kineto loses its GPU events too (measured: 0 and 0). The guard, installed by
the injected sitecustomize, removes the CUDA activity from profiler sessions
(CPU tracing keeps working), warns once, and records the conflict in
``conflicts-PID.jsonl`` for the report. ``TRAINXRAY_ALLOW_KINETO_CUDA=1``
lets Kineto win instead; trainxray's GPU data is then marked unreliable.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

_warned = False


def _record(kind: str, detail: str) -> None:
    global _warned
    directory = os.environ.get("TRAINXRAY_DIR")
    frame = next(
        (
            f
            for f in reversed(traceback.extract_stack()[:-3])
            if "/torch/" not in f.filename
        ),
        None,
    )
    entry = {
        "kind": kind,
        "detail": detail,
        "pid": os.getpid(),
        "timestamp_ns": time.time_ns(),
        "site": f"{frame.filename}:{frame.lineno}" if frame else None,
    }
    if directory:
        with (Path(directory) / f"conflicts-{os.getpid()}.jsonl").open("a") as handle:
            handle.write(json.dumps(entry) + "\n")
    if not _warned:
        _warned = True
        print(f"trainxray: {detail}", file=sys.stderr)


def patch_autograd_profiler(module: Any) -> None:
    cls = getattr(module, "profile", None)
    if cls is None or getattr(cls, "_trainxray_guarded", False):
        return
    original = cls.__init__

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        from torch.autograd.profiler import ProfilerActivity

        activities = getattr(self, "kineto_activities", set())
        if ProfilerActivity.CUDA not in activities:
            return
        if os.environ.get("TRAINXRAY_ALLOW_KINETO_CUDA") == "1":
            _record(
                "kineto_cuda_allowed",
                "torch.profiler CUDA tracing allowed (TRAINXRAY_ALLOW_KINETO_CUDA=1): "
                "trainxray GPU records will be lost while it runs",
            )
            return
        activities.discard(ProfilerActivity.CUDA)
        if getattr(self, "use_device", None) == "cuda":
            self.use_device = None
        if not activities:
            activities.add(ProfilerActivity.CPU)
        _record(
            "kineto_cuda_disabled",
            "torch.profiler CUDA activity disabled under trainxray capture (CUPTI allows one "
            "subscriber; both would lose GPU data). CPU profiling continues; trainxray records "
            "GPU kernels. Set TRAINXRAY_ALLOW_KINETO_CUDA=1 to let torch.profiler win.",
        )

    cls.__init__ = __init__
    cls._trainxray_guarded = True


def install() -> None:
    from trainxray.autosteps import after_import

    after_import("torch.autograd.profiler", patch_autograd_profiler)


def read_conflicts(capture_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(capture_dir.glob("conflicts-*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows
