"""CPU stack backend selection (RFC P6): integrate an eBPF profiler, never build one.

``--cpu-backend auto|pysample|ebpf``:

* ``pysample``: trainxray's own Python stack sampler (no privileges).
* ``ebpf``: the OpenTelemetry eBPF profiler (``ebpf-profiler``) for native
  (libtorch/libcudart/NCCL) and kernel frames plus off-CPU time. It needs
  ``CAP_BPF`` + ``CAP_PERFMON`` (or ``CAP_SYS_ADMIN``/root) and a permissive
  ``perf_event_paranoid``; trainxray would join its samples by tid and time
  to step/phase/rank labels.
* ``auto``: ``ebpf`` when every requirement holds, else ``pysample``. The
  decision and its reasons are recorded in ``capture.json`` and surfaced in
  the summary health ledger, so a silent fallback is never mistaken for
  native coverage.

Status: detection and fallback are implemented and tested. Running the eBPF
profiler is not wired yet: it could not be validated on the development host
(``perf_event_paranoid=4``, no capabilities), so ``ebpf`` currently resolves
to ``pysample`` with reason ``ebpf_runner_not_implemented``.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

CAP_SYS_ADMIN = 21
CAP_PERFMON = 38
CAP_BPF = 39
PROFILER_BINARIES = (
    "ebpf-profiler",
    "otel-ebpf-profiler",
    "opentelemetry-ebpf-profiler",
)


def _effective_caps() -> int:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("CapEff"):
                return int(line.split()[1], 16)
    except (OSError, ValueError):
        pass
    return 0


def ebpf_capabilities() -> dict[str, Any]:
    caps = _effective_caps()
    root = os.geteuid() == 0
    try:
        paranoid = int(Path("/proc/sys/kernel/perf_event_paranoid").read_text().strip())
    except (OSError, ValueError):
        paranoid = None
    has_bpf = (
        root
        or bool(caps & (1 << CAP_SYS_ADMIN))
        or (bool(caps & (1 << CAP_BPF)) and bool(caps & (1 << CAP_PERFMON)))
    )
    binary = next(
        (path for name in PROFILER_BINARIES if (path := shutil.which(name))), None
    )
    missing = []
    if not has_bpf:
        missing.append("CAP_BPF+CAP_PERFMON (or CAP_SYS_ADMIN/root)")
    if (
        paranoid is not None
        and paranoid > 2
        and not root
        and not caps & (1 << CAP_PERFMON)
    ):
        missing.append(f"perf_event_paranoid={paranoid} (needs <=2 or CAP_PERFMON)")
    if binary is None:
        missing.append(
            "OpenTelemetry eBPF profiler binary on PATH ("
            + " / ".join(PROFILER_BINARIES)
            + ")"
        )
    return {
        "root": root,
        "perf_event_paranoid": paranoid,
        "cap_bpf_perfmon": has_bpf,
        "profiler_binary": binary,
        "missing": missing,
    }


def select_cpu_backend(requested: str) -> dict[str, Any]:
    if requested not in {"auto", "pysample", "ebpf"}:
        raise ValueError(f"unknown CPU backend {requested!r}")
    if requested == "pysample":
        return {"requested": requested, "selected": "pysample", "reasons": []}
    capabilities = ebpf_capabilities()
    reasons = list(capabilities["missing"])
    if not reasons:
        reasons.append("ebpf_runner_not_implemented")
    if requested == "ebpf":  # explicit request: never fall back silently
        raise RuntimeError("--cpu-backend ebpf unavailable: " + "; ".join(reasons))
    return {
        "requested": requested,
        "selected": "pysample",
        "reasons": reasons,
        "ebpf": capabilities,
    }
