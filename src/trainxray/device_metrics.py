"""Device layer (RFC P5): NVML metrics and hardware-profiling permission probe.

NVML needs no profiling privileges, so this layer works where CUPTI counters,
PC sampling and PM sampling do not (``RmProfilingAdminOnly=1``, GeForce,
DCGM holding the counters). A sampler in the capture parent process (never in
the training process) polls every device at a fixed period and writes
``device-metrics.jsonl``. Each sample includes clock-event (throttle) reasons,
so slowdowns found by the kernel-window, agent and distributed detectors can
be explained by device conditions: power cap, thermal or hardware slowdown,
clock drops.

ctypes over ``libnvidia-ml.so.1``; no Python dependency.
"""

from __future__ import annotations

import ctypes
import json
import os
import statistics
import threading
import time
from pathlib import Path
from typing import Any

THROTTLE_REASONS = {
    0x1: "gpu_idle",
    0x2: "applications_clocks_setting",
    0x4: "sw_power_cap",
    0x8: "hw_slowdown",
    0x10: "sync_boost",
    0x20: "sw_thermal_slowdown",
    0x40: "hw_thermal_slowdown",
    0x80: "hw_power_brake_slowdown",
    0x100: "display_clock_setting",
}
# Reasons that mean "slower than the hardware could run right now".
SLOWDOWN_REASONS = {
    "sw_power_cap",
    "hw_slowdown",
    "sw_thermal_slowdown",
    "hw_thermal_slowdown",
    "hw_power_brake_slowdown",
}


class _Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _Memory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class Nvml:
    def __init__(self, library: str = "libnvidia-ml.so.1"):
        self.lib = ctypes.CDLL(library)
        init = getattr(self.lib, "nvmlInit_v2", None) or self.lib.nvmlInit
        self._check(init(), "nvmlInit")
        count = ctypes.c_uint()
        get_count = (
            getattr(self.lib, "nvmlDeviceGetCount_v2", None)
            or self.lib.nvmlDeviceGetCount
        )
        self._check(get_count(ctypes.byref(count)), "nvmlDeviceGetCount")
        by_index = (
            getattr(self.lib, "nvmlDeviceGetHandleByIndex_v2", None)
            or self.lib.nvmlDeviceGetHandleByIndex
        )
        self.handles = []
        for index in range(count.value):
            handle = ctypes.c_void_p()
            self._check(
                by_index(index, ctypes.byref(handle)), "nvmlDeviceGetHandleByIndex"
            )
            self.handles.append(handle)
        reasons = getattr(self.lib, "nvmlDeviceGetCurrentClocksEventReasons", None)
        self._reasons = reasons or getattr(
            self.lib, "nvmlDeviceGetCurrentClocksThrottleReasons", None
        )

    @staticmethod
    def _check(code: int, what: str) -> None:
        if code != 0:
            raise RuntimeError(f"{what} failed with NVML error {code}")

    def _uint(self, function: str, handle: Any, *args: Any) -> int | None:
        value = ctypes.c_uint()
        fn = getattr(self.lib, function, None)
        if fn is None or fn(handle, *args, ctypes.byref(value)) != 0:
            return None
        return value.value

    def describe(self) -> list[dict[str, Any]]:
        devices = []
        for index, handle in enumerate(self.handles):
            name = ctypes.create_string_buffer(96)
            uuid = ctypes.create_string_buffer(96)
            self.lib.nvmlDeviceGetName(handle, name, 96)
            self.lib.nvmlDeviceGetUUID(handle, uuid, 96)
            current, pending = ctypes.c_uint(), ctypes.c_uint()
            mig_fn = getattr(self.lib, "nvmlDeviceGetMigMode", None)
            mig = None
            if (
                mig_fn is not None
                and mig_fn(handle, ctypes.byref(current), ctypes.byref(pending)) == 0
            ):
                mig = bool(current.value)
            devices.append(
                {
                    "index": index,
                    "name": name.value.decode(errors="replace"),
                    "uuid": uuid.value.decode(errors="replace"),
                    "mig_enabled": mig,
                    "power_limit_w": (
                        self._uint("nvmlDeviceGetEnforcedPowerLimit", handle) or 0
                    )
                    / 1000
                    or None,
                    "max_sm_clock_mhz": self._uint(
                        "nvmlDeviceGetMaxClockInfo", handle, 1
                    ),
                }
            )
        return devices

    def sample(self, index: int) -> dict[str, Any]:
        handle = self.handles[index]
        utilization = _Utilization()
        memory = _Memory()
        row: dict[str, Any] = {"device": index}
        if (
            self.lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(utilization))
            == 0
        ):
            row["util_gpu"] = utilization.gpu
            row["util_mem"] = utilization.memory
        if self.lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)) == 0:
            row["mem_used_mb"] = memory.used / 2**20
        power = self._uint("nvmlDeviceGetPowerUsage", handle)
        if power is not None:
            row["power_w"] = power / 1000
        row["sm_clock_mhz"] = self._uint("nvmlDeviceGetClockInfo", handle, 1)
        row["mem_clock_mhz"] = self._uint("nvmlDeviceGetClockInfo", handle, 2)
        row["temp_c"] = self._uint("nvmlDeviceGetTemperature", handle, 0)
        row["pstate"] = self._uint("nvmlDeviceGetPerformanceState", handle)
        if self._reasons is not None:
            mask = ctypes.c_ulonglong()
            if self._reasons(handle, ctypes.byref(mask)) == 0:
                row["clock_reasons"] = [
                    name for bit, name in THROTTLE_REASONS.items() if mask.value & bit
                ]
        return row


class DeviceSampler:
    """Background NVML poller writing ``device-metrics.jsonl``."""

    def __init__(self, output: Path, period_s: float = 0.1):
        self.output = output
        self.period = period_s
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.error: str | None = None
        self.samples = 0

    def start(self) -> DeviceSampler:
        try:
            self.nvml = Nvml()
        except (OSError, RuntimeError, AttributeError) as exc:
            self.error = f"NVML unavailable: {exc}"
            return self
        (self.output / "device-info.json").write_text(
            json.dumps(self.nvml.describe(), indent=2) + "\n"
        )
        self.thread = threading.Thread(
            target=self._run, name="trainxray-nvml", daemon=True
        )
        self.thread.start()
        return self

    def _run(self) -> None:
        with (self.output / "device-metrics.jsonl").open("w") as handle:
            next_tick = time.monotonic()
            while not self.stop_event.is_set():
                stamp = time.time_ns()
                for index in range(len(self.nvml.handles)):
                    try:
                        row = self.nvml.sample(index)
                    except Exception as exc:  # keep sampling other devices
                        self.error = f"NVML sample failed: {exc}"
                        continue
                    row["timestamp_ns"] = stamp
                    handle.write(json.dumps(row, separators=(",", ":")) + "\n")
                    self.samples += 1
                handle.flush()
                next_tick += self.period
                self.stop_event.wait(max(0.0, next_tick - time.monotonic()))

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2)


# -- permission / coexistence probe -----------------------------------------------


def probe_hardware_profiling() -> dict[str, Any]:
    """Non-destructive: what hardware profiling would work here, and why not."""
    result: dict[str, Any] = {"uid": os.getuid()}
    restricted = None
    try:
        for line in Path("/proc/driver/nvidia/params").read_text().splitlines():
            if line.startswith("RmProfilingAdminOnly"):
                restricted = line.split(":", 1)[1].strip() == "1"
    except OSError:
        pass
    result["profiling_admin_only"] = restricted
    is_admin = os.getuid() == 0
    try:
        status = Path("/proc/self/status").read_text()
        cap_eff = int(
            next(
                line.split()[1]
                for line in status.splitlines()
                if line.startswith("CapEff")
            ),
            16,
        )
        is_admin = is_admin or bool(cap_eff & (1 << 21))  # CAP_SYS_ADMIN
    except (OSError, StopIteration, ValueError):
        pass
    result["has_admin"] = is_admin
    dcgm = []
    for proc in Path("/proc").iterdir():
        if proc.name.isdigit():
            try:
                comm = (proc / "comm").read_text().strip()
            except OSError:
                continue
            if comm in {"nv-hostengine", "dcgm-exporter", "dcgmi"}:
                dcgm.append(comm)
    result["dcgm_processes"] = sorted(set(dcgm))
    counters_ok = restricted is False or is_admin
    result["cupti_counters_available"] = counters_ok and not dcgm
    reasons = []
    if restricted and not is_admin:
        reasons.append(
            "driver restricts GPU performance counters to admin users (RmProfilingAdminOnly=1; "
            "set NVreg_RestrictProfilingToAdminUsers=0 or run with CAP_SYS_ADMIN)"
        )
    if dcgm:
        reasons.append(
            "DCGM is running and may hold the profiling counters (pause DCGM profiling first)"
        )
    result["pc_sampling"] = (
        "available" if result["cupti_counters_available"] else "unavailable"
    )
    result["pm_sampling"] = result["pc_sampling"]
    result["reasons"] = reasons
    result["fallback"] = (
        "NVML device metrics (utilization, clocks, power, temperature, clock-event reasons)"
    )
    return result


# -- analysis ------------------------------------------------------------------------


def load_device_metrics(capture_dir: Path) -> list[dict[str, Any]]:
    path = capture_dir / "device-metrics.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def summarize_device_metrics(
    rows: list[dict[str, Any]], period_s: float = 0.1
) -> dict[str, Any]:
    by_device: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_device.setdefault(row["device"], []).append(row)
    devices = {}
    for device, samples in sorted(by_device.items()):

        def values(key: str, samples=samples) -> list[float]:
            return [s[key] for s in samples if s.get(key) is not None]

        busy = [s for s in samples if (s.get("util_gpu") or 0) > 0]
        slow = [
            s for s in samples if SLOWDOWN_REASONS & set(s.get("clock_reasons") or [])
        ]
        reason_seconds: dict[str, float] = {}
        for s in samples:
            for reason in s.get("clock_reasons") or []:
                reason_seconds[reason] = reason_seconds.get(reason, 0.0) + period_s
        clocks_busy = [s["sm_clock_mhz"] for s in busy if s.get("sm_clock_mhz")]
        devices[str(device)] = {
            "samples": len(samples),
            "util_gpu_mean": statistics.fmean(values("util_gpu"))
            if values("util_gpu")
            else None,
            "util_gpu_busy_fraction": len(busy) / len(samples) if samples else None,
            "power_w_max": max(values("power_w"), default=None),
            "temp_c_max": max(values("temp_c"), default=None),
            "mem_used_mb_max": max(values("mem_used_mb"), default=None),
            "sm_clock_mhz_busy_median": statistics.median(clocks_busy)
            if clocks_busy
            else None,
            "sm_clock_mhz_busy_min": min(clocks_busy) if clocks_busy else None,
            "slowdown_fraction_of_busy": len([s for s in slow if s in busy]) / len(busy)
            if busy
            else 0.0,
            "clock_reason_seconds": {
                k: round(v, 3) for k, v in sorted(reason_seconds.items())
            },
            "episodes": slowdown_episodes(samples),
        }
    return {"present": bool(rows), "period_s": period_s, "devices": devices}


def slowdown_episodes(
    samples: list[dict[str, Any]], min_drop: float = 0.10
) -> list[dict[str, Any]]:
    """Contiguous busy intervals with a slowdown reason or SM clock below busy median by ``min_drop``."""
    busy_clocks = [
        s["sm_clock_mhz"]
        for s in samples
        if (s.get("util_gpu") or 0) > 0 and s.get("sm_clock_mhz")
    ]
    if not busy_clocks:
        return []
    reference = statistics.median(busy_clocks)
    episodes: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for s in samples:
        reasons = SLOWDOWN_REASONS & set(s.get("clock_reasons") or [])
        clock = s.get("sm_clock_mhz") or reference
        busy = (s.get("util_gpu") or 0) > 0
        hit = busy and (reasons or clock < reference * (1 - min_drop))
        if hit:
            if current is None:
                current = {
                    "start_ns": s["timestamp_ns"],
                    "reasons": set(),
                    "min_sm_clock_mhz": clock,
                    "samples": 0,
                }
                episodes.append(current)
            current["end_ns"] = s["timestamp_ns"]
            current["reasons"] |= reasons
            current["min_sm_clock_mhz"] = min(current["min_sm_clock_mhz"], clock)
            current["samples"] += 1
        else:
            current = None
    for episode in episodes:
        episode["reasons"] = sorted(episode["reasons"]) or ["clock_drop"]
        episode["reference_sm_clock_mhz"] = reference
    return episodes[:100]


def device_condition(
    rows: list[dict[str, Any]], start_ns: int, end_ns: int, device: int | None = None
) -> dict[str, Any] | None:
    """Device state during [start, end): used to annotate detector findings."""
    window = [
        r
        for r in rows
        if start_ns <= r["timestamp_ns"] < end_ns
        and (device is None or r["device"] == device)
    ]
    if not window:
        return None
    reasons: dict[str, int] = {}
    for r in window:
        for reason in SLOWDOWN_REASONS & set(r.get("clock_reasons") or []):
            reasons[reason] = reasons.get(reason, 0) + 1
    clocks = [r["sm_clock_mhz"] for r in window if r.get("sm_clock_mhz")]
    fractions = {k: v / len(window) for k, v in sorted(reasons.items())}
    return {
        "samples": len(window),
        # A condition, not a cause: co-located work can both slow kernels and
        # push the device into its power cap.
        "throttled": any(f >= 0.5 for f in fractions.values()),
        "slowdown_reasons": fractions,
        "sm_clock_mhz_median": statistics.median(clocks) if clocks else None,
        "power_w_max": max(
            (r["power_w"] for r in window if r.get("power_w") is not None), default=None
        ),
        "temp_c_max": max(
            (r["temp_c"] for r in window if r.get("temp_c") is not None), default=None
        ),
        "util_gpu_mean": statistics.fmean(
            r["util_gpu"] for r in window if r.get("util_gpu") is not None
        )
        if any(r.get("util_gpu") is not None for r in window)
        else None,
    }
