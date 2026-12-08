"""Opt-in training boundaries with asynchronous GPU markers, without torch.profiler."""

from __future__ import annotations

import ctypes
import json
import os
import statistics
import threading
import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_manual_timelines = 0


def manual_timeline_count() -> int:
    """Hand-instrumented timelines created in this process (auto-steps defers to them)."""
    return _manual_timelines


def is_straggler_duration(duration_ms: float, window: Sequence[float]) -> bool:
    """Detect a step-duration outlier using rolling median and MAD."""
    if len(window) < 8:
        return False
    med = float(statistics.median(window))
    deviations = [abs(x - med) for x in window]
    mad = float(statistics.median(deviations))
    threshold = med + max(5.0 * 1.4826 * mad, 0.25 * med)
    return duration_ms > threshold


class TrainingTimeline:
    """Record submission spans and separately correlated GPU stream boundaries."""

    def __init__(self, device: Any, auto: bool = False):
        global _manual_timelines
        if not auto:
            _manual_timelines += 1
        self.auto = auto
        self.enabled = (
            os.environ.get("TRAINXRAY_LAYERS") == "1"
            or os.environ.get("TRAINXRAY_AUTO_STEPS") == "1"
        )
        self.flight = os.environ.get("TRAINXRAY_MODE") == "flight"
        self.device = device
        self.handle = None
        self.steps_handle = None
        self.active: dict[str, Any] | None = None
        self.step_record: dict[str, Any] | None = None
        self.step_phases: dict[str, float] = {}
        self.sequence = 0
        self.pending: list[Any] = []
        self.library: Any = None
        self._semantic_buffer: deque[str] = deque(maxlen=128)
        self._step_window: deque[float] = deque(maxlen=64)
        self._baseline_step = int(os.environ.get("TRAINXRAY_BASELINE_STEP", "10"))
        self._cooldown_steps = int(os.environ.get("TRAINXRAY_DUMP_COOLDOWN", "50"))
        self._last_dump_step = -1000
        self._baseline_dumped = False
        self._last_step: int | None = None
        self._step_count = 0
        self._agent: Any = None
        self._agent_address = os.environ.get("TRAINXRAY_AGENT_SOCKET")
        if self.enabled:
            directory = Path(os.environ["TRAINXRAY_DIR"])
            self.handle = (directory / f"semantics-{os.getpid()}.jsonl").open("w")
            if self.flight:
                self.steps_handle = (directory / f"steps-{os.getpid()}.jsonl").open("w")
            self.library = ctypes.CDLL(os.environ["CUDA_INJECTION64_PATH"])
            self.library.trainxray_push.argtypes = [ctypes.c_uint64]
            self.library.trainxray_push.restype = ctypes.c_int
            self.library.trainxray_pop.restype = ctypes.c_int
            if self.flight:
                self.library.trainxray_trigger_dump.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_int64,
                ]
                self.library.trainxray_trigger_dump.restype = ctypes.c_int

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self.end_step(incomplete=exc_type is not None)
            if (
                self.enabled
                and self.flight
                and not self._baseline_dumped
                and self._step_count > 0
                and self._last_step is not None
            ):
                self._trigger_dump(b"baseline_exit", self._last_step)
        finally:
            if self._agent is not None:
                self._agent.close()
            if self.steps_handle:
                self.steps_handle.close()
            if self.handle:
                self.handle.close()

    def _send_agent(self, record: dict[str, Any]) -> None:
        """Best effort, never blocks training: drop the record on any failure."""
        if not self._agent_address:
            return
        import socket

        try:
            if self._agent is None:
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                address = self._agent_address
                sock.connect("\0" + address[1:] if address.startswith("@") else address)
                sock.setblocking(False)
                sock.send(
                    (
                        json.dumps(
                            {"kind": "hello", "source": "timeline", "pid": os.getpid()}
                        )
                        + "\n"
                    ).encode()
                )
                self._agent = sock
            self._agent.send((json.dumps({"kind": "step", **record}) + "\n").encode())
        except OSError:
            if self._agent is not None:
                self._agent.close()
            self._agent = None
            self._agent_address = None  # stop retrying in the hot loop

    def _trigger_dump(self, reason: bytes, step: int) -> None:
        if self.handle and self._semantic_buffer:
            for line in self._semantic_buffer:
                self.handle.write(line)
            self.handle.flush()
            self._semantic_buffer.clear()
        if self.library is not None:
            self.library.trainxray_trigger_dump(reason, step)

    def _marker(self) -> int | None:
        import torch

        # Bound retained event objects. A saturated recorder reports missing markers
        # instead of blocking training or allowing memory to grow indefinitely.
        if len(self.pending) >= 4096:
            self.pending = [event for event in self.pending if not event.query()]
            if len(self.pending) >= 4096:
                return None
        self.sequence += 1
        marker = self.sequence
        if self.library.trainxray_push(marker) != 0:
            return None
        try:
            event = torch.cuda.Event(enable_timing=True)
            event.record(torch.cuda.current_stream(self.device))
            self.pending.append(event)
        finally:
            result = self.library.trainxray_pop()
        return marker if result == 0 else None

    def _begin(self, name: str, kind: str, step: int) -> dict[str, Any]:
        record = {
            "kind": kind,
            "name": name,
            "step": step,
            "pid": os.getpid(),
            "tid": threading.get_native_id(),
            "start_ns": time.time_ns(),
            "begin_marker": self._marker(),
        }
        return record

    def _end(self, record: dict[str, Any], incomplete: bool = False):
        record["end_marker"] = None if incomplete else self._marker()
        record["end_ns"] = time.time_ns()
        record["incomplete"] = incomplete
        line = json.dumps(record) + "\n"
        if self.flight:
            self._semantic_buffer.append(line)
            if record.get("kind") == "phase":
                dur_ms = (record["end_ns"] - record["start_ns"]) / 1e6
                name = str(record["name"])
                self.step_phases[name] = self.step_phases.get(name, 0.0) + dur_ms
        else:
            assert self.handle is not None
            self.handle.write(line)

    def begin_step(self, step: int):
        if not self.enabled:
            return
        self.end_step()
        self.pending = [event for event in self.pending if not event.query()]
        self.step_phases = {}
        self.step_record = self._begin(f"step {step}", "step", step)

    def phase(self, name: str):
        if not self.enabled or self.step_record is None:
            return
        if os.environ.get("TRAINXRAY_PROVENANCE") == "1":
            from trainxray.host_ops import set_host_phase

            set_host_phase(name)
        if self.active is not None:
            self._end(self.active)
        self.active = self._begin(name, "phase", self.step_record["step"])

    def end_step(self, incomplete: bool = False):
        if not self.enabled:
            return
        if os.environ.get("TRAINXRAY_PROVENANCE") == "1":
            from trainxray.host_ops import set_host_phase

            set_host_phase(None)
        if self.active is not None:
            self._end(self.active, incomplete)
            self.active = None
        if self.step_record is not None:
            self._end(self.step_record, incomplete)
            if self.flight and not incomplete:
                step_num = int(self.step_record["step"])
                dur_ms = (
                    self.step_record["end_ns"] - self.step_record["start_ns"]
                ) / 1e6
                is_straggler = step_num > self._baseline_step and is_straggler_duration(
                    dur_ms, self._step_window
                )
                self._last_step = step_num
                self._step_count += 1
                step_entry = {
                    "step": step_num,
                    "source": "auto" if self.auto else "manual",
                    "pid": os.getpid(),
                    "duration_ms": dur_ms,
                    "phases": self.step_phases,
                    "is_straggler": is_straggler,
                    "timestamp_ns": self.step_record["end_ns"],
                }
                if self.steps_handle is not None:
                    self.steps_handle.write(json.dumps(step_entry) + "\n")
                    self.steps_handle.flush()
                self._send_agent(step_entry)
                if not self._baseline_dumped and step_num >= self._baseline_step:
                    self._baseline_dumped = True
                    self._last_dump_step = step_num
                    self._trigger_dump(b"baseline", step_num)
                elif (
                    is_straggler
                    and step_num - self._last_dump_step >= self._cooldown_steps
                ):
                    self._last_dump_step = step_num
                    self._trigger_dump(b"straggler", step_num)
                if step_num > 0:
                    self._step_window.append(dur_ms)
            self.step_record = None
            self.step_phases = {}
        if self.handle:
            self.handle.flush()
