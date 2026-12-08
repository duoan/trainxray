"""Timestamped external Python stacks, without importing code in the target.

Each cpu-PID.jsonl line is a cpu_sample with pid, OS tid (falling back to
Python thread ID), python_thread_id, start_ns/end_ns bracketing the actual
py-spy subprocess, timestamp_ns at their midpoint, uncertainty_ns equal to the
rounded-up half interval, active/owns_gil flags, and leaf-first frames containing
name/filename/line. All timestamps use Unix epoch nanoseconds. The interval is
measurement uncertainty, not a claim that the thread ran for that duration.

cpu-status-PID.json reports state, attempts, sample_count (thread stacks),
successful_dumps, error_count, and the last ten errors. Missing tools, empty
stacks and failed/timeout dumps never become successful samples. This module
uses only the standard library; py-spy runs in a separate process.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Sequence, TypedDict


class _SamplerStatus(TypedDict):
    pid: int
    rate_hz: float
    state: str
    attempts: int
    sample_count: int
    successful_dumps: int
    error_count: int
    errors: list[str]
    clock: str
    sampler: str


def discover_py_spy() -> list[str]:
    """Find py-spy on PATH or in uv's local archive; never install packages."""
    binary = shutil.which("py-spy")
    if binary:
        return [binary]
    cache = Path(os.environ.get("UV_CACHE_DIR", Path.home() / ".cache" / "uv"))
    for binary_path in sorted((cache / "archive-v0").glob("*/bin/py-spy")):
        if binary_path.is_file() and os.access(binary_path, os.X_OK):
            return [str(binary_path)]
    raise RuntimeError(
        "py-spy is unavailable: put it on PATH or install it in uv's cache"
    )


class CpuSampler:
    """Call start() once and stop() to flush samples and return final status.

    output is a capture directory. executable may be a path or command sequence.
    The default 2-second dump timeout bounds stop latency, including a hung spy.
    Target ptrace permissions must be granted by the caller; this class never
    changes system permissions or ptrace_scope.
    """

    def __init__(
        self,
        pid: int,
        output: str | Path,
        rate: float = 10,
        executable: str | Sequence[str] | None = None,
        sample_timeout: float = 2,
    ):
        if pid <= 0 or not math.isfinite(rate) or rate <= 0:
            raise ValueError("pid and sampling rate must be positive")
        if not math.isfinite(sample_timeout) or sample_timeout <= 0:
            raise ValueError("sample_timeout must be positive")
        self.pid = pid
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.samples_path = self.output / f"cpu-{pid}.jsonl"
        self.status_path = self.output / f"cpu-status-{pid}.json"
        self.rate = rate
        self.sample_timeout = sample_timeout
        self.command = (
            [executable]
            if isinstance(executable, str)
            else list(executable)
            if executable is not None
            else None
        )
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._status: _SamplerStatus = {
            "pid": pid,
            "rate_hz": rate,
            "state": "created",
            "attempts": 0,
            "sample_count": 0,
            "successful_dumps": 0,
            "error_count": 0,
            "errors": [],
            "clock": "unix_epoch_ns",
            "sampler": "py-spy dump",
        }

    def _error(self, message: str) -> None:
        self._status["error_count"] += 1
        self._status["errors"] = [*self._status["errors"], message][-10:]

    def _write_status(self) -> None:
        temporary = self.status_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self._status, indent=2) + "\n")
        temporary.replace(self.status_path)

    def start(self) -> CpuSampler:
        if self._status["state"] != "created":
            raise RuntimeError("CPU sampler can only be started once")
        self.samples_path.touch(exist_ok=False)
        try:
            if self.command is None:
                self.command = discover_py_spy()
            if not self.command:
                raise RuntimeError("Empty py-spy command")
        except RuntimeError as exc:
            self._error(str(exc))
            self._status["state"] = "failed"
            self._write_status()
            return self
        self._status["state"] = "running"
        self._write_status()
        self._thread = threading.Thread(
            target=self._run, name=f"cpu-sampler-{self.pid}", daemon=True
        )
        self._thread.start()
        return self

    def _sample(self) -> None:
        self._status["attempts"] += 1
        command = [
            *(self.command or []),
            "dump",
            "--pid",
            str(self.pid),
            "--json",
            "--full-filenames",
            "--nonblocking",
        ]
        try:
            start = time.time_ns()
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=self.sample_timeout,
                check=False,
            )
            end = time.time_ns()
            if result.returncode:
                raise RuntimeError(
                    f"py-spy exited {result.returncode}: {result.stderr.strip()[:2000]}"
                )
            stacks = json.loads(result.stdout)
            if not isinstance(stacks, list) or not stacks:
                raise ValueError("py-spy returned no thread stacks")
            records = []
            for stack in stacks:
                frames = [
                    {
                        "name": frame["name"],
                        "filename": frame["filename"],
                        "line": frame["line"],
                    }
                    for frame in stack["frames"]
                ]
                if not frames:
                    continue
                records.append(
                    {
                        "kind": "cpu_sample",
                        "pid": stack.get("pid", self.pid),
                        "tid": stack.get("os_thread_id") or stack["thread_id"],
                        "python_thread_id": stack["thread_id"],
                        "os_thread_id": stack.get("os_thread_id"),
                        "tid_source": "os" if stack.get("os_thread_id") else "python",
                        "start_ns": start,
                        "end_ns": end,
                        "timestamp_ns": (start + end) // 2,
                        "uncertainty_ns": (end - start + 1) // 2,
                        "active": stack.get("active"),
                        "owns_gil": stack.get("owns_gil"),
                        "frames": frames,
                    }
                )
            if not records:
                raise ValueError("py-spy returned no nonempty thread stacks")
            with self.samples_path.open("a") as stream:
                for record in records:
                    stream.write(json.dumps(record) + "\n")
            self._status["successful_dumps"] += 1
            self._status["sample_count"] += len(records)
        except (
            OSError,
            subprocess.SubprocessError,
            ValueError,
            KeyError,
            TypeError,
        ) as exc:
            self._error(f"{type(exc).__name__}: {exc}")
        except RuntimeError as exc:
            self._error(str(exc))

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                started = time.monotonic()
                self._sample()
                self._write_status()
                self._stop.wait(max(0, 1 / self.rate - (time.monotonic() - started)))
        except Exception as exc:
            self._error(f"Sampler thread failed: {type(exc).__name__}: {exc}")

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(self.sample_timeout + 1)
            if self._thread.is_alive():
                self._error("Sampler did not stop within its subprocess timeout")
        self._status["state"] = (
            "partial"
            if self._status["sample_count"] and self._status["error_count"]
            else "complete"
            if self._status["sample_count"]
            else "failed"
        )
        self._write_status()
        return dict(self._status)
