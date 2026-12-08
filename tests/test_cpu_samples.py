"""External CPU sampling timestamps, failure reporting, and scoped ptrace smoke test."""

import json
import os
import subprocess
import sys
import time
from unittest.mock import patch

import pytest

from trainxray.cpu import CpuSampler, discover_py_spy


def test_sample_uses_actual_dump_interval_and_os_tid(tmp_path):
    payload = [
        {
            "pid": 123,
            "thread_id": 9999,
            "os_thread_id": 124,
            "active": True,
            "owns_gil": True,
            "frames": [{"name": "work", "filename": "/tmp/task.py", "line": 8}],
        }
    ]
    sampler = CpuSampler(123, tmp_path, executable="py-spy")
    with (
        patch(
            "trainxray.cpu.subprocess.run",
            return_value=subprocess.CompletedProcess([], 0, json.dumps(payload), ""),
        ) as run,
        patch("trainxray.cpu.time.time_ns", side_effect=[100, 201]),
    ):
        sampler._sample()
    record = json.loads(sampler.samples_path.read_text())
    assert record["tid"] == 124
    assert record["start_ns"] == 100
    assert record["end_ns"] == 201
    assert record["timestamp_ns"] == 150
    assert record["uncertainty_ns"] == 51
    assert record["frames"] == payload[0]["frames"]
    assert run.call_args.args[0] == [
        "py-spy",
        "dump",
        "--pid",
        "123",
        "--json",
        "--full-filenames",
        "--nonblocking",
    ]
    assert run.call_args.kwargs["timeout"] > 0


def test_failed_dump_is_explicit_and_stop_is_bounded(tmp_path):
    with patch(
        "trainxray.cpu.subprocess.run", side_effect=subprocess.TimeoutExpired([], 0.01)
    ):
        sampler = CpuSampler(123, tmp_path, executable="py-spy", rate=100)
        sampler.start()
        time.sleep(0.03)
        status = sampler.stop()
    assert status["state"] == "failed"
    assert status["sample_count"] == 0
    assert status["error_count"] > 0
    assert status["errors"]
    assert json.loads(sampler.status_path.read_text()) == status


def test_empty_dump_never_reports_success(tmp_path):
    with patch(
        "trainxray.cpu.subprocess.run",
        return_value=subprocess.CompletedProcess([], 0, "[]", ""),
    ):
        sampler = CpuSampler(123, tmp_path, executable="py-spy", rate=100).start()
        time.sleep(0.02)
        status = sampler.stop()
    assert status["state"] == "failed"
    assert status["sample_count"] == 0
    assert status["error_count"] > 0


@pytest.mark.skipif(sys.platform != "linux", reason="Scoped ptrace is Linux specific")
def test_real_py_spy_samples_named_function_with_scoped_ptrace(tmp_path):
    try:
        command = discover_py_spy()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    source = tmp_path / "target.py"
    source.write_text(
        "import ctypes, os, time\n"
        "assert ctypes.CDLL(None).prctl(0x59616d61, int(os.environ['SAMPLER_PARENT']), 0, 0, 0) == 0\n"
        "def named_sampling_work():\n"
        "    print('ready', flush=True)\n"
        "    while True: time.sleep(0.01)\n"
        "named_sampling_work()\n"
    )
    target = subprocess.Popen(
        [sys.executable, str(source)],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "SAMPLER_PARENT": str(os.getpid())},
    )
    try:
        assert target.stdout is not None
        assert target.stdout.readline().strip() == "ready"
        sampler = CpuSampler(target.pid, tmp_path, executable=command).start()
        time.sleep(0.4)
        status = sampler.stop()
        assert status["sample_count"] > 0, status
        records = [
            json.loads(line) for line in sampler.samples_path.read_text().splitlines()
        ]
        assert any(
            frame["name"] == "named_sampling_work" and frame["filename"] == str(source)
            for record in records
            for frame in record["frames"]
        )
        assert all(
            record["start_ns"] <= record["timestamp_ns"] <= record["end_ns"]
            for record in records
        )
    finally:
        target.terminate()
        target.wait(timeout=5)


def test_real_hung_sampler_subprocess_has_bounded_stop(tmp_path):
    sampler = CpuSampler(
        123,
        tmp_path,
        sample_timeout=0.05,
        executable=[sys.executable, "-c", "import time; time.sleep(30)"],
    ).start()
    deadline = time.monotonic() + 1
    while sampler._status["attempts"] == 0 and time.monotonic() < deadline:
        time.sleep(0.001)
    started = time.monotonic()
    status = sampler.stop()
    assert time.monotonic() - started < 1
    assert status["state"] == "failed"
    assert any("TimeoutExpired" in error for error in status["errors"])


def test_missing_tool_writes_failure_status(tmp_path):
    with patch(
        "trainxray.cpu.discover_py_spy", side_effect=RuntimeError("py-spy missing")
    ):
        sampler = CpuSampler(123, tmp_path).start()
    status = sampler.stop()
    assert status["state"] == "failed"
    assert status["attempts"] == 0
    assert status["errors"] == ["py-spy missing"]
    assert sampler.status_path.is_file()
