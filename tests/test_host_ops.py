"""CPU-only phase dispatch tests use fake capture state and real ATen operations."""

import os
import threading
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _get_current_dispatch_mode

import trainxray.compiled_operators as compiled
import trainxray.host_ops as host


@pytest.fixture
def capture(monkeypatch):
    calls = []

    def call(name, original, args, kwargs, frame, **metadata):
        calls.append(dict(name=name, filename=frame.f_code.co_filename, **metadata))
        return original(*args, **kwargs)

    monkeypatch.setenv("TRAINXRAY_PROVENANCE", "1")
    monkeypatch.setattr(compiled, "_state", SimpleNamespace(pid=os.getpid(), call=call))
    yield calls
    host.set_host_phase(None)


def test_known_host_phase_records_actual_aten_and_disables_before_compile(capture):
    left, right = torch.ones(2), torch.ones(2)
    host.set_host_phase("optimizer")
    result = left + right
    host.set_host_phase("forward_loss")
    _ = left + right
    assert result.shape == (2,)
    assert len(capture) == 1
    assert capture[0]["name"] == "add"
    assert capture[0]["record_name"] == "aten::add"
    assert capture[0]["execution"] == "eager host phase"
    assert capture[0]["extra_metadata"] == {"phase": "optimizer"}
    assert host._active is None


def test_repeated_or_changed_host_phase_updates_without_nested_modes(capture):
    tensor = torch.ones(2)
    host.set_host_phase("data_to_device")
    mode = host._active
    host.set_host_phase("data_to_device")
    assert host._active is mode
    host.set_host_phase("gradient_processing")
    assert host._active is mode
    _ = tensor * 2
    host.set_host_phase("logging_eval_checkpoint")
    _ = tensor + 1
    host.set_host_phase("backward")
    assert [call["extra_metadata"]["phase"] for call in capture] == [
        "gradient_processing",
        "logging_eval_checkpoint",
    ]
    assert _get_current_dispatch_mode() is not mode


@pytest.mark.parametrize("flag", [None, "0", "true"])
def test_strict_opt_in(capture, monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv("TRAINXRAY_PROVENANCE")
    else:
        monkeypatch.setenv("TRAINXRAY_PROVENANCE", flag)
    host.set_host_phase("optimizer")
    torch.ones(2)
    assert capture == []
    assert host._active is None


@pytest.mark.parametrize("state", [None, SimpleNamespace(pid=-1)])
def test_requires_live_same_pid_compiled_capture(capture, monkeypatch, state):
    monkeypatch.setattr(compiled, "_state", state)
    host.set_host_phase("optimizer")
    assert host._active is None


@pytest.mark.parametrize("phase", [None, "unknown", "forward_loss", "backward"])
def test_cleanup_exits_even_after_environment_flag_removed(capture, monkeypatch, phase):
    host.set_host_phase("optimizer")
    mode = host._active
    monkeypatch.delenv("TRAINXRAY_PROVENANCE")
    host.set_host_phase(phase)
    assert host._active is None
    assert _get_current_dispatch_mode() is not mode


def test_other_thread_cannot_control_owner_mode(capture):
    host.set_host_phase("optimizer")
    mode = host._active
    errors = []

    def worker():
        try:
            host.set_host_phase(None)
        except RuntimeError as exc:
            errors.append(str(exc))

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert errors and "owning main thread" in errors[0]
    assert host._active is mode


def test_worker_cannot_silently_enable_missing_main_thread_coverage(capture):
    errors = []

    def worker():
        try:
            host.set_host_phase("optimizer")
        except RuntimeError as exc:
            errors.append(str(exc))

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(timeout=5)
    assert errors and "worker coverage is unavailable" in errors[0]
    assert host._active is None


def test_unrelated_dispatch_context_is_not_popped(capture):
    class Other(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    host.set_host_phase("optimizer")
    mode = host._active
    with Other() as other:
        with pytest.raises(RuntimeError, match="another dispatch mode"):
            host.set_host_phase(None)
        assert _get_current_dispatch_mode() is other
        assert host._active is mode
    host.set_host_phase(None)


def test_fork_guard_detaches_without_exiting_inherited_context(capture, monkeypatch):
    host.set_host_phase("optimizer")
    mode = host._active
    assert mode is not None
    pid = os.getpid()
    with monkeypatch.context() as patch:
        patch.setattr(host.os, "getpid", lambda: pid + 1)
        host.set_host_phase(None)
        assert host._active is None
        assert _get_current_dispatch_mode() is mode
        tensor = torch.ones(1)
        assert tensor.shape == (1,)
        assert capture == []
    # Simulated fork shares the real test thread's TLS; restore its bookkeeping
    # to close the context after checking that the child path left it untouched.
    host._active = mode
    host.set_host_phase(None)
