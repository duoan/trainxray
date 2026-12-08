import os
from types import SimpleNamespace

import pytest

import trainxray.compiled_operators as capture
import trainxray.fused_launches as fused


@pytest.fixture
def launcher(monkeypatch):
    class Launcher:
        inductor_meta = {"kernel_name": "triton_fused_0"}

        def run(self, *args, **kwargs):
            return args, kwargs

    monkeypatch.setattr(fused, "CachingAutotuner", Launcher)
    yield Launcher
    fused.uninstall_fused_launch_capture()


def test_generated_launch_has_fused_identity_and_balanced_install(
    launcher, monkeypatch
):
    calls = []

    def call(name, original, args, kwargs, frame, **metadata):
        calls.append((name, frame.f_code.co_filename, metadata))
        return original(*args, **kwargs)

    monkeypatch.setattr(
        capture,
        "_state",
        SimpleNamespace(
            pid=os.getpid(),
            source_details=lambda *args: {"aot_id": ["0_forward"]},
            call=call,
        ),
    )
    original = launcher.run
    fused.install_fused_launch_capture()
    installed = launcher.run
    fused.install_fused_launch_capture()
    assert launcher.run is installed
    assert launcher().run(3, stream=7) == ((3,), {"stream": 7})
    assert calls[0][0] == "triton_fused_0"
    assert calls[0][1] == __file__
    assert calls[0][2] == {
        "record_name": "inductor::triton_fused_0",
        "execution": "compiled fused launch",
    }
    fused.uninstall_fused_launch_capture()
    assert launcher.run is original


@pytest.mark.parametrize(
    "state",
    [
        None,
        SimpleNamespace(pid=-1),
        SimpleNamespace(pid=os.getpid(), source_details=lambda *args: {"aot_id": []}),
    ],
)
def test_unrecorded_call_preserves_original(launcher, monkeypatch, state):
    monkeypatch.setattr(capture, "_state", state)
    fused.install_fused_launch_capture()
    assert launcher().run(9, stream=2) == ((9,), {"stream": 2})
