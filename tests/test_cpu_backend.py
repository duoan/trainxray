import pytest

from trainxray import cpu_backend


def fake(monkeypatch, caps=0, paranoid=4, root=False, binary=None):
    monkeypatch.setattr(cpu_backend, "_effective_caps", lambda: caps)
    monkeypatch.setattr(cpu_backend.os, "geteuid", lambda: 0 if root else 1000)
    monkeypatch.setattr(
        cpu_backend.shutil,
        "which",
        lambda name: binary if name == "ebpf-profiler" else None,
    )

    class P:
        def __init__(self, *_):
            pass

        def read_text(self):
            return f"{paranoid}\n"

    real = cpu_backend.Path
    monkeypatch.setattr(
        cpu_backend,
        "Path",
        lambda p: P() if "perf_event_paranoid" in str(p) else real(p),
    )


def test_unprivileged_auto_falls_back_with_reasons(monkeypatch):
    fake(monkeypatch)
    result = cpu_backend.select_cpu_backend("auto")
    assert result["selected"] == "pysample"
    assert any("CAP_BPF" in r for r in result["reasons"])
    assert any("perf_event_paranoid=4" in r for r in result["reasons"])
    assert any("binary" in r for r in result["reasons"])


def test_explicit_ebpf_never_falls_back(monkeypatch):
    fake(monkeypatch)
    with pytest.raises(RuntimeError, match="CAP_BPF"):
        cpu_backend.select_cpu_backend("ebpf")
    fake(
        monkeypatch,
        caps=(1 << 38) | (1 << 39),
        paranoid=2,
        binary="/usr/bin/ebpf-profiler",
    )
    assert cpu_backend.ebpf_capabilities()["missing"] == []
    with pytest.raises(RuntimeError, match="ebpf_runner_not_implemented"):
        cpu_backend.select_cpu_backend("ebpf")


def test_pysample_needs_nothing(monkeypatch):
    fake(monkeypatch)
    assert cpu_backend.select_cpu_backend("pysample") == {
        "requested": "pysample",
        "selected": "pysample",
        "reasons": [],
    }
    with pytest.raises(ValueError):
        cpu_backend.select_cpu_backend("perf")
