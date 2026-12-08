"""CPU-only loader/proxy tests; attention overload math is replaced with a fake."""

import os
from types import ModuleType, SimpleNamespace

import pytest
import torch

import trainxray.compiled_operators as compiled
import trainxray.generated_ops as generated


@pytest.fixture
def environment(monkeypatch, tmp_path):
    calls = []
    modules = {}

    class Cache:
        @classmethod
        def load_by_key_path(cls, key, path, **kwargs):
            return modules[key]

    def call(name, original, args, kwargs, frame, **metadata):
        calls.append(dict(name=name, filename=frame.f_code.co_filename, **metadata))
        # Test the real overload identity without requiring a CUDA tensor.
        assert original is torch.ops.aten._scaled_dot_product_flash_attention.default
        return args, kwargs

    monkeypatch.setenv("TRAINXRAY_PROVENANCE", "1")
    monkeypatch.setattr(generated, "PyCodeCache", Cache)
    monkeypatch.setattr(compiled, "_state", SimpleNamespace(pid=os.getpid(), call=call))
    yield Cache, modules, calls, tmp_path
    generated.uninstall_generated_op_capture()


def module(path, *, aot=True):
    text = ("# AOT ID: ['0_forward']\n" if aot else "# ordinary module\n") + (
        "import torch\naten = torch.ops.aten\n"
        "def call(value):\n"
        "    return torch.ops.aten._scaled_dot_product_flash_attention.default(value, value, value)\n"
        "def alias(value):\n"
        "    return aten._scaled_dot_product_flash_attention.default(value, value, value)\n"
        "def ordinary(value):\n"
        "    return torch.ops.aten.add.Tensor(value, value)\n"
    )
    path.write_text(text)
    result = ModuleType(path.stem)
    result.__file__ = str(path)
    exec(compile(text, str(path), "exec"), result.__dict__)
    return result


def test_generated_scoped_proxy_captures_actual_frame_and_preserves_global_ops(
    environment,
):
    cache, modules, calls, directory = environment
    source = modules["aot"] = module(directory / "aot.py")
    original_descriptor = vars(cache)["load_by_key_path"]
    original_global = torch.ops.aten._scaled_dot_product_flash_attention.default
    generated.install_generated_op_capture()
    installed = vars(cache)["load_by_key_path"]
    generated.install_generated_op_capture()
    assert vars(cache)["load_by_key_path"] is installed
    assert cache.load_by_key_path("aot", source.__file__) is source
    assert source.torch is not torch
    assert source.torch.float32 is torch.float32
    assert source.torch.nn is torch.nn
    assert source.torch.ops.aten.add is torch.ops.aten.add
    assert source.torch.ops.prims is torch.ops.prims
    assert torch.ops.aten._scaled_dot_product_flash_attention.default is original_global
    assert source.call(7) == ((7, 7, 7), {})
    assert source.alias(9) == ((9, 9, 9), {})
    assert len(calls) == 2
    assert calls[0]["name"] == "_scaled_dot_product_flash_attention"
    assert calls[0]["record_name"] == "aten::_scaled_dot_product_flash_attention"
    assert calls[0]["execution"] == "compiled ATen fallback"
    assert calls[0]["filename"] == source.__file__
    assert torch.equal(source.ordinary(torch.ones(2)), torch.full((2,), 2))
    generated.uninstall_generated_op_capture()
    assert source.torch is torch
    assert source.aten is torch.ops.aten
    assert vars(cache)["load_by_key_path"] is original_descriptor


def test_non_aot_and_non_opt_in_modules_stay_unchanged(environment, monkeypatch):
    cache, modules, calls, directory = environment
    ordinary = modules["ordinary"] = module(directory / "ordinary.py", aot=False)
    descriptor = vars(cache)["load_by_key_path"]
    monkeypatch.delenv("TRAINXRAY_PROVENANCE")
    generated.install_generated_op_capture()
    assert vars(cache)["load_by_key_path"] is descriptor
    monkeypatch.setenv("TRAINXRAY_PROVENANCE", "1")
    generated.install_generated_op_capture()
    cache.load_by_key_path("ordinary", ordinary.__file__)
    assert ordinary.torch is torch
    assert calls == []


def test_cached_module_not_double_wrapped_and_exact_restore_preserves_other_owners(
    environment,
):
    cache, modules, calls, directory = environment
    source = modules["aot"] = module(directory / "aot.py")
    generated.install_generated_op_capture()
    cache.load_by_key_path("aot", source.__file__)
    proxy = source.torch
    cache.load_by_key_path("aot", source.__file__)
    assert source.torch is proxy
    replacement = object()
    setattr(source, "torch", replacement)
    later_loader = classmethod(lambda cls, *args, **kwargs: source)
    cache.load_by_key_path = later_loader
    generated.uninstall_generated_op_capture()
    assert source.torch is replacement
    assert vars(cache)["load_by_key_path"] is later_loader
    assert source.aten is torch.ops.aten


def test_caller_and_live_state_gates_bypass_capture(environment, monkeypatch):
    cache, modules, calls, directory = environment
    source = modules["aot"] = module(directory / "aot.py")
    generated.install_generated_op_capture()
    cache.load_by_key_path("aot", source.__file__)
    # An operator proxy used outside its generated function cannot acquire that
    # function's source identity; real CPU flash-attention dispatch then errors.
    with pytest.raises((RuntimeError, NotImplementedError, TypeError)):
        source.torch.ops.aten._scaled_dot_product_flash_attention.default(1, 1, 1)
    assert calls == []
    monkeypatch.setattr(compiled, "_state", None)
    with pytest.raises((RuntimeError, NotImplementedError, TypeError)):
        source.call(1)
    assert calls == []


def test_original_loader_exception_is_preserved(environment, monkeypatch):
    cache, _, _, _ = environment

    def fail(cls, *args, **kwargs):
        raise RuntimeError("original loader failure")

    monkeypatch.setattr(cache, "load_by_key_path", classmethod(fail))
    generated.install_generated_op_capture()
    with pytest.raises(RuntimeError, match="original loader failure"):
        cache.load_by_key_path("key", "path")


def test_child_pid_does_not_instrument_or_restore_parent_modules(
    environment, monkeypatch
):
    cache, modules, _, directory = environment
    source = modules["aot"] = module(directory / "aot.py")
    other = modules["other"] = module(directory / "other.py")
    generated.install_generated_op_capture()
    cache.load_by_key_path("aot", source.__file__)
    proxy = source.torch
    descriptor = vars(cache)["load_by_key_path"]
    pid = os.getpid()
    with monkeypatch.context() as patch:
        patch.setattr(generated.os, "getpid", lambda: pid + 1)
        cache.load_by_key_path("other", other.__file__)
        generated.uninstall_generated_op_capture()
        assert source.torch is proxy
        assert other.torch is torch
        assert vars(cache)["load_by_key_path"] is descriptor
