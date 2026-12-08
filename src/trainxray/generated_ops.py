"""Capture generated flash-attention fallbacks without changing global torch.ops.

Only AOT-generated module globals are proxied. All other operators and attributes
pass through unchanged; exact generated caller frames provide launch provenance.
Native graph-node identities separately connect replay to these capture sources.
"""

from __future__ import annotations

import atexit
import functools
import os
import sys
import weakref
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from torch._inductor.codecache import PyCodeCache

from trainxray.compiler_sources import CompiledSourceLookup

_PACKETS = frozenset(
    {
        "_scaled_dot_product_flash_attention",
        "_scaled_dot_product_flash_attention_backward",
    }
)
_original: Any = None
_installed: Any = None
_pid: int | None = None
_modules = weakref.WeakKeyDictionary()


class _Proxy:
    def __init__(self, target):
        self.target = target

    def __getattr__(self, name):
        return getattr(self.target, name)


class _Packet(_Proxy):
    def __init__(self, target, module, pid):
        super().__init__(target)
        self.module = weakref.ref(module)
        self.pid = pid
        self.overloads = {}

    def __getattr__(self, name):
        original = getattr(self.target, name)
        if not isinstance(original, torch._ops.OpOverload):
            return original
        if name not in self.overloads:

            @functools.wraps(original)
            def call(*args, **kwargs):
                if (
                    self.pid != os.getpid()
                    or os.environ.get("TRAINXRAY_PROVENANCE") != "1"
                ):
                    return original(*args, **kwargs)
                module = self.module()
                frame = sys._getframe(1)
                if (
                    module is None
                    or frame.f_globals is not module.__dict__
                    or frame.f_code.co_filename != module.__file__
                ):
                    return original(*args, **kwargs)
                import trainxray.compiled_operators as compiled

                state = compiled._state
                if state is None or state.pid != os.getpid():
                    return original(*args, **kwargs)
                schema = original._schema.name
                return state.call(
                    schema.rsplit("::", 1)[-1],
                    original,
                    args,
                    kwargs,
                    frame,
                    record_name=schema,
                    execution="compiled ATen fallback",
                )

            self.overloads[name] = call
        return self.overloads[name]


class _Aten(_Proxy):
    def __init__(self, module, pid):
        super().__init__(torch.ops.aten)
        self.module = weakref.ref(module)
        self.pid = pid
        self.packets = {}

    def __getattr__(self, name):
        original = getattr(self.target, name)
        module = self.module()
        if name not in _PACKETS or module is None:
            return original
        if name not in self.packets:
            self.packets[name] = _Packet(original, module, self.pid)
        return self.packets[name]


class _Ops(_Proxy):
    def __init__(self, aten):
        super().__init__(torch.ops)
        self.aten = aten


class _Torch(_Proxy):
    def __init__(self, aten):
        super().__init__(torch)
        self.ops = _Ops(aten)


def _instrument(module):
    if not isinstance(module, ModuleType) or module in _modules:
        return module
    filename = getattr(module, "__file__", None)
    if not isinstance(filename, str):
        return module
    try:
        with Path(filename).open() as handle:
            if not CompiledSourceLookup._aot_header(handle.readline(4096)):
                return module
    except (OSError, TypeError, AttributeError, UnicodeError):
        return module
    aten = _Aten(module, os.getpid())
    changed = {}
    for key, original, replacement in [
        ("torch", torch, _Torch(aten)),
        ("aten", torch.ops.aten, aten),
    ]:
        if module.__dict__.get(key) is original:
            module.__dict__[key] = replacement
            changed[key] = (original, replacement)
    if changed:
        _modules[module] = changed
    return module


def uninstall_generated_op_capture() -> None:
    """Restore only globals and loader descriptors still owned by this observer."""
    global _original, _installed, _pid
    if _pid != os.getpid():
        return
    for module, changed in list(_modules.items()):
        for key, (original, proxy) in changed.items():
            if module.__dict__.get(key) is proxy:
                module.__dict__[key] = original
    _modules.clear()
    if (
        _installed is not None
        and vars(PyCodeCache).get("load_by_key_path") is _installed
    ):
        setattr(PyCodeCache, "load_by_key_path", _original)
    _original = _installed = _pid = None


def install_generated_op_capture() -> None:
    """Install before Inductor compiles, only in explicit provenance mode."""
    global _original, _installed, _pid
    if os.environ.get("TRAINXRAY_PROVENANCE") != "1":
        return
    if _pid is not None and _pid != os.getpid():
        return
    if _installed is not None:
        return
    _pid = os.getpid()
    _original = vars(PyCodeCache)["load_by_key_path"]
    original = _original

    @functools.wraps(original.__func__)
    def load(cls, *args, **kwargs):
        module = original.__get__(None, cls)(*args, **kwargs)
        if _pid == os.getpid():
            _instrument(module)
        return module

    _installed = classmethod(load)
    setattr(PyCodeCache, "load_by_key_path", _installed)
    atexit.register(uninstall_generated_op_capture)
