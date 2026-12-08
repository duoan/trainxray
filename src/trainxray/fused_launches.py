"""Opt-in source correlation around actual generated Triton launch calls."""

from __future__ import annotations

import functools
import os
import sys
from typing import Any

from torch._inductor.runtime.triton_heuristics import CachingAutotuner

_original: Any = None
_wrapper: Any = None


def install_fused_launch_capture() -> None:
    """Preserve launch behavior, including cached launchers and CUDA graphs."""
    global _original, _wrapper
    if _wrapper is not None and CachingAutotuner.run is _wrapper:
        return
    import trainxray.compiled_operators as compiled_operators

    original = CachingAutotuner.run
    _original = original

    @functools.wraps(original)
    def run(launcher, *args, **kwargs):
        state = compiled_operators._state
        if state is None or state.pid != os.getpid():
            return original(launcher, *args, **kwargs)
        frame = sys._getframe(1)
        # Only the generated call site proves which fused source is running.
        # Internal benchmarking calls without that caller are not assigned one.
        try:
            generated = bool(
                state.source_details(frame.f_code.co_filename, frame.f_lineno)["aot_id"]
            )
        except Exception as exc:
            state.error("generated source lookup", exc)
            generated = False
        if not generated:
            return original(launcher, *args, **kwargs)
        symbol = launcher.inductor_meta.get("kernel_name", "triton_kernel")
        return state.call(
            symbol,
            lambda *a, **kw: original(launcher, *a, **kw),
            args,
            kwargs,
            frame,
            record_name=f"inductor::{symbol}",
            execution="compiled fused launch",
        )

    _wrapper = run
    setattr(CachingAutotuner, "run", run)


def uninstall_fused_launch_capture() -> None:
    global _original, _wrapper
    if _wrapper is not None and CachingAutotuner.run is _wrapper:
        CachingAutotuner.run = _original
    _wrapper = _original = None
