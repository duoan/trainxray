"""Main-thread-only ATen capture during explicitly selected eager host phases.

The mode is removed before compiled forward/backward execution. It records CPU
submission and operator metadata without reading tensor values or synchronizing
CUDA. Other Python threads do not inherit coverage; phase control from another
thread raises explicitly rather than altering the main thread's dispatch stack.
"""

from __future__ import annotations

import os
import sys
import threading

from torch.utils._python_dispatch import TorchDispatchMode, _get_current_dispatch_mode

_HOST_PHASES = frozenset(
    {
        "data_to_device",
        "loss_accumulation",
        "gradient_processing",
        "optimizer",
        "logging_eval_checkpoint",
    }
)
_active: _HostMode | None = None


class _HostMode(TorchDispatchMode):
    def __init__(self, phase: str):
        super().__init__()
        self.phase = phase
        self.pid = os.getpid()
        self.tid = threading.get_ident()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        # Forked children must not touch inherited capture handles or locks.
        if self.pid != os.getpid() or os.environ.get("TRAINXRAY_PROVENANCE") != "1":
            return func(*args, **kwargs)
        if self.tid != threading.get_ident():
            raise RuntimeError(
                "Host phase capture supports the owning main thread only"
            )
        import trainxray.compiled_operators as compiled_operators

        state = compiled_operators._state
        if state is None or state.pid != self.pid:
            return func(*args, **kwargs)
        schema = func._schema.name
        return state.call(
            schema.rsplit("::", 1)[-1],
            lambda *a, **kw: func(*a, **kw),
            args,
            kwargs,
            sys._getframe(1),
            record_name=schema,
            execution="eager host phase",
            extra_metadata={"phase": self.phase},
        )


def set_host_phase(name: str | None) -> None:
    """Enable selected host phases; None, unknown, forward, or backward disable.

    Call from the main thread at phase boundaries and with None at end_step.
    An inherited mode in a forked child becomes pass-through and is detached from
    bookkeeping without exiting the parent's inherited dispatch-mode context.
    """
    global _active
    pid = os.getpid()
    if _active is not None and _active.pid != pid:
        _active = None
    if _active is not None and _active.tid != threading.get_ident():
        raise RuntimeError(
            "Host phase capture must be controlled by its owning main thread"
        )

    enabled = name in _HOST_PHASES and os.environ.get("TRAINXRAY_PROVENANCE") == "1"
    if enabled:
        import trainxray.compiled_operators as compiled_operators

        state = compiled_operators._state
        enabled = state is not None and state.pid == pid
    if not enabled:
        if _active is not None:
            if _get_current_dispatch_mode() is not _active:
                raise RuntimeError(
                    "Cannot exit host phase capture while another dispatch mode is above it"
                )
            mode, _active = _active, None
            mode.__exit__(None, None, None)
        return
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError(
            "Host phase capture supports the main thread only; worker coverage is unavailable"
        )
    assert name is not None
    if _active is not None:
        _active.phase = name
        return
    mode = _HostMode(name)
    mode.__enter__()
    _active = mode
