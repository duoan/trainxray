"""Opt-in observation of exact Inductor external-kernel origin nodes.

Call install_codegen_provenance before Inductor compiles. The observer preserves
compiler results and exceptions, serializes metadata immediately, and retains no
FX/IR nodes. Reused module stack keys and AOT identities remain distinct. A fused
node without its own module stack does not inherit an input dependency's owner.
"""

from __future__ import annotations

import atexit
import functools
import itertools
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

_MAX_ORIGINS = 128
_MAX_STACK = 32768
_MAX_ERRORS = 64
_state: _CodegenCapture | None = None
_original: Any = None
_debug: Any = None
_observer: Any = None
_registered = False


def _aot_identity() -> list[str]:
    from torch._functorch._aot_autograd.logging_utils import get_aot_compilation_context

    # This is the same list placed in the generated '# AOT ID' header. Graph-name
    # strings add model names and compilation counters and must not be guessed.
    return list(get_aot_compilation_context()[0])


def _stack(values):
    if not isinstance(values, dict):
        return {}
    return {
        str(key): [str(value[0]), str(value[1])]
        for key, value in itertools.islice(values.items(), _MAX_ORIGINS)
        if isinstance(value, (tuple, list)) and len(value) >= 2
    }


def _node(node, role):
    meta = node.meta
    modules = _stack(meta.get("nn_module_stack"))
    forward_modules = _stack(meta.get("fwd_nn_module_stack"))
    owning_stack = forward_modules or modules
    sequence = meta.get("seq_nr")
    return {
        "node": str(node.name),
        "target": str(node.target),
        "role": role,
        "fx_graph_id": id(node.graph),
        "modules": modules,
        "fwd_nn_module_stack": forward_modules,
        "source_stack": str(meta.get("stack_trace", ""))[:_MAX_STACK],
        "seq_nr": sequence if type(sequence) is int else None,
        "partitioner_tag": str(meta.get("partitioner_tag", "")),
        "source_module_invocation": next(reversed(owning_stack))
        if owning_stack
        else None,
    }


class _CodegenCapture:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.pid = os.getpid()
        self.handle = (self.directory / f"compiler-origins-{self.pid}.jsonl").open(
            "a", buffering=1
        )
        self.lock = threading.Lock()
        self.records = 0
        self.errors = 0

    def record(self, schedule, kernel_name, handle, is_extern=True):
        exact = schedule.origin_node if is_extern else None
        origins = [_node(exact, "exact")] if exact is not None else []
        truncated = False
        contributors = (
            iter(schedule.origins)
            if is_extern
            else itertools.chain.from_iterable(
                ir_node.origins
                for item in schedule
                if (ir_node := getattr(item, "node", None)) is not None
            )
        )
        for index, node in enumerate(contributors):
            if index >= _MAX_ORIGINS:
                truncated = True
                break
            if node is not exact:
                origins.append(_node(node, "contributor"))
        row = {
            "pid": self.pid,
            "aot_id": _aot_identity(),
            "provenance_handle": f"{kernel_name}:{handle}",
            "origin_node": str(exact.name) if exact is not None else None,
            "origin_nodes": origins,
            "is_extern": is_extern,
            "origins_truncated": truncated,
            "method": "Inductor codegen origin_node and compiler-provided module stacks",
        }
        with self.lock:
            self.handle.write(json.dumps(row) + "\n")
            self.records += 1

    def error(self, exc):
        with self.lock:
            self.errors += 1
            if self.errors > _MAX_ERRORS:
                return
            try:
                with (self.directory / f"compiler-origin-errors-{self.pid}.jsonl").open(
                    "a"
                ) as handle:
                    handle.write(
                        json.dumps(
                            {
                                "pid": self.pid,
                                "time_ns": time.time_ns(),
                                "error": str(exc)[:4096],
                            }
                        )
                        + "\n"
                    )
            except OSError:
                print(
                    f"Compiler provenance observer failed: {str(exc)[:4096]}",
                    file=sys.stderr,
                )

    def close(self):
        # A forked child must not acquire inherited locks or overwrite its
        # parent's capture health status.
        if self.pid != os.getpid():
            return
        with self.lock:
            self.handle.close()
            try:
                (self.directory / f"codegen-status-{self.pid}.json").write_text(
                    json.dumps(
                        {
                            "pid": self.pid,
                            "records": self.records,
                            "observer_errors": self.errors,
                            "complete": self.errors == 0,
                        }
                    )
                    + "\n"
                )
            except OSError as exc:
                print(
                    f"Compiler provenance status could not be saved: {exc}",
                    file=sys.stderr,
                )


def _close():
    global _state, _original, _observer
    if _state is not None:
        _state.close()
        _state = None
    if _original is not None and _debug is not None:
        current = _debug.set_kernel_post_grad_provenance_tracing
        if current is _observer:
            _debug.set_kernel_post_grad_provenance_tracing = _original
    _original = None
    _observer = None


def install_codegen_provenance(directory: Path) -> None:
    """Install an idempotent observer; call only in explicit provenance mode."""
    global _state, _original, _debug, _observer, _registered
    from torch._inductor import debug

    directory = Path(directory).resolve()
    if _state is not None and (
        _state.directory != directory or _state.pid != os.getpid()
    ):
        _close()
    if _state is None:
        try:
            _state = _CodegenCapture(directory)
        except OSError as exc:
            print(
                f"Compiler provenance observer could not start: {exc}", file=sys.stderr
            )
            return
    if _original is None:
        _debug = debug
        _original = debug.set_kernel_post_grad_provenance_tracing
        original = _original

        @functools.wraps(original)
        def observer(node_schedule, kernel_name, is_extern=False):
            handle = original(node_schedule, kernel_name, is_extern)
            state = _state
            if handle is not None and state is not None and state.pid == os.getpid():
                try:
                    state.record(node_schedule, kernel_name, handle, is_extern)
                except Exception as exc:
                    state.error(exc)
            return handle

        _observer = observer
        setattr(debug, "set_kernel_post_grad_provenance_tracing", observer)
    if not _registered:
        atexit.register(_close)
        _registered = True
