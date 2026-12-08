"""Record actual Inductor external GEMM calls without changing compiled graphs.

Wrappers run during ordinary execution, warmup, and CUDA graph capture. Replays
skip Python: replay attribution additionally requires native graph-node identity.
Static module candidates describe generated-source origins; only a unique module
candidate is exposed as module_path/type. No tensor values or CUDA synchronization
are used. Install after each Inductor compilation to refresh FX source metadata.
"""

from __future__ import annotations

import atexit
import ctypes
import functools
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import torch
from torch._inductor.select_algorithm import extern_kernels

from trainxray.compiler_sources import CompiledSourceLookup
from trainxray.operators import _IDS, _flops, _tensors

_originals: dict[str, Any] = {}
_wrappers: dict[str, Any] = {}
_state: _CompiledCapture | None = None
_registered = False


class _CompiledCapture(CompiledSourceLookup):
    def __init__(self, directory: Path):
        super().__init__(directory)
        self.library = ctypes.CDLL(os.environ["CUDA_INJECTION64_PATH"])
        self.library.trainxray_push.argtypes = [ctypes.c_uint64]
        self.library.trainxray_push.restype = ctypes.c_int
        self.library.trainxray_pop.argtypes = []
        self.library.trainxray_pop.restype = ctypes.c_int
        self.handle = (directory / f"operators-{self.pid}.jsonl").open("a", buffering=1)
        self.lock = threading.Lock()
        self.records = 0
        self.errors = 0
        self.stack_frames = max(
            0, min(128, int(os.environ.get("TRAINXRAY_OPERATOR_STACK_FRAMES", "16")))
        )

    def _prepare(
        self,
        name,
        original,
        args,
        kwargs,
        frame,
        *,
        record_name=None,
        execution="compiled external call",
    ):
        filename, line = frame.f_code.co_filename, frame.f_lineno
        source_metadata = (
            self.resolve(filename, line)
            if execution != "eager host phase"
            else {
                "module_path": None,
                "module_type": None,
                "source_status": "host_phase_dispatch",
                "module_origin_status": "unavailable",
            }
        )
        inputs = _tensors(
            (args, {key: value for key, value in kwargs.items() if key != "out"})
        )
        stack = (
            traceback.extract_stack(limit=self.stack_frames + 4)
            if self.stack_frames
            else []
        )
        stack = [entry for entry in stack if entry.filename != __file__][
            -self.stack_frames :
        ]
        record = {
            "kind": "operator",
            "pid": self.pid,
            "tid": threading.get_native_id(),
            "id": next(_IDS),
            "parent_module_id": None,
            "name": record_name or f"aten::{name}",
            "execution": execution,
            "origin_evidence": "recorded generated launch call site"
            if record_name
            else "recorded generated extern call site",
            "generated_source": {
                "filename": filename,
                "line": line,
                "name": frame.f_code.co_name,
            }
            if execution != "eager host phase"
            else None,
            **source_metadata,
            "input_tensors": inputs,
            "stack": [
                {"filename": entry.filename, "line": entry.lineno, "name": entry.name}
                for entry in stack
            ],
            "captured_in_cuda_graph": torch.cuda.is_current_stream_capturing(),
            "estimated_flops": _flops(record_name or f"aten::{name}", inputs),
            "tensor_bytes_kind": "logical_input_output_estimate_not_memory_traffic",
            "start_ns": time.time_ns(),
        }
        if execution == "eager host phase":
            record["origin_evidence"] = "recorded ATen host-phase dispatch"
        if execution == "compiled fused launch":
            record["kernel_argument_roles"] = (
                "compiler launch arguments; input/output roles not inferred"
            )
            record["tensor_bytes_kind"] = (
                "logical_argument_footprint_estimate_not_memory_traffic"
            )
        return record

    def error(self, stage, exc):
        self.errors += 1
        if self.errors > 64 or self.pid != os.getpid():
            return
        try:
            with (self.directory / f"compiled-operator-errors-{self.pid}.jsonl").open(
                "a"
            ) as handle:
                handle.write(
                    json.dumps(
                        {"pid": self.pid, "stage": stage, "error": str(exc)[:4096]}
                    )
                    + "\n"
                )
        except Exception:
            print(
                f"Compiled operator capture failed during {stage}: {type(exc).__name__}",
                file=sys.stderr,
            )

    def call(
        self,
        name,
        original,
        args,
        kwargs,
        frame,
        *,
        record_name=None,
        execution="compiled external call",
        extra_metadata=None,
    ):
        try:
            record = self._prepare(
                name,
                original,
                args,
                kwargs,
                frame,
                record_name=record_name,
                execution=execution,
            )
        except Exception as exc:
            self.error("metadata", exc)
            return original(*args, **kwargs)
        if isinstance(extra_metadata, dict) and isinstance(
            extra_metadata.get("phase"), str
        ):
            record["phase"] = extra_metadata["phase"]
        pushed = False
        try:
            pushed = self.library.trainxray_push(record["id"]) == 0
            if not pushed:
                self.error("push correlation", RuntimeError("CUPTI push failed"))
        except Exception as exc:
            self.error("push correlation", exc)
        record["correlated"] = pushed
        output = None
        record["status"] = "error"
        try:
            output = original(*args, **kwargs)
            record["status"] = "ok"
            return output
        finally:
            if pushed:
                try:
                    record["correlation_pop_ok"] = self.library.trainxray_pop() == 0
                    if not record["correlation_pop_ok"]:
                        self.error("pop correlation", RuntimeError("CUPTI pop failed"))
                except Exception as exc:
                    self.error("pop correlation", exc)
            record["end_ns"] = time.time_ns()
            try:
                record["output_tensors"] = _tensors(output)
                record["estimated_tensor_bytes"] = sum(
                    tensor["estimated_bytes"]
                    for tensor in record["input_tensors"] + record["output_tensors"]
                )
                with self.lock:
                    self.handle.write(json.dumps(record) + "\n")
                    self.records += 1
            except Exception as exc:
                self.error("write metadata", exc)

    def close(self):
        if self.pid != os.getpid():
            return
        try:
            self.handle.close()
        except Exception as exc:
            self.error("close metadata", exc)
        try:
            (self.directory / f"compiled-operator-status-{self.pid}.json").write_text(
                json.dumps(
                    {
                        "pid": self.pid,
                        "records": self.records,
                        "errors": self.errors,
                        "complete": self.errors == 0,
                    }
                )
                + "\n"
            )
        except Exception as exc:
            self.error("write status", exc)


def _close():
    global _state
    from trainxray.fused_launches import uninstall_fused_launch_capture
    from trainxray.host_ops import set_host_phase

    set_host_phase(None)

    uninstall_fused_launch_capture()
    if _state is not None:
        _state.close()
        _state = None
    for name, original in _originals.items():
        current = getattr(extern_kernels, name)
        if current is _wrappers.get(name):
            setattr(extern_kernels, name, original)
    _originals.clear()
    _wrappers.clear()


def install_compiled_operator_capture(directory: Path) -> None:
    """Install idempotent GEMM wrappers after Inductor returns compiled code.

    Call again after lazy backward compilation to refresh compiler-fx-PID metadata.
    Wrappers preserve the original functions and compiled CUDA graph behavior.
    """
    global _state, _registered
    directory = Path(directory).resolve()
    if _state is None or _state.directory != directory or _state.pid != os.getpid():
        _close()
        _state = _CompiledCapture(directory)
    _state.refresh()
    for name in ("mm", "bmm", "addmm"):
        if name in _originals:
            continue
        original = getattr(extern_kernels, name)
        _originals[name] = original

        installed_state = _state

        @functools.wraps(original)
        def wrapper(
            *args, _name=name, _original=original, _owner=installed_state, **kwargs
        ):
            state = _state
            if state is None or state is not _owner or state.pid != os.getpid():
                return _original(*args, **kwargs)
            return state.call(_name, _original, args, kwargs, sys._getframe(1))

        _wrappers[name] = wrapper
        setattr(wrapper, "_trainxray_compiled_capture", True)
        setattr(extern_kernels, name, wrapper)
    if not _registered:
        atexit.register(_close)
        _registered = True
