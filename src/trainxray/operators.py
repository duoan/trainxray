"""Eager operator submission spans correlated with CUPTI external correlation IDs.

This deliberately expensive diagnostic never reads tensor values or synchronizes CUDA.
The Python dispatch mode captures the calling thread (including ordinary backward
execution); arbitrary Python threads do not inherit it. Autograd engine worker
coverage depends on PyTorch's dispatch-state propagation. Backward node ownership
is assigned to the deepest forward invocation that created the node, bounded by
input graphs and autograd creation sequence numbers. Unknown or ambiguous nodes
remain unattributed. Fused/custom nodes describe their owning invocation, not an
invented decomposition of their internal derivatives.
CPU spans describe submission time, not GPU execution time. Join their IDs with
CUPTI external-correlation/API/activity records for actual GPU attribution.
"""

from __future__ import annotations

import ctypes
import itertools
import json
import os
import sys
import threading
import time
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

# Disjoint from TrainingTimeline's small sequential event-marker IDs.
_IDS = itertools.count(1 << 40)


def _tensors(value: Any) -> list[dict[str, Any]]:
    result = []
    visited: set[int] = set()

    def visit(item):
        if isinstance(item, torch.Tensor):
            try:
                stride = list(item.stride())
            except RuntimeError:
                stride = None
            result.append(
                {
                    "shape": list(item.shape),
                    "dtype": str(item.dtype),
                    "device": str(item.device),
                    "stride": stride,
                    "estimated_bytes": item.numel() * item.element_size(),
                }
            )
        elif isinstance(item, (tuple, list, Mapping)):
            if id(item) in visited:
                return
            visited.add(id(item))
            for child in item.values() if isinstance(item, Mapping) else item:
                visit(child)

    visit(value)
    return result


def _flops(name: str, inputs: list[dict[str, Any]]) -> int | None:
    """Dense multiply-add estimate (two FLOPs), excluding bias/addition cost."""
    shapes = [item["shape"] for item in inputs]
    if name == "aten::addmm":
        shapes = shapes[1:]
    if name in {"aten::mm", "aten::addmm"} and len(shapes) >= 2:
        a, b = shapes[:2]
        if len(a) == len(b) == 2 and a[1] == b[0]:
            return 2 * a[0] * a[1] * b[1]
    if name == "aten::bmm" and len(shapes) >= 2:
        a, b = shapes[:2]
        if len(a) == len(b) == 3 and a[0] == b[0] and a[2] == b[1]:
            return 2 * a[0] * a[1] * a[2] * b[2]
    return None


class _OperatorMode(TorchDispatchMode):
    def __init__(self, capture):
        super().__init__()
        self.capture = capture

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        capture = self.capture
        kwargs = kwargs or {}
        record = capture._begin("operator", func._schema.name, (args, kwargs))
        record["overload"] = func._schema.overload_name
        pushed = capture.library.trainxray_push(record["id"]) == 0
        record["correlated"] = pushed
        output = None
        status = "error"
        try:
            output = func(*args, **kwargs)
            status = "ok"
            return output
        finally:
            # Pop before any Python metadata work: only the actual operator launch
            # belongs to this external-correlation interval.
            if pushed:
                record["correlation_pop_ok"] = capture.library.trainxray_pop() == 0
            record["end_ns"] = time.time_ns()
            record["estimated_flops"] = _flops(record["name"], record["input_tensors"])
            capture._finish(record, output, status)


class OperatorCapture:
    """Opt-in context: ``with OperatorCapture(model, device): train()``.

    Enabled only by TRAINXRAY_OPERATORS=1. Requires CUPTI output-directory
    and injection-library environment variables. Records stream to a line-buffered
    operators-PID.jsonl file; no tensor values or completed records are retained.
    Call step() after each completed training step to remove backward hooks and
    release graph-node references. Graphs retained across step() lose ownership.
    Ownership assumes synchronous eager module forwards on the capturing thread.
    TRAINXRAY_OPERATOR_STACK_FRAMES controls bounded Python stacks (default 16,
    maximum 128). Use eager execution; compiled graphs hide individual operators.
    """

    def __init__(self, model: torch.nn.Module, device: Any):
        self.model = model
        self.device = device
        self.enabled = os.environ.get("TRAINXRAY_OPERATORS") == "1"
        self.handle = None
        self.library = None
        self.hooks = []
        self.local = threading.local()
        self.lock = threading.Lock()
        self.mode = None
        self.stack_frames = 0
        self.backward_nodes = {}
        self.backward_hooks = []

    def _stack(self):
        if not hasattr(self.local, "modules"):
            self.local.modules = []
        return self.local.modules

    def _begin(self, kind, name, inputs, module_path=None, module_type=None):
        parent = self._stack()[-1] if self._stack() else None
        backward = getattr(self.local, "backward", [])
        if kind == "operator" and backward:
            parent = backward[-1][0]
        frames = (
            traceback.extract_stack(limit=self.stack_frames + 8)
            if self.stack_frames
            else []
        )
        frames = [frame for frame in frames if frame.filename != __file__][
            -self.stack_frames :
        ]
        return {
            "kind": kind,
            "pid": os.getpid(),
            "tid": threading.get_native_id(),
            "id": next(_IDS),
            "parent_module_id": parent["id"] if parent else None,
            "module_path": module_path
            if kind == "module"
            else parent["module_path"]
            if parent
            else None,
            "module_type": module_type
            if kind == "module"
            else parent["module_type"]
            if parent
            else None,
            "name": name,
            "autograd_node": backward[-1][1]
            if kind == "operator" and backward
            else None,
            "input_tensors": _tensors(inputs),
            "stack": [
                {"filename": frame.filename, "line": frame.lineno, "name": frame.name}
                for frame in frames
            ],
            "start_ns": time.time_ns(),
        }

    def _finish(self, record, output, status):
        record.pop("_graph", None)
        record.setdefault("end_ns", time.time_ns())
        record["output_tensors"] = _tensors(output)
        record["status"] = status
        record["estimated_tensor_bytes"] = sum(
            tensor["estimated_bytes"]
            for tensor in record["input_tensors"] + record["output_tensors"]
        )
        record["tensor_bytes_kind"] = "logical_input_output_estimate_not_memory_traffic"
        with self.lock:
            assert self.handle is not None
            self.handle.write(json.dumps(record) + "\n")

    @staticmethod
    def _graph_roots(value):
        roots = set()
        visited = set()

        def visit(item):
            if isinstance(item, torch.Tensor):
                if item.grad_fn is not None:
                    roots.add(item.grad_fn)
            elif isinstance(item, (tuple, list, Mapping)):
                if id(item) in visited:
                    return
                visited.add(id(item))
                for child in item.values() if isinstance(item, Mapping) else item:
                    visit(child)

        visit(value)
        return roots

    def _map_backward(self, record, output):
        boundaries, first_sequence, ancestors = record.pop("_graph")
        # PyTorch exposes no public graph-creation counter. This diagnostic-only
        # accessor excludes older closure graphs that input boundaries cannot see.
        last_sequence = int(getattr(torch.autograd, "_get_sequence_nr")())
        owner = {key: record[key] for key in ("id", "module_path", "module_type")}
        owner["ancestors"] = ancestors
        pending = list(self._graph_roots(output))
        visited = set()
        while pending:
            node = pending.pop()
            if node in visited or node in boundaries:
                continue
            visited.add(node)
            # AccumulateGrad (UINT64_MAX) and pre-existing closure/buffer graphs
            # are outside this invocation, even if reachable from its outputs.
            if not first_sequence <= node._sequence_nr() < last_sequence:
                continue
            pending.extend(
                child for child, _ in node.next_functions if child is not None
            )
            if node not in self.backward_nodes:
                self.backward_nodes[node] = owner

                def prehook(grad_outputs, node=node):
                    if not hasattr(self.local, "backward"):
                        self.local.backward = []
                    self.local.backward.append(
                        (self.backward_nodes.get(node), node.name())
                    )

                def posthook(grad_inputs, grad_outputs):
                    self.local.backward.pop()

                self.backward_hooks.append(node.register_prehook(prehook))
                self.backward_hooks.append(node.register_hook(posthook))
            else:
                previous = self.backward_nodes[node]
                if previous is None:
                    continue
                if previous["id"] in ancestors:
                    self.backward_nodes[node] = owner
                elif (
                    record["id"] not in previous["ancestors"]
                    and previous["id"] != record["id"]
                ):
                    # A shared node reached through unrelated invocations is not
                    # owned exclusively by either module.
                    self.backward_nodes[node] = None

    def step(self):
        """Release ownership hooks/graph references after backward completes."""
        for hook in self.backward_hooks:
            hook.remove()
        self.backward_hooks.clear()
        self.backward_nodes.clear()
        self.local.backward = []

    def __enter__(self):
        if not self.enabled:
            return self
        if self.handle is not None:
            raise RuntimeError("OperatorCapture contexts cannot be nested or reused")
        self.stack_frames = max(
            0, min(128, int(os.environ.get("TRAINXRAY_OPERATOR_STACK_FRAMES", "16")))
        )
        directory = Path(os.environ["TRAINXRAY_DIR"])
        self.library = ctypes.CDLL(os.environ["CUDA_INJECTION64_PATH"])
        self.library.trainxray_push.argtypes = [ctypes.c_uint64]
        self.library.trainxray_push.restype = ctypes.c_int
        self.library.trainxray_pop.argtypes = []
        self.library.trainxray_pop.restype = ctypes.c_int
        self.handle = (directory / f"operators-{os.getpid()}.jsonl").open(
            "w", buffering=1
        )
        try:
            for path, module in self.model.named_modules():

                def before(mod, args, kwargs, path=path):
                    record = self._begin(
                        "module",
                        type(mod).__name__,
                        (args, kwargs),
                        path,
                        type(mod).__name__,
                    )
                    record["_graph"] = (
                        self._graph_roots((args, kwargs)),
                        int(getattr(torch.autograd, "_get_sequence_nr")()),
                        tuple(parent["id"] for parent in self._stack()),
                    )
                    self._stack().append(record)

                def after(mod, args, kwargs, output, path=path):
                    if self._stack() and self._stack()[-1]["module_path"] == path:
                        record = self._stack().pop()
                        status = "error" if sys.exc_info()[0] else "ok"
                        if status == "ok":
                            self._map_backward(record, output)
                        self._finish(record, output, status)

                self.hooks.append(
                    module.register_forward_pre_hook(before, with_kwargs=True)
                )
                self.hooks.append(
                    module.register_forward_hook(
                        after, with_kwargs=True, always_call=True
                    )
                )
            self.mode = _OperatorMode(self)
            self.mode.__enter__()
        except BaseException:
            self._cleanup()
            raise
        return self

    def _cleanup(self):
        self.step()
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        while self._stack():
            self._finish(self._stack().pop(), None, "error")
        if self.handle:
            self.handle.close()

    def __exit__(self, exc_type, exc_value, tb):
        if self.enabled:
            try:
                if self.mode is not None:
                    self.mode.__exit__(exc_type, exc_value, tb)
            finally:
                self._cleanup()
