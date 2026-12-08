"""Zero-code training step and phase detection (RFC P1).

Enabled by ``trainxray capture --auto-steps``: a ``sitecustomize`` on the
target's ``PYTHONPATH`` waits for ``import torch`` and then installs three
global hooks, so training scripts need no ``TrainingTimeline`` calls:

* ``torch.optim`` global step pre/post hooks: the first optimizer that steps is
  the *leader*; its post hook closes step N and opens step N+1;
* ``torch.autograd.backward`` (which ``Tensor.backward`` calls): backward
  start and end;
* a one-shot global module forward pre hook, armed at each step start and after
  each backward, removed on first fire: the first grad-enabled top-level
  forward. It fires outside compiled regions (``torch.compile`` of a module
  calls it from the eager wrapper); inside a compiled function it stays armed
  and the forward is folded into the preceding phase.

Phases per step: ``data`` (optimizer end to first forward: input pipeline and
host bookkeeping), ``forward``, ``backward``, ``gradient_processing``
(backward end to optimizer start: clipping, all-reduce waits, scaler), and
``optimizer``. Gradient accumulation repeats forward/backward within a step;
durations accumulate per phase. Steps are emitted through the same
``TrainingTimeline`` as manual instrumentation (GPU markers, flight steps,
straggler dumps, agent streaming). A script that creates its own
``TrainingTimeline`` disables auto detection.
"""

from __future__ import annotations

import atexit
import os
import sys
from typing import Any

_installed: AutoSteps | None = None


class AutoSteps:
    def __init__(self, torch: Any):
        self.torch = torch
        self.timeline: Any = None
        self.step = 0
        self.leader: int | None = None
        self.in_step = False
        self.forward_seen = False
        self.forward_handle: Any = None
        self.backward_depth = 0
        self.disabled = False
        self.counts = {"steps": 0, "forwards": 0, "backwards": 0, "optimizer_steps": 0}

    # -- lifecycle ----------------------------------------------------------

    def _active(self) -> bool:
        if self.disabled:
            return False
        from trainxray import semantics

        if semantics.manual_timeline_count() > 0:
            self.disabled = True  # the script instruments itself; stay out of the way
            self._disarm()
            return False
        return True

    def _ensure_timeline(self) -> Any:
        if self.timeline is None:
            from trainxray.semantics import TrainingTimeline

            torch = self.torch
            device = (
                torch.device("cuda", torch.cuda.current_device())
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
            self.timeline = TrainingTimeline(device, auto=True)
        return self.timeline

    def _begin_step(self, first_phase: str) -> None:
        if self.step == 0:
            from trainxray.parallel import write_coordinates

            write_coordinates()
        timeline = self._ensure_timeline()
        timeline.begin_step(self.step)
        timeline.phase(first_phase)
        self.in_step = True
        self.forward_seen = first_phase == "forward"

    def _arm(self) -> None:
        if self.forward_handle is None:
            from torch.nn.modules.module import register_module_forward_pre_hook

            self.forward_handle = register_module_forward_pre_hook(self._on_forward)

    def _disarm(self) -> None:
        if self.forward_handle is not None:
            self.forward_handle.remove()
            self.forward_handle = None

    # -- hooks --------------------------------------------------------------

    def _on_forward(self, _module: Any, _args: Any) -> None:
        torch = self.torch
        if torch.compiler.is_compiling() or not torch.is_grad_enabled():
            return None  # stay armed: eval/no_grad forwards are not training phases
        self._disarm()
        if not self._active():
            return None
        self.counts["forwards"] += 1
        if not self.in_step:
            self._begin_step("forward")
        else:
            self.forward_seen = True
            self.timeline.phase("forward")
        return None

    def _on_backward_begin(self) -> None:
        self.backward_depth += 1
        if self.backward_depth == 1 and self._active():
            self.counts["backwards"] += 1
            if not self.in_step:
                self._begin_step("backward")
            else:
                self.timeline.phase("backward")

    def _on_backward_end(self) -> None:
        self.backward_depth -= 1
        if self.backward_depth == 0 and self.in_step and self._active():
            self.timeline.phase("gradient_processing")
            self._arm()  # gradient accumulation: the next micro-batch forward

    def _on_optimizer_pre(self, optimizer: Any, _args: Any, _kwargs: Any) -> None:
        if self.leader is None:
            self.leader = id(optimizer)
        if self.in_step and self._active():
            self.timeline.phase("optimizer")

    def _on_optimizer_post(self, optimizer: Any, _args: Any, _kwargs: Any) -> None:
        if id(optimizer) != self.leader or not self._active():
            return
        self.counts["optimizer_steps"] += 1
        if self.in_step:
            self.timeline.end_step()
            self.counts["steps"] += 1
            self.step += 1
        self._begin_step("data")
        self._arm()

    def close(self) -> None:
        """At exit: drop the open step unless it reached a forward/backward."""
        self._disarm()
        timeline = self.timeline
        if timeline is None:
            return
        if self.in_step and not self.forward_seen and self.backward_depth == 0:
            # Only the trailing `data` phase after the final optimizer step:
            # that is teardown, not a step.
            timeline.active = None
            timeline.step_record = None
            timeline.step_phases = {}
        timeline.__exit__(None, None, None)


def install(torch: Any) -> AutoSteps:
    """Install global hooks once; idempotent."""
    global _installed
    if _installed is not None:
        return _installed
    import torch.autograd
    from torch.optim.optimizer import (
        register_optimizer_step_post_hook,
        register_optimizer_step_pre_hook,
    )

    auto = AutoSteps(torch)
    register_optimizer_step_pre_hook(auto._on_optimizer_pre)
    register_optimizer_step_post_hook(auto._on_optimizer_post)
    original_backward = torch.autograd.backward

    def backward(*args: Any, **kwargs: Any) -> Any:
        auto._on_backward_begin()
        try:
            return original_backward(*args, **kwargs)
        finally:
            auto._on_backward_end()

    backward.__wrapped__ = original_backward  # type: ignore[attr-defined]
    torch.autograd.backward = backward
    auto._arm()
    atexit.register(auto.close)
    _installed = auto
    return auto


_post_import: dict[str, list[Any]] = {}


class _PostImportWatcher:
    """Meta-path finder that runs callbacks right after named modules finish importing."""

    def __init__(self) -> None:
        self.busy: set[str] = set()

    def find_spec(self, name: str, path: Any = None, target: Any = None) -> Any:
        if name not in _post_import or name in self.busy:
            return None
        import importlib.util

        self.busy.add(name)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self.busy.discard(name)
        if (
            spec is None
            or spec.loader is None
            or not hasattr(spec.loader, "exec_module")
        ):
            return spec
        loader = spec.loader
        original = loader.exec_module

        def exec_module(module: Any) -> None:
            original(module)
            for callback in _post_import.pop(name, []):
                try:
                    callback(module)
                except Exception as exc:  # never break the training script
                    print(
                        f"trainxray: post-import hook for {name} failed: {exc!r}",
                        file=sys.stderr,
                    )

        loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


_watcher: _PostImportWatcher | None = None


def after_import(name: str, callback: Any) -> None:
    """Run ``callback(module)`` now if ``name`` is imported, else right after it is."""
    global _watcher
    module = sys.modules.get(name)
    if module is not None and name not in _post_import:
        callback(module)
        return
    _post_import.setdefault(name, []).append(callback)
    if _watcher is None:
        _watcher = _PostImportWatcher()
        sys.meta_path.insert(0, _watcher)


def install_on_torch_import() -> None:
    if os.environ.get("TRAINXRAY_AUTO_STEPS") == "1":
        after_import("torch", install)
        from trainxray.parallel import install as install_parallel

        after_import("torch", lambda _torch: install_parallel())
    if os.environ.get("TRAINXRAY_MEMORY") == "1":
        from trainxray.memory import install as install_memory

        after_import("torch", lambda _torch: install_memory())
    if os.environ.get("TRAINXRAY_GUARD_PROFILER") == "1":
        from trainxray.conflicts import install as install_guard

        after_import("torch", lambda _torch: install_guard())
    if os.environ.get("TRAINXRAY_STATIC_PROVENANCE") == "1":
        from trainxray.static_provenance import install as install_static

        after_import("torch", lambda _torch: install_static())
