"""CPU dispatch tests; the native correlation ABI is replaced, CUDA is not needed."""

import json
import threading

import pytest
import torch

from trainxray.operators import OperatorCapture


class NativeFunction:
    def __init__(self, function):
        self.function = function

    def __call__(self, *args):
        return self.function(*args)


class Native:
    def __init__(self):
        self.calls = []
        self.depth = 0
        self.trainxray_push = NativeFunction(self.push)
        self.trainxray_pop = NativeFunction(self.pop)

    def push(self, marker):
        self.calls.append(marker)
        self.depth += 1
        return 0

    def pop(self):
        self.depth -= 1
        assert self.depth >= 0
        return 0


@pytest.fixture
def capture_env(monkeypatch, tmp_path):
    native = Native()
    monkeypatch.setenv("TRAINXRAY_OPERATORS", "1")
    monkeypatch.setenv("TRAINXRAY_DIR", str(tmp_path))
    monkeypatch.setenv("CUDA_INJECTION64_PATH", "fake.so")
    monkeypatch.setattr("trainxray.operators.ctypes.CDLL", lambda path: native)
    return native, tmp_path


def records(path):
    return [
        json.loads(line)
        for line in next(path.glob("operators-*.jsonl")).read_text().splitlines()
    ]


def test_disabled_capture_does_not_load_native_or_register_hooks(monkeypatch):
    monkeypatch.delenv("TRAINXRAY_OPERATORS", raising=False)
    monkeypatch.setattr(
        "trainxray.operators.ctypes.CDLL", lambda path: pytest.fail("loaded native")
    )
    model = torch.nn.Linear(3, 2)
    with OperatorCapture(model, "cpu"):
        model(torch.ones(1, 3))
        assert not model._forward_hooks


def test_nested_modules_shapes_correlations_and_backward(capture_env):
    native, path = capture_env
    model = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.ReLU())
    value = torch.randn(4, 3, requires_grad=True)
    with OperatorCapture(model, "cpu"):
        model(value).sum().backward()
    rows = records(path)
    ops = [row for row in rows if row["kind"] == "operator"]
    modules = [row for row in rows if row["kind"] == "module"]
    assert len(modules) == 3
    assert all(row["id"] >= 1 << 40 for row in rows)
    assert len({row["id"] for row in rows}) == len(rows)
    addmm = next(row for row in ops if row["name"] == "aten::addmm")
    assert addmm["module_path"] == "0"
    assert addmm["module_type"] == "Linear"
    linear_module = next(row for row in modules if row["module_path"] == "0")
    root_module = next(row for row in modules if row["module_path"] == "")
    assert addmm["parent_module_id"] == linear_module["id"]
    assert linear_module["parent_module_id"] == root_module["id"]
    assert addmm["output_tensors"][0]["dtype"] == "torch.float32"
    assert addmm["output_tensors"][0]["device"] == "cpu"
    assert addmm["output_tensors"][0]["shape"] == [4, 2]
    assert addmm["output_tensors"][0]["stride"] == [2, 1]
    assert addmm["estimated_flops"] == 48
    assert addmm["stack"]
    assert all(row["start_ns"] <= row["end_ns"] for row in rows)
    assert native.calls == [row["id"] for row in ops]
    assert native.depth == 0
    # Backward dispatch maps to the module invocation that created its node.
    assert any(row["name"] == "aten::mm" and row["module_path"] == "0" for row in ops)
    assert not model._forward_hooks
    assert not model[0]._forward_pre_hooks


def test_errors_balance_correlation_and_module_hooks(capture_env):
    native, path = capture_env

    class Broken(torch.nn.Module):
        def forward(self, value):
            return value @ torch.ones(7, 2)

    model = Broken()
    with pytest.raises(RuntimeError):
        with OperatorCapture(model, "cpu"):
            model(torch.ones(2, 3))
    rows = records(path)
    assert any(row["kind"] == "operator" and row["status"] == "error" for row in rows)
    assert next(row for row in rows if row["kind"] == "module")["status"] == "error"
    assert native.depth == 0
    assert not model._forward_hooks
    assert not model._forward_pre_hooks


def test_dispatch_mode_does_not_capture_unrelated_python_threads(capture_env):
    _, path = capture_env
    with OperatorCapture(torch.nn.Identity(), "cpu"):
        worker = threading.Thread(target=lambda: torch.ones(2).sin())
        worker.start()
        worker.join()
        torch.ones(2).cos()
    names = [row["name"] for row in records(path) if row["kind"] == "operator"]
    assert "aten::cos" in names
    assert "aten::sin" not in names


def test_failed_push_is_not_popped(capture_env):
    native, path = capture_env
    native.trainxray_push = NativeFunction(lambda marker: 1)
    with OperatorCapture(torch.nn.Identity(), "cpu"):
        torch.ones(2).cos()
    assert native.depth == 0
    assert all(not row["correlated"] for row in records(path))


def test_mapping_kwargs_metadata_never_reads_values_or_syncs(capture_env, monkeypatch):
    _, path = capture_env

    class MappingModule(torch.nn.Module):
        def forward(self, *, payload):
            return {"nested": (payload["value"].sin(),)}

    value = torch.ones(2, 3)
    monkeypatch.setattr(
        torch.Tensor, "item", lambda *args: pytest.fail("read tensor value")
    )
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda *args: pytest.fail("synchronized CUDA")
    )
    capture = OperatorCapture(MappingModule(), "cpu")
    with capture:
        capture.model(payload={"value": value})
    module = next(row for row in records(path) if row["kind"] == "module")
    assert module["input_tensors"][0]["shape"] == [2, 3]
    assert module["output_tensors"][0]["shape"] == [2, 3]
    assert module["estimated_tensor_bytes"] == 48


def test_earlier_pre_hook_failure_does_not_pop_parent(capture_env):
    _, path = capture_env
    model = torch.nn.Sequential(torch.nn.Identity())

    def fail(module, inputs):
        raise ValueError("external hook failure")

    existing = model[0].register_forward_pre_hook(fail)
    with pytest.raises(ValueError, match="external hook failure"):
        with OperatorCapture(model, "cpu"):
            model(torch.ones(2))
    existing.remove()
    modules = [row for row in records(path) if row["kind"] == "module"]
    assert len(modules) == 1
    assert modules[0]["module_type"] == "Sequential"
    assert modules[0]["status"] == "error"


def test_caught_child_pre_hook_error_preserves_parent_context(capture_env):
    _, path = capture_env

    class Recover(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.child = torch.nn.Identity()

        def forward(self, value):
            try:
                self.child(value)
            except ValueError:
                pass
            return value.sin()

    def fail(module, inputs):
        raise ValueError("external hook failure")

    model = Recover()
    existing = model.child.register_forward_pre_hook(fail)
    with OperatorCapture(model, "cpu"):
        model(torch.ones(2))
    existing.remove()
    sin = next(row for row in records(path) if row.get("name") == "aten::sin")
    assert sin["module_type"] == "Recover"
    assert sin["module_path"] == ""


def test_stack_limit_and_bmm_estimate(capture_env, monkeypatch):
    _, path = capture_env
    monkeypatch.setenv("TRAINXRAY_OPERATOR_STACK_FRAMES", "2")
    left = torch.ones(2, 3, 4)
    right = torch.ones(2, 4, 5)
    with OperatorCapture(torch.nn.Identity(), "cpu"):
        torch.bmm(left, right)
    row = next(row for row in records(path) if row.get("name") == "aten::bmm")
    assert row["estimated_flops"] == 240
    assert 0 < len(row["stack"]) <= 2
    assert set(row["stack"][0]) == {"filename", "line", "name"}


def test_backward_nodes_map_distinct_linear_invocations_and_step_releases(capture_env):
    _, path = capture_env
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
    capture = OperatorCapture(model, "cpu")
    with capture:
        model(torch.randn(5, 3, requires_grad=True)).sum().backward()
        assert capture.backward_nodes
        capture.step()
        assert not capture.backward_nodes
        assert not capture.backward_hooks
    rows = records(path)
    backward = [r for r in rows if r.get("autograd_node") == "AddmmBackward0"]
    mm = [r for r in backward if r["name"] == "aten::mm"]
    assert {r["module_path"] for r in mm} == {"0", "1"}
    assert len(mm) == 4
    for row in mm:
        module = next(
            r
            for r in rows
            if r["kind"] == "module" and r["id"] == row["parent_module_id"]
        )
        assert module["module_path"] == row["module_path"]


def test_reused_linear_backward_keeps_distinct_invocation_ids(capture_env):
    _, path = capture_env

    class Reused(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3, 3)

        def forward(self, value):
            return self.linear(self.linear(value))

    with OperatorCapture(Reused(), "cpu") as capture:
        capture.model(torch.randn(2, 3, requires_grad=True)).sum().backward()
        capture.step()
    backward = [
        r
        for r in records(path)
        if r.get("autograd_node") == "AddmmBackward0" and r["name"] == "aten::mm"
    ]
    assert len(backward) == 4
    assert {r["module_path"] for r in backward} == {"linear"}
    assert len({r["parent_module_id"] for r in backward}) == 2


def test_preexisting_external_graph_is_not_claimed_by_module(capture_env):
    _, path = capture_env
    value = torch.randn(2, 3, requires_grad=True)
    external = value.sin()

    class CapturedDependency(torch.nn.Module):
        def forward(self, value):
            return value * external

    with OperatorCapture(CapturedDependency(), "cpu") as capture:
        capture.model(value).sum().backward()
    rows = records(path)
    assert any(
        r.get("autograd_node") == "MulBackward0"
        and r["module_type"] == "CapturedDependency"
        for r in rows
    )
    # The SinBackward graph predates this forward, even though it is reachable
    # through a closure rather than a module input.
    assert not any(
        r.get("autograd_node") == "SinBackward0" and r["module_type"] for r in rows
    )


def test_backward_error_cleans_up_graph_hooks_and_correlation(capture_env):
    native, _ = capture_env

    class BrokenBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            return value.clone()

        @staticmethod
        def backward(ctx, *grad_outputs):
            grad_outputs[0].sin()
            raise RuntimeError("broken backward")

    class Model(torch.nn.Module):
        def forward(self, value):
            return BrokenBackward.apply(value)

    capture = OperatorCapture(Model(), "cpu")
    with pytest.raises(RuntimeError, match="broken backward"):
        with capture:
            capture.model(torch.ones(2, requires_grad=True)).sum().backward()
    assert native.depth == 0
    assert not capture.backward_nodes
    assert not capture.backward_hooks
    assert capture.local.backward == []
    assert not capture.model._forward_hooks


def test_step_keeps_output_alive_but_removes_backward_hooks(capture_env):
    _, path = capture_env
    model = torch.nn.Linear(3, 2)
    with OperatorCapture(model, "cpu") as capture:
        output = model(torch.randn(2, 3, requires_grad=True))
        output.sum().backward(retain_graph=True)
        capture.step()
        output.sum().backward()
    backward = [
        r for r in records(path) if r["kind"] == "operator" and r["name"] == "aten::mm"
    ]
    assert any(r["module_type"] == "Linear" for r in backward)
    assert any(r["module_type"] is None for r in backward)
