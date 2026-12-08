import json
import types
from collections.abc import Callable

import pytest
from torch._inductor import debug

import trainxray.codegen_provenance as capture


def node(name="mm", *, modules=True, backward=True, invocation="123@1"):
    meta = {
        "seq_nr": 35,
        "stack_trace": "model.py:23",
        "partitioner_tag": "is_backward",
    }
    if modules:
        meta["fwd_nn_module_stack" if backward else "nn_module_stack"] = {
            invocation: ("L['self'].model.layers.0.q_proj", type("Linear", (), {})),
        }
    return types.SimpleNamespace(
        name=name, target="aten.mm.default", meta=meta, graph=object()
    )


@pytest.fixture
def environment(monkeypatch, tmp_path):
    calls = []

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        return 7

    monkeypatch.setattr(debug, "set_kernel_post_grad_provenance_tracing", original)
    monkeypatch.setattr(capture, "_aot_identity", lambda: ["0_backward"])
    yield tmp_path, calls, original
    capture._close()


def rows(directory):
    return [
        json.loads(line)
        for line in next(directory.glob("compiler-origins-*.jsonl"))
        .read_text()
        .splitlines()
    ]


def installed_hook() -> Callable[..., int | None]:
    # The fixture installs a compiler function that accepts synthetic schedules.
    return debug.set_kernel_post_grad_provenance_tracing


def test_observer_preserves_function_and_records_exact_backward_owner(environment):
    directory, calls, original = environment
    capture.install_codegen_provenance(directory)
    schedule = types.SimpleNamespace(origin_node=node(), origins=[])
    assert installed_hook()(schedule, "extern_kernels.mm", is_extern=True) == 7
    row = rows(directory)[0]
    assert len(calls) == 1
    assert row["aot_id"] == ["0_backward"]
    assert row["provenance_handle"] == "extern_kernels.mm:7"
    origin = row["origin_nodes"][0]
    assert origin["role"] == "exact"
    assert origin["source_module_invocation"] == "123@1"
    assert origin["seq_nr"] == 35
    assert (
        origin["fwd_nn_module_stack"]["123@1"][0] == "L['self'].model.layers.0.q_proj"
    )
    capture._close()
    assert debug.set_kernel_post_grad_provenance_tracing is original


def test_fused_node_without_own_stack_preserves_contributors(environment):
    directory, _, _ = environment
    capture.install_codegen_provenance(directory)
    schedule = types.SimpleNamespace(
        origin_node=node("fused_addmm", modules=False),
        origins=[node("left"), node("right", invocation="123")],
    )
    installed_hook()(schedule, "extern_kernels.addmm", is_extern=True)
    origins = rows(directory)[0]["origin_nodes"]
    assert origins[0]["fwd_nn_module_stack"] == {}
    assert [item["role"] for item in origins] == ["exact", "contributor", "contributor"]


def test_install_is_idempotent_and_original_errors_are_preserved(
    environment, monkeypatch
):
    directory, calls, _ = environment
    capture.install_codegen_provenance(directory)
    wrapper = installed_hook()
    capture.install_codegen_provenance(directory)
    assert debug.set_kernel_post_grad_provenance_tracing is wrapper
    schedule = types.SimpleNamespace(origin_node=node(), origins=[])
    wrapper(schedule, "extern_kernels.mm", is_extern=True)
    assert len(calls) == 1
    monkeypatch.setattr(
        capture._state,
        "record",
        lambda *args: (_ for _ in ()).throw(ValueError("metadata failed")),
    )
    assert wrapper(schedule, "extern_kernels.mm", is_extern=True) == 7
    errors = next(directory.glob("compiler-origin-errors-*.jsonl")).read_text()
    assert "metadata failed" in errors


def test_nonextern_calls_preserve_all_contributor_origins(environment):
    directory, calls, _ = environment
    capture.install_codegen_provenance(directory)
    schedules = [
        types.SimpleNamespace(
            node=types.SimpleNamespace(origins=[node("first"), node("second")])
        ),
        types.SimpleNamespace(node=None),
    ]
    assert installed_hook()(schedules, "triton_fused", is_extern=False) == 7
    assert calls
    recorded = rows(directory)
    assert recorded[0]["is_extern"] is False
    assert [item["role"] for item in recorded[0]["origin_nodes"]] == [
        "contributor",
        "contributor",
    ]


def test_forked_state_close_skips_inherited_lock_and_parent_status(environment):
    directory, _, _ = environment
    capture.install_codegen_provenance(directory)
    state = capture._state
    assert state is not None
    original_pid, original_lock = state.pid, state.lock

    class ForbiddenLock:
        def __enter__(self):
            pytest.fail("acquired inherited lock")

        def __exit__(self, *args):
            pass

    try:
        state.pid += 1
        setattr(state, "lock", ForbiddenLock())
        state.close()
        assert not list(directory.glob("codegen-status-*.json"))
    finally:
        state.pid, state.lock = original_pid, original_lock


def test_close_preserves_later_third_party_wrapper(environment, monkeypatch):
    import functools

    directory, _, _ = environment
    capture.install_codegen_provenance(directory)
    observer = debug.set_kernel_post_grad_provenance_tracing

    @functools.wraps(observer)
    def third_party(*args, **kwargs):
        return observer(*args, **kwargs)

    monkeypatch.setattr(debug, "set_kernel_post_grad_provenance_tracing", third_party)
    capture._close()
    assert debug.set_kernel_post_grad_provenance_tracing is third_party


def test_original_compiler_failure_is_propagated_unchanged(environment, monkeypatch):
    directory, _, _ = environment
    error = RuntimeError("original compiler failure")

    def failing(*args, **kwargs):
        raise error

    monkeypatch.setattr(debug, "set_kernel_post_grad_provenance_tracing", failing)
    capture.install_codegen_provenance(directory)
    with pytest.raises(RuntimeError) as caught:
        installed_hook()(None, "extern_kernels.mm", True)
    assert caught.value is error
    assert rows(directory) == []
