import json
import types

import pytest
import torch
from torch._inductor.select_algorithm import extern_kernels

import trainxray.compiled_operators as capture
import trainxray.compiler_sources as compiler_sources


class NativeFunction:
    def __init__(self, function):
        self.function = function

    def __call__(self, *args):
        return self.function(*args)


@pytest.fixture
def environment(monkeypatch, tmp_path):
    calls = []
    native = types.SimpleNamespace(
        trainxray_push=NativeFunction(
            lambda marker: calls.append(("push", marker)) or 0
        ),
        trainxray_pop=NativeFunction(lambda: calls.append(("pop", None)) or 0),
    )
    monkeypatch.setenv("CUDA_INJECTION64_PATH", "fake.so")
    monkeypatch.setattr(capture.ctypes, "CDLL", lambda path: native)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    yield tmp_path, calls
    capture._close()


def rows(directory):
    return [
        json.loads(line)
        for line in next(directory.glob("operators-*.jsonl")).read_text().splitlines()
    ]


def generated(directory, source_nodes="linear"):
    source = directory / "generated.py"
    text = (
        "# AOT ID: ['0_forward']\n"
        "def call(extern, left, right):\n"
        f"    # Topologically Sorted Source Nodes: [{source_nodes}], Original ATen: [aten.mm]\n"
        "    # [Provenance debug handles] extern_kernels.mm:3\n"
        "    return extern.mm(left, right)\n"
    )
    source.write_text(text)
    artifacts = directory / "compiler-artifacts" / "forward"
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "output_code.py").write_text(text)
    (artifacts / "inductor_provenance_tracking_node_mappings.json").write_text(
        json.dumps(
            {
                "cppCodeToPost": {"extern_kernels.mm:3": ["mm"]},
                "postToPre": {
                    "mm": [value.strip() for value in source_nodes.split(",")]
                },
            }
        )
    )
    scope = {}
    exec(compile(source.read_text(), str(source), "exec"), scope)
    return scope["call"]


def write_fx(directory, nodes):
    path = directory / f"compiler-fx-{capture.os.getpid()}.jsonl"
    path.write_text("".join(json.dumps(node) + "\n" for node in nodes))


def node(name, path, module_type="torch.nn.modules.linear.Linear"):
    return {
        "node": name,
        "modules": {
            "root": ["L['self'].model", "<class 'modeling.AutoregressiveLM'>"],
            "deep": [f"L['self'].model.{path}", f"<class '{module_type}'>"],
        },
    }


def test_generated_call_precise_shapes_source_candidates_and_balanced_ids(environment):
    directory, calls = environment
    write_fx(directory, [node("linear", "model.layers.0.q_proj")])
    original = getattr(extern_kernels, "mm")
    capture.install_compiled_operator_capture(directory)
    call = generated(directory)
    output = call(extern_kernels, torch.ones(2, 3), torch.ones(3, 4))
    assert output.shape == (2, 4)
    row = rows(directory)[0]
    assert row["id"] >= 1 << 40
    assert calls == [("push", row["id"]), ("pop", None)]
    assert row["name"] == "aten::mm"
    assert row["execution"] == "compiled external call"
    assert row["captured_in_cuda_graph"] is True
    assert row["generated_source"]["line"] == 5
    assert row["generated_source"]["name"] == "call"
    assert row["source_nodes"] == ["linear"]
    assert row["original_aten"] == ["aten.mm"]
    assert row["module_path"] == "model.layers.0.q_proj"
    assert row["module_type"] == "Linear"
    assert row["input_tensors"][0]["shape"] == [2, 3]
    assert row["output_tensors"][0]["shape"] == [2, 4]
    assert row["estimated_flops"] == 48
    capture._close()
    assert getattr(extern_kernels, "mm") is original


def test_reinstall_refreshes_fx_without_duplicate_wrappers_or_records(environment):
    directory, calls = environment
    write_fx(directory, [])
    capture.install_compiled_operator_capture(directory)
    wrapper = getattr(extern_kernels, "mm")
    write_fx(directory, [node("linear", "model.layers.1.q_proj")])
    capture.install_compiled_operator_capture(directory)
    assert getattr(extern_kernels, "mm") is wrapper
    generated(directory)(extern_kernels, torch.ones(2, 3), torch.ones(3, 4))
    assert len(rows(directory)) == 1
    assert rows(directory)[0]["module_path"] == "model.layers.1.q_proj"
    assert len(calls) == 2


def test_ambiguous_static_origins_do_not_claim_a_unique_module(environment):
    directory, _ = environment
    write_fx(
        directory,
        [
            node("linear", "model.layers.0.q_proj"),
            node("linear", "model.layers.1.q_proj"),
        ],
    )
    capture.install_compiled_operator_capture(directory)
    generated(directory)(extern_kernels, torch.ones(2, 3), torch.ones(3, 4))
    row = rows(directory)[0]
    assert row["module_path"] is None
    assert row["module_type"] is None
    assert len(row["module_candidates"]) == 2


def test_failing_external_call_pops_and_streams_error(environment):
    directory, calls = environment
    capture.install_compiled_operator_capture(directory)
    with pytest.raises(RuntimeError):
        generated(directory)(extern_kernels, torch.ones(2, 7), torch.ones(3, 4))
    assert len(calls) == 2
    assert calls[-1][0] == "pop"
    assert rows(directory)[0]["status"] == "error"


def test_failed_push_does_not_pop_or_claim_correlation(environment, monkeypatch):
    directory, calls = environment
    capture.install_compiled_operator_capture(directory)
    assert capture._state is not None
    monkeypatch.setattr(capture._state.library, "trainxray_push", lambda marker: 1)
    getattr(extern_kernels, "mm")(torch.ones(2, 3), torch.ones(3, 4))
    assert calls == []
    assert rows(directory)[0]["correlated"] is False


def test_out_buffers_are_outputs_and_metadata_never_reads_values(
    environment, monkeypatch
):
    directory, _ = environment
    capture.install_compiled_operator_capture(directory)
    left, right, output = torch.ones(2, 3), torch.ones(3, 4), torch.empty(2, 4)
    monkeypatch.setattr(
        torch.Tensor, "item", lambda *args: pytest.fail("tensor values read")
    )
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda *args: pytest.fail("CUDA synchronized")
    )
    getattr(extern_kernels, "mm")(left, right, out=output)
    row = rows(directory)[0]
    assert len(row["input_tensors"]) == 2
    assert len(row["output_tensors"]) == 1
    assert row["estimated_tensor_bytes"] == (6 + 12 + 8) * 4


def test_source_cache_is_bounded_and_source_is_never_executed(environment, monkeypatch):
    directory, _ = environment
    capture.install_compiled_operator_capture(directory)
    monkeypatch.setattr(compiler_sources, "_SOURCE_FILES", 2)
    assert capture._state is not None
    for index in range(4):
        source = directory / f"source-{index}.py"
        source.write_text(
            "raise RuntimeError('must not execute')\n# Topologically Sorted Source Nodes: [linear], Original ATen: [aten.mm]\n"
        )
        assert capture._state.origins(str(source), 3) == (["linear"], ["aten.mm"])
    assert len(capture._state.sources) == 2


def test_metadata_write_failure_preserves_result_and_original_error(environment):
    directory, calls = environment
    capture.install_compiled_operator_capture(directory)
    assert capture._state is not None
    capture._state.handle.close()
    call = generated(directory)
    output = call(extern_kernels, torch.ones(2, 3), torch.ones(3, 4))
    assert output.shape == (2, 4)
    with pytest.raises(RuntimeError, match="cannot be multiplied"):
        call(extern_kernels, torch.ones(2, 3), torch.ones(2, 4))
    assert len([entry for entry in calls if entry[0] == "push"]) == 2
    assert len([entry for entry in calls if entry[0] == "pop"]) == 2
    errors = next(directory.glob("compiled-operator-errors-*.jsonl")).read_text()
    assert "write metadata" in errors


def test_metadata_preparation_failure_preserves_math(environment, monkeypatch):
    directory, calls = environment
    capture.install_compiled_operator_capture(directory)
    assert capture._state is not None
    monkeypatch.setattr(
        capture._state,
        "resolve",
        lambda *args: (_ for _ in ()).throw(OSError("source unavailable")),
    )
    output = generated(directory)(extern_kernels, torch.ones(2, 3), torch.ones(3, 4))
    assert output.shape == (2, 4)
    assert not calls
    assert (
        "source unavailable"
        in next(directory.glob("compiled-operator-errors-*.jsonl")).read_text()
    )


def test_close_preserves_later_wrappers_that_copy_marker(environment):
    import functools

    directory, _ = environment
    original = getattr(extern_kernels, "mm")
    capture.install_compiled_operator_capture(directory)
    installed = getattr(extern_kernels, "mm")

    @functools.wraps(installed)
    def outer(*args, **kwargs):
        return installed(*args, **kwargs)

    setattr(extern_kernels, "mm", outer)
    try:
        capture._close()
        assert getattr(extern_kernels, "mm") is outer
        assert outer(torch.ones(2, 3), torch.ones(3, 4)).shape == (2, 4)
    finally:
        setattr(extern_kernels, "mm", original)
