import json
import subprocess
import sys

from trainxray.compiler_sources import CompiledSourceLookup


def fx(directory, nodes):
    (directory / "compiler-fx-1.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "node": name,
                    "modules": {
                        "module": [f"L['self'].model.{path}", f"<class '{kind}'>"]
                    },
                }
            )
            + "\n"
            for name, path, kind in nodes
        )
    )


def source(directory, aot, *, mapping=True, target="query_states"):
    artifact = directory / "compiler-artifacts" / aot
    artifact.mkdir(parents=True)
    path = artifact / "output_code.py"
    path.write_text(
        f"# AOT ID: ['{aot}']\n"
        "# Topologically Sorted Source Nodes: [norm, query_states, key_states], Original ATen: [aten.mul, aten.mm]\n"
        "# [Provenance debug handles] extern_kernels.mm:3\n"
        "extern_kernels.mm(left, right)\n"
    )
    if mapping:
        (artifact / "inductor_provenance_tracking_node_mappings.json").write_text(
            json.dumps(
                {
                    "cppCodeToPost": {"extern_kernels.mm:3": ["mm"]},
                    "postToPre": {"mm": [target]},
                }
            )
        )
    return path


def test_authoritative_node_mapping_excludes_upstream_dependencies(tmp_path):
    fx(
        tmp_path,
        [
            ("norm", "norm", "modeling.RMSNorm"),
            ("query_states", "q_proj", "torch.nn.Linear"),
            ("key_states", "k_proj", "torch.nn.Linear"),
        ],
    )
    query = source(tmp_path, "0_forward")
    key = source(tmp_path, "1_forward", target="key_states")
    lookup = CompiledSourceLookup(tmp_path, 1)
    query_result = lookup.resolve(str(query), 4)
    key_result = lookup.resolve(str(key), 4)
    assert query_result["module_path"] == "q_proj"
    assert key_result["module_path"] == "k_proj"
    assert query_result["source_nodes"] == ["query_states"]
    assert key_result["source_nodes"] == ["key_states"]
    assert query_result["comment_source_nodes"] == [
        "norm",
        "query_states",
        "key_states",
    ]
    assert query_result["source_status"] == "authoritative_provenance"
    assert len(lookup.mappings) == 2  # Same debug handle has different AOT owners.


def test_unmapped_backward_retains_candidates_without_claiming_module(tmp_path):
    fx(
        tmp_path,
        [
            ("norm", "norm", "modeling.RMSNorm"),
            ("query_states", "q_proj", "torch.nn.Linear"),
            ("key_states", "k_proj", "torch.nn.Linear"),
        ],
    )
    backward = source(tmp_path, "0_backward", mapping=False)
    result = CompiledSourceLookup(tmp_path, 1).resolve(str(backward), 4)
    assert result["module_path"] is None
    assert result["source_nodes"] == []
    assert len(result["module_candidates"]) == 3
    assert result["source_status"] == "source_comments_only"


def test_single_comment_candidate_without_mapping_is_still_unknown(tmp_path):
    fx(tmp_path, [("query_states", "q_proj", "torch.nn.Linear")])
    backward = source(tmp_path, "0_backward", mapping=False)
    result = CompiledSourceLookup(tmp_path, 1).resolve(str(backward), 4)
    assert result["module_path"] is None
    assert len(result["module_candidates"]) == 1


def test_malformed_mapping_does_not_claim_ownership(tmp_path):
    fx(tmp_path, [("query_states", "q_proj", "torch.nn.Linear")])
    path = source(tmp_path, "0_forward")
    path.with_name("inductor_provenance_tracking_node_mappings.json").write_text("[]")
    result = CompiledSourceLookup(tmp_path, 1).resolve(str(path), 4)
    assert result["module_path"] is None


def test_helper_does_not_import_torch():
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import trainxray.compiler_sources; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stderr


def write_codegen(
    directory,
    *,
    aot="0_backward",
    module="q_proj",
    invocation="123@1",
    exact_module=True,
):
    stack = {invocation: [f"L['self'].model.{module}", "<class 'torch.nn.Linear'>"]}
    record = {
        "pid": 1,
        "aot_id": [aot],
        "provenance_handle": "extern_kernels.mm:3",
        "origin_node": "mm",
        "origin_nodes": [
            {
                "node": "mm",
                "role": "exact",
                "fwd_nn_module_stack": stack if exact_module else {},
                "modules": {},
                "seq_nr": 35,
                "source_module_invocation": invocation if exact_module else None,
            },
            {
                "node": "dependency",
                "role": "contributor",
                "fwd_nn_module_stack": stack,
                "seq_nr": 32,
            },
        ],
    }
    with (directory / "compiler-origins-1.jsonl").open("a") as handle:
        handle.write(json.dumps(record) + "\n")


def test_recorded_backward_codegen_stack_is_authoritative_and_append_aware(tmp_path):
    path = source(tmp_path, "0_backward", mapping=False)
    lookup = CompiledSourceLookup(tmp_path, 1)
    assert lookup.resolve(str(path), 4)["module_path"] is None
    write_codegen(tmp_path)
    result = lookup.resolve(str(path), 4)
    assert result["module_path"] == "q_proj"
    assert result["source_module_invocation"] == "123@1"
    assert result["source_status"] == "authoritative_codegen_origin"
    assert result["seq_nr"] == 35
    assert result["codegen_origin_nodes"][0]["node"] == "mm"


def test_fused_codegen_origin_without_stack_does_not_inherit_contributor_owner(
    tmp_path,
):
    path = source(tmp_path, "0_backward", mapping=False)
    write_codegen(tmp_path, exact_module=False)
    result = CompiledSourceLookup(tmp_path, 1).resolve(str(path), 4)
    assert result["module_path"] is None
    assert result["source_status"] == "authoritative_codegen_origin"
    assert len(result["module_candidates"]) == 1


def test_codegen_handle_is_scoped_by_exact_aot_identity(tmp_path):
    first = source(tmp_path, "0_backward", mapping=False)
    second = source(tmp_path, "1_backward", mapping=False)
    write_codegen(tmp_path, aot="0_backward", module="q_proj", invocation="123")
    write_codegen(tmp_path, aot="1_backward", module="k_proj", invocation="456")
    lookup = CompiledSourceLookup(tmp_path, 1)
    assert lookup.resolve(str(first), 4)["module_path"] == "q_proj"
    assert lookup.resolve(str(second), 4)["module_path"] == "k_proj"
