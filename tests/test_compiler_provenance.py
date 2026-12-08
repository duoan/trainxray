import json

from trainxray.compiler import enrich_compiler


def test_compiler_symbol_join_retains_multiple_origins_without_claiming_op_ownership(
    tmp_path,
):
    (tmp_path / "compiler-1.json").write_text(
        json.dumps(
            {
                "pid": 1,
                "kernels": {
                    "graph1": {
                        "triton_fused_0": {"stack_traces": ["layer1", "layer2"]}
                    },
                    "graph2": {"triton_fused_0": {"stack_traces": ["other_call"]}},
                },
            }
        )
    )
    args: dict[str, object] = {"pid": 1, "raw_name": "triton_fused_0"}
    events = [
        {
            "cat": "kernel",
            "name": "readable",
            "args": args,
        },
        {"cat": "kernel", "name": "triton_fused_0", "args": {"pid": 2}},
        {"cat": "kernel", "name": "cutlass_gemm", "args": {"pid": 1}},
    ]
    report = enrich_compiler(tmp_path, events)
    assert report["symbol_matched_kernel_count"] == 1
    provenance = events[0]["args"]["compiler_provenance"]
    assert isinstance(provenance, dict)
    assert len(provenance["candidates"]) == 2
    assert "operator" not in events[0]["args"]
    assert "compiler_provenance" not in events[1]["args"]
    assert "compiler_provenance" not in events[2]["args"]


def test_malformed_compiler_metadata_is_reported(tmp_path):
    (tmp_path / "compiler-1.json").write_text("[]")
    assert enrich_compiler(tmp_path, [])["health_issues"]


def test_generated_source_links_fused_fx_origins_without_executing_code(tmp_path):
    (tmp_path / "compiler-1.json").write_text(json.dumps({"pid": 1, "kernels": {}}))
    (tmp_path / "compiler-fx-1.jsonl").write_text(
        json.dumps(
            {
                "node": "linear",
                "stack": "model.py:20",
                "modules": {"x": ["layer.q_proj", "Linear"]},
            }
        )
        + "\n"
    )
    artifacts = tmp_path / "compiler-artifacts"
    artifacts.mkdir()
    (artifacts / "output_code.py").write_text(
        "raise RuntimeError('must not execute')\n# Topologically Sorted Source Nodes: [linear], Original ATen: [aten.mm]\nk = async_compile.triton('triton_fused_0', 'kernel code')\n"
    )
    args: dict[str, object] = {"pid": 1}
    events = [{"cat": "kernel", "name": "triton_fused_0", "args": args}]
    report = enrich_compiler(tmp_path, events)
    assert report["symbol_matched_kernel_count"] == 1
    provenance = events[0]["args"]["compiler_provenance"]
    assert isinstance(provenance, dict)
    candidate = provenance["candidates"][0]
    assert candidate["stack_traces"] == ["model.py:20"]
    assert candidate["fx_nodes"][0]["modules"]["x"][0] == "layer.q_proj"


def test_failed_observer_is_analysis_health_error(tmp_path):
    (tmp_path / "codegen-status-1.json").write_text(
        json.dumps({"pid": 1, "complete": False, "observer_errors": 1})
    )
    (tmp_path / "compiled-operator-errors-1.jsonl").write_text(
        json.dumps({"pid": 1, "stage": "write metadata", "error": "disk full"}) + "\n"
    )
    report = enrich_compiler(tmp_path, [])
    assert any("incomplete observer" in issue for issue in report["health_issues"])
    assert any("disk full" in issue for issue in report["health_issues"])


def test_new_provenance_capture_requires_final_observer_status(tmp_path):
    (tmp_path / "capture.json").write_text(json.dumps({"provenance_schema_version": 2}))
    assert len(enrich_compiler(tmp_path, [])["health_issues"]) == 2


def test_truncated_codegen_metadata_cannot_claim_healthy_capture(tmp_path):
    (tmp_path / "codegen-status-1.json").write_text(
        json.dumps({"pid": 1, "complete": True, "observer_errors": 0, "records": 2})
    )
    (tmp_path / "compiler-origins-1.jsonl").write_text(
        json.dumps(
            {
                "pid": 1,
                "aot_id": ["0_backward"],
                "provenance_handle": "extern_kernels.mm:1",
                "origin_nodes": [],
            }
        )
        + '\n{"pid":1'
    )
    report = enrich_compiler(tmp_path, [])
    assert any(
        "record count does not match" in issue for issue in report["health_issues"]
    )
    assert any(
        "compiler-origins-1.jsonl:2" in issue for issue in report["health_issues"]
    )
