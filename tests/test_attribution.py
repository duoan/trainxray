"""Synthetic joins use native IDs, never remapped trace lanes or time overlap."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

from trainxray.attribution import enrich_capture
from trainxray.symbols import _demangle, describe_kernel


def write(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def operator(identifier=1 << 40, **extra) -> dict[str, Any]:
    return dict(
        id=identifier,
        kind="operator",
        name="aten::mm",
        module_path="net.proj",
        module_type="Linear",
        start_ns=1_000_000,
        end_ns=3_000_000,
        pid=42,
        tid=9,
        input_tensors=[
            {"shape": [8, 16], "dtype": "torch.bfloat16", "stride": [16, 1]}
        ],
        output_tensors=[],
        stack=["train.py:4"],
        **extra,
    )


def kernel(pid=42, correlation=7, start=0, duration=1000) -> dict[str, Any]:
    return dict(
        ph="X",
        cat="kernel",
        name="triton_poi_fused_add_relu_0",
        pid=999,
        tid=123,
        ts=start,
        dur=duration,
        args=dict(pid=pid, correlation=correlation, device=0, stream=1),
    )


def clock(realtime=0, cupti=100_000):
    return dict(kind="clock", realtime_ns=realtime, cupti_ns=cupti, uncertainty_ns=7)


def test_cutlass_metadata_and_cached_demangle():
    name = "_ZN7cutlass7Kernel2I66cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_nn_align8EEvNT_6ParamsE"
    description = describe_kernel(name)
    assert description["raw_name"] == name
    assert description["display_name"] == "BF16 GEMM (ReLU-named variant)"
    assert description["family"] == "CUTLASS"
    assert description["precision"] == "BF16"
    details = description["details"]
    assert details["epilogue_name"] == "ReLU"
    assert details["actual_activation"] == "not inferable from symbol alone"
    assert "epilogue" not in details
    assert details["tile_shape"] == [64, 64, 32]
    assert details["instruction_shape"] == [16, 8, 16]
    assert details["stages"] == 6
    assert details["accumulator"] == "FP32"
    assert details["architecture"] == "SM80"
    assert details["alignment_elements"] == 8
    _demangle.cache_clear()
    with patch("trainxray.symbols.subprocess.run", side_effect=OSError) as run:
        assert _demangle("_Zunique") == "_Zunique"
        assert _demangle("_Zunique") == "_Zunique"
        assert run.call_count == 1


def test_triton_and_unknown_names_do_not_guess_model():
    description = describe_kernel("triton_poi_fused_add_relu_0")
    assert description["display_name"] == "Triton fused ReLU + Add"
    assert description["details"]["operations"] == ["ReLU", "Add"]
    assert describe_kernel("opaque_kernel")["display_name"] == "opaque_kernel"
    assert describe_kernel("opaque_kernel")["precision"] is None


def test_exact_join_raw_pid_and_union(tmp_path):
    op = operator()
    write(tmp_path / "operators-42.jsonl", [op])
    write(
        tmp_path / "markers-42.jsonl",
        [clock(), dict(kind="external", correlation=7, external_id=op["id"])],
    )
    events = [kernel(), kernel(start=500), kernel(pid=43), kernel(correlation=8)]
    report = enrich_capture(tmp_path, events, origin=0)
    assert report["matched_kernel_count"] == 2
    assert report["unmatched_kernel_count"] == 2
    args = events[0]["args"]
    assert args["raw_name"] == "triton_poi_fused_add_relu_0"
    assert args["operator"]["id"] == op["id"]
    assert args["module_path"] == "net.proj"
    assert args["input_tensors"][0]["shape"] == [8, 16]
    assert args["stack"] == ["train.py:4"]
    assert args["attribution_method"] == "CUPTI external correlation"
    assert args["confidence"] == "exact"
    assert events[2]["args"]["confidence"] == "unavailable"
    stats = report["operator_stats"][0]
    assert stats["count"] == 1
    assert stats["cpu_ms"] == 2
    assert stats["gpu_busy_ms"] == 1.5
    assert stats["kernel_count"] == 2
    cpu = next(event for event in events if event.get("cat") == "operator")
    assert cpu["pid"] == 2_000_042
    assert cpu["tid"] == 9
    assert cpu["ts"] == 1100
    assert cpu["dur"] == 2000
    assert cpu["args"]["clock_uncertainty_ns"] == 7
    assert report["coverage"]["operators_without_kernels"] == 0


def test_nearest_clock_and_embedded_module(tmp_path):
    module = dict(
        kind="module",
        id=1,
        name="net.proj",
        module_path="net.proj",
        module_type="Linear",
        start_ns=20_000_000,
        end_ns=21_000_000,
        pid=42,
        tid=9,
    )
    write(tmp_path / "operators-42.jsonl", [operator(), module])
    write(tmp_path / "markers-42.jsonl", [clock(), clock(20_000_000, 30_000_000)])
    events = []
    report = enrich_capture(tmp_path, events, origin=1_000_000)
    span = next(e for e in events if e.get("cat") == "module")
    assert span["ts"] == 29000
    assert span["dur"] == 1000
    assert report["coverage"]["operator_count"] == 1
    assert report["module_stats"][0]["count"] == 1
    assert report["module_stats"][0]["cpu_ms"] == 1


def test_unmatched_op_and_missing_clock_explicit(tmp_path):
    write(tmp_path / "operators-42.jsonl", [operator()])
    events = [kernel()]
    report = enrich_capture(tmp_path, events, origin=0)
    assert report["coverage"]["operators_without_kernels"] == 1
    assert report["coverage"]["matched_kernel_fraction"] == 0
    assert report["health_issues"]
    assert not any(e.get("cat") == "operator" for e in events)


def test_malformed_records_and_ambiguous_ids_not_attributed(tmp_path):
    op = operator()
    write(
        tmp_path / "operators-42.jsonl",
        [op, op, {}, {"kind": "operator", "start_ns": []}],
    )
    with (tmp_path / "operators-42.jsonl").open("a") as handle:
        handle.write("{broken\n")
    write(
        tmp_path / "markers-42.jsonl",
        [clock(), dict(kind="external", correlation=7, external_id=op["id"])],
    )
    events = [kernel()]
    report = enrich_capture(tmp_path, events, origin=0)
    assert report["matched_kernel_count"] == 0
    assert len(report["health_issues"]) >= 4


def test_conflicting_external_ids_are_not_guessed(tmp_path):
    write(tmp_path / "operators-42.jsonl", [operator()])
    write(
        tmp_path / "markers-42.jsonl",
        [
            clock(),
            dict(kind="external", correlation=7, external_id=1 << 40),
            dict(kind="external", correlation=7, external_id=10),
        ],
    )
    events = [kernel()]
    report = enrich_capture(tmp_path, events, origin=0)
    assert report["matched_kernel_count"] == 0
    assert any("conflicting correlation" in issue for issue in report["health_issues"])


def test_low_namespace_operator_ids_are_invalid(tmp_path):
    write(tmp_path / "operators-42.jsonl", [operator(identifier=7)])
    write(
        tmp_path / "markers-42.jsonl",
        [clock(), dict(kind="external", correlation=7, external_id=7)],
    )
    report = enrich_capture(tmp_path, [kernel()], origin=0)
    assert report["coverage"]["operator_count"] == 0
    assert report["matched_kernel_count"] == 0
    assert report["health_issues"]


def test_malformed_markers_cannot_supply_a_match(tmp_path):
    write(tmp_path / "operators-42.jsonl", [operator()])
    write(
        tmp_path / "markers-42.jsonl",
        [
            {"kind": "external", "correlation": [7], "external_id": 1 << 40},
            {"kind": "external", "correlation": 7, "external_id": "1099511627776"},
            {"kind": "clock", "cupti_ns": 0, "realtime_ns": 0, "uncertainty_ns": None},
        ],
    )
    with (tmp_path / "markers-42.jsonl").open("a") as handle:
        handle.write("[]\n{bad\n")
    events = [kernel()]
    report = enrich_capture(tmp_path, events, origin=0)
    assert report["matched_kernel_count"] == 0
    assert events[0]["args"]["confidence"] == "unavailable"
    assert len(report["health_issues"]) == 6


def test_exact_api_launch_source_does_not_inflate_kernel_coverage(tmp_path):
    op = operator()
    write(tmp_path / "operators-42.jsonl", [op])
    write(
        tmp_path / "markers-42.jsonl",
        [
            clock(),
            dict(kind="external", correlation=7, external_id=op["id"]),
        ],
    )
    runtime = kernel()
    runtime.update(cat="runtime", name="cudaLaunchKernel")
    driver = kernel()
    driver.update(cat="driver", name="cuLaunchKernel")
    unmatched_api = kernel(correlation=9)
    unmatched_api.update(cat="runtime", name="cudaLaunchKernel")
    events = [kernel(), runtime, driver, unmatched_api]
    report = enrich_capture(tmp_path, events, origin=0)
    assert runtime["args"]["operator"]["id"] == op["id"]
    assert driver["args"]["operator"]["name"] == "aten::mm"
    assert runtime["name"] == "cudaLaunchKernel"
    assert driver["name"] == "cuLaunchKernel"
    assert runtime["args"]["confidence"] == "exact"
    assert unmatched_api["args"]["confidence"] == "unavailable"
    assert "kernel_description" not in runtime["args"]
    assert report["coverage"]["kernel_count"] == 1
    assert report["matched_kernel_count"] == 1
    assert report["operator_stats"][0]["kernel_count"] == 1
    assert report["operator_stats"][0]["gpu_busy_ms"] == 1


def test_module_coverage_is_separate_from_exact_operator_coverage(tmp_path):
    known = operator()
    unknown = operator(identifier=(1 << 40) + 1)
    unknown.update(module_path=None, module_type=None)
    root = operator(identifier=(1 << 40) + 2)
    root.update(module_path="", module_type="Network")
    write(tmp_path / "operators-42.jsonl", [known, unknown, root])
    write(
        tmp_path / "markers-42.jsonl",
        [
            clock(),
            *[
                dict(kind="external", correlation=index, external_id=op["id"])
                for index, op in enumerate((known, unknown, root), 7)
            ],
        ],
    )
    events = [kernel(correlation=index) for index in range(7, 11)]
    report = enrich_capture(tmp_path, events, origin=0)
    coverage = report["coverage"]
    assert coverage["kernel_count"] == 4
    assert coverage["matched_kernel_count"] == 3
    assert coverage["module_attributed_kernel_count"] == 2
    assert coverage["module_unattributed_kernel_count"] == 2
    assert coverage["module_attributed_kernel_fraction"] == 0.5
    assert events[1]["args"]["operator"]["module_path"] is None
    assert events[1]["args"]["module_path"] is None
    assert len(report["module_stats"]) == 2
    assert any(
        group["module_path"] == "" and group["module_type"] == "Network"
        for group in report["module_stats"]
    )


def test_backward_source_and_estimated_metrics_preserved(tmp_path):
    op = operator(
        estimated_flops=2_000_000_000,
        estimated_tensor_bytes=1024,
        tensor_bytes_kind="logical_input_output_estimate_not_memory_traffic",
        parent_module_id=19,
        autograd_node="AddmmBackward0",
        status="ok",
    )
    write(tmp_path / "operators-42.jsonl", [op])
    write(
        tmp_path / "markers-42.jsonl",
        [
            clock(),
            dict(kind="external", correlation=7, external_id=op["id"]),
        ],
    )
    events = [kernel(), kernel(start=500, duration=500)]
    report = enrich_capture(tmp_path, events, origin=0)
    source = events[0]["args"]["operator"]
    for field in ("parent_module_id", "autograd_node", "status", "tensor_bytes_kind"):
        assert source[field] == op[field]
    stats = report["operator_stats"][0]
    assert stats["estimated_flops"] == 2_000_000_000
    assert stats["known_flop_operator_count"] == 1
    assert stats["estimated_tensor_bytes"] == 1024
    assert stats["gpu_busy_ms"] == 1
    assert stats["estimated_tflops"] == 2
    assert "not a measured hardware metric" in stats["estimate_scope"]


def test_incomplete_flop_estimates_do_not_claim_group_throughput(tmp_path):
    first = operator(estimated_flops=1024, estimated_tensor_bytes=128)
    second = operator(
        identifier=(1 << 40) + 1, estimated_flops=None, estimated_tensor_bytes=256
    )
    write(tmp_path / "operators-42.jsonl", [first, second])
    write(
        tmp_path / "markers-42.jsonl",
        [
            clock(),
            dict(kind="external", correlation=7, external_id=first["id"]),
            dict(kind="external", correlation=8, external_id=second["id"]),
        ],
    )
    report = enrich_capture(tmp_path, [kernel(), kernel(correlation=8)], origin=0)
    stats = report["operator_stats"][0]
    assert stats["count"] == 2
    assert stats["estimated_flops"] == 1024
    assert stats["known_flop_operator_count"] == 1
    assert stats["matched_operator_count"] == 2
    assert stats["estimated_tflops"] is None
    assert stats["estimated_tensor_bytes"] == 384
    assert stats["known_tensor_bytes_operator_count"] == 2


def test_unmatched_known_flops_cannot_inflate_estimated_throughput(tmp_path):
    first = operator(estimated_flops=1024)
    second = operator(identifier=(1 << 40) + 1, estimated_flops=1024)
    write(tmp_path / "operators-42.jsonl", [first, second])
    write(
        tmp_path / "markers-42.jsonl",
        [
            clock(),
            dict(kind="external", correlation=7, external_id=first["id"]),
        ],
    )
    stats = enrich_capture(tmp_path, [kernel()], origin=0)["operator_stats"][0]
    assert stats["known_flop_operator_count"] == 2
    assert stats["matched_operator_count"] == 1
    assert stats["estimated_tflops"] is None


def test_graph_node_source_clone_chain_is_distinct_from_runtime_ownership(tmp_path):
    op = operator(estimated_flops=2_000_000_000, execution="compiled external call")
    write(tmp_path / "operators-42.jsonl", [op])
    write(tmp_path / "markers-42.jsonl", [clock()])
    write(
        tmp_path / "graphnodes-42.jsonl",
        [
            dict(kind="node", graph_node_id=100, external_id=op["id"]),
            dict(kind="clone", graph_node_id=200, original_graph_node_id=100),
            dict(kind="clone", graph_node_id=300, original_graph_node_id=200),
        ],
    )
    replay = kernel()
    replay["args"]["graph_node_id"] = 300
    second = kernel(start=1000)
    second["args"]["graph_node_id"] = 300
    api = kernel()
    api.update(cat="runtime", name="cudaGraphLaunch")
    api["args"]["graph_node_id"] = 300
    events = [replay, second, api]
    report = enrich_capture(tmp_path, events, origin=0)
    assert replay["args"]["confidence"] == "graph_node_source"
    assert (
        replay["args"]["attribution_method"] == "CUPTI CUDA graph node capture source"
    )
    assert replay["args"]["captured_operator"]["id"] == op["id"]
    assert replay["args"]["operator"]["execution"] == "compiled external call"
    assert replay["args"]["operator"]["captured_in_cuda_graph"] is True
    assert (
        "not a new CPU operator invocation" in replay["args"]["runtime_ownership_note"]
    )
    assert api["args"]["confidence"] == "unavailable"
    coverage = report["coverage"]
    assert coverage["kernel_count"] == 2
    assert coverage["matched_kernel_count"] == 2
    assert coverage["direct_exact_kernel_count"] == 0
    assert coverage["graph_node_source_kernel_count"] == 2
    assert coverage["graph_node_source_kernel_fraction"] == 1
    stats = report["operator_stats"][0]
    assert stats["count"] == 1
    assert stats["kernel_count"] == 2
    assert stats["graph_node_source_present"] is True
    assert stats["estimated_tflops"] is None
    assert not report["health_issues"]


def test_direct_external_id_takes_precedence_over_graph_source(tmp_path):
    direct = operator()
    captured = operator(identifier=(1 << 40) + 1)
    write(tmp_path / "operators-42.jsonl", [direct, captured])
    write(
        tmp_path / "markers-42.jsonl",
        [
            clock(),
            dict(kind="external", correlation=7, external_id=direct["id"]),
        ],
    )
    write(
        tmp_path / "graphnodes-42.jsonl",
        [dict(kind="node", graph_node_id=100, external_id=captured["id"])],
    )
    event = kernel()
    event["args"]["graph_node_id"] = 100
    report = enrich_capture(tmp_path, [event], origin=0)
    assert event["args"]["operator"]["id"] == direct["id"]
    assert event["args"]["confidence"] == "exact"
    assert report["coverage"]["direct_exact_kernel_count"] == 1
    assert report["coverage"]["graph_node_source_kernel_count"] == 0


def test_bad_graph_edges_remain_unmatched_with_health_issues(tmp_path):
    op = operator()
    write(tmp_path / "operators-42.jsonl", [op])
    write(tmp_path / "markers-42.jsonl", [clock()])
    write(
        tmp_path / "graphnodes-42.jsonl",
        [
            dict(kind="clone", graph_node_id=100, original_graph_node_id=200),
            dict(kind="clone", graph_node_id=200, original_graph_node_id=100),
            dict(kind="node", graph_node_id=300, external_id=op["id"]),
            dict(kind="node", graph_node_id=300, external_id=op["id"] + 1),
            dict(kind="clone", graph_node_id=400, original_graph_node_id=500),
            dict(kind="clone", graph_node_id=600, original_graph_node_id=700),
            dict(kind="clone", graph_node_id=600, original_graph_node_id=800),
            dict(kind="node", graph_node_id=900, external_id=op["id"]),
            dict(kind="clone", graph_node_id=900, original_graph_node_id=1000),
            dict(kind="node", graph_node_id=1000, external_id=op["id"] + 1),
            {"kind": "node", "graph_node_id": [], "external_id": op["id"]},
        ],
    )
    events = []
    for node in (100, 300, 400, 600, 900):
        event = kernel()
        event["args"]["graph_node_id"] = node
        events.append(event)
    report = enrich_capture(tmp_path, events, origin=0)
    assert report["matched_kernel_count"] == 0
    assert report["unmatched_kernel_count"] == 5
    issues = "\n".join(report["health_issues"])
    for fragment in (
        "cycle",
        "conflicting graph node source",
        "conflicting graph clone",
        "invalid graph node schema",
    ):
        assert fragment in issues


def test_graph_node_ids_are_pid_scoped_and_opt_in(tmp_path):
    write(tmp_path / "operators-42.jsonl", [operator()])
    write(
        tmp_path / "graphnodes-43.jsonl",
        [dict(kind="node", graph_node_id=100, external_id=1 << 40)],
    )
    event = kernel()
    event["args"]["graph_node_id"] = 100
    report = enrich_capture(tmp_path, [event], origin=0)
    assert report["matched_kernel_count"] == 0
    assert not any("graph node" in issue for issue in report["health_issues"])


def test_outer_semantic_external_id_does_not_hide_graph_source(tmp_path):
    captured = operator(execution="compiled external call")
    write(tmp_path / "operators-42.jsonl", [captured])
    write(
        tmp_path / "markers-42.jsonl",
        [
            clock(),
            dict(kind="external", correlation=7, external_id=12),
        ],
    )
    write(
        tmp_path / "graphnodes-42.jsonl",
        [
            dict(kind="node", graph_node_id=100, external_id=captured["id"]),
        ],
    )
    event = kernel()
    event["args"]["graph_node_id"] = 100
    report = enrich_capture(tmp_path, [event], origin=0)
    assert event["args"]["operator"]["id"] == captured["id"]
    assert event["args"]["confidence"] == "graph_node_source"
    assert report["coverage"]["direct_exact_kernel_count"] == 0
    assert report["coverage"]["graph_node_source_kernel_count"] == 1


def test_unwrapped_graph_nodes_are_coverage_gaps_not_health_errors(tmp_path):
    write(tmp_path / "operators-42.jsonl", [operator()])
    write(tmp_path / "markers-42.jsonl", [clock()])
    write(
        tmp_path / "graphnodes-42.jsonl",
        [
            dict(kind="node", graph_node_id=100, external_id=0),
            dict(kind="clone", graph_node_id=200, original_graph_node_id=100),
            dict(kind="clone", graph_node_id=300, original_graph_node_id=400),
        ],
    )
    events = []
    for node in (100, 200, 300, 500):
        event = kernel()
        event["args"]["graph_node_id"] = node
        events.append(event)
    report = enrich_capture(tmp_path, events, origin=0)
    assert report["matched_kernel_count"] == 0
    assert report["unmatched_kernel_count"] == 4
    assert report["coverage"]["graph_node_source_missing_kernel_count"] == 4
    assert report["health_issues"] == []
    assert all(event["args"]["confidence"] == "unavailable" for event in events[:4])


def test_offline_compiled_source_resolution_corrects_export_only(tmp_path, monkeypatch):
    import trainxray.attribution as attribution

    created = []

    class Lookup:
        def __init__(self, directory, pid):
            created.append((directory, pid))

        def resolve(self, filename, line):
            forward = filename == "forward.py"
            return dict(
                source_status="authoritative_provenance"
                if forward
                else "source_comments_only",
                module_origin_status="unique_authoritative_candidate"
                if forward
                else "unavailable",
                module_path="layers.0.self_attn.q_proj" if forward else None,
                module_type="Linear" if forward else None,
                source_nodes=["linear_0"] if forward else [],
                comment_source_nodes=["upstream_dependency"],
                original_aten=["aten.addmm"],
                aot_id=["graph_forward" if forward else "graph_backward"],
                provenance_handle="17" if forward else None,
                provenance_mapping_files=["compiler-artifacts/mapping.json"]
                if forward
                else [],
                module_candidates=[
                    {
                        "module_path": "layers.0.self_attn.q_proj",
                        "module_type": "Linear",
                    }
                ],
            )

    monkeypatch.setattr(attribution, "CompiledSourceLookup", Lookup)
    forward = operator(
        execution="compiled external call",
        generated_source={"filename": "forward.py", "line": 9},
        source_status="source_comments_only",
        source_nodes=["old_comment_guess"],
    )
    backward = operator(
        identifier=(1 << 40) + 1,
        execution="compiled external call",
        generated_source={"filename": "backward.py", "line": 11},
        source_status="source_comments_only",
        source_nodes=["old_backward_guess"],
    )
    write(tmp_path / "operators-42.jsonl", [forward, backward])
    original = (tmp_path / "operators-42.jsonl").read_text()
    write(
        tmp_path / "markers-42.jsonl",
        [
            clock(),
            dict(kind="external", correlation=7, external_id=forward["id"]),
            dict(kind="external", correlation=8, external_id=backward["id"]),
        ],
    )
    events = [kernel(), kernel(correlation=8)]
    report = enrich_capture(tmp_path, events, origin=0)
    front = events[0]["args"]["operator"]
    back = events[1]["args"]["operator"]
    assert created == [(tmp_path, 42)]
    assert front["module_path"] == "layers.0.self_attn.q_proj"
    assert front["source_nodes"] == ["linear_0"]
    assert front["provenance_handle"] == "17"
    assert front["provenance_mapping_files"] == ["compiler-artifacts/mapping.json"]
    assert front["capture_source_metadata"]["module_path"] == "net.proj"
    assert back["module_path"] is None
    assert back["source_nodes"] == []
    assert back["comment_source_nodes"] == ["upstream_dependency"]
    assert back["source_status"] == "source_comments_only"
    assert report["coverage"]["module_attributed_kernel_count"] == 1
    assert (tmp_path / "operators-42.jsonl").read_text() == original


def test_missing_source_cache_preserves_only_recorded_authoritative_owner(tmp_path):
    proven = operator(
        execution="compiled external call",
        source_status="authoritative_provenance",
        module_origin_status="unique_authoritative_candidate",
        source_nodes=["linear_0"],
        generated_source={"filename": str(tmp_path / "missing.py"), "line": 9},
    )
    guessed = operator(
        identifier=(1 << 40) + 1,
        execution="compiled external call",
        source_status="source_comments_only",
        source_nodes=["old_guess"],
        generated_source={"filename": str(tmp_path / "missing.py"), "line": 11},
    )
    write(tmp_path / "operators-42.jsonl", [proven, guessed])
    write(
        tmp_path / "markers-42.jsonl",
        [
            clock(),
            dict(kind="external", correlation=7, external_id=proven["id"]),
            dict(kind="external", correlation=8, external_id=guessed["id"]),
        ],
    )
    events = [kernel(), kernel(correlation=8)]
    enrich_capture(tmp_path, events, origin=0)
    source = events[0]["args"]["operator"]
    assert source["source_status"] == "authoritative_provenance"
    assert source["offline_source_status"] == "source_unavailable"
    assert source["module_path"] == "net.proj"
    unknown = events[1]["args"]["operator"]
    assert unknown["module_path"] is None
    assert unknown["source_nodes"] == []
    assert unknown["source_status"] == "source_unavailable"


def test_attribution_import_does_not_import_torch():
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import trainxray.attribution; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_missing_cache_retains_recorded_codegen_owner_for_fused_launch(tmp_path):
    source = operator(
        execution="compiled fused launch",
        source_status="authoritative_codegen_origin",
        origin_nodes=[{"role": "exact", "node": "mm_backward"}],
        generated_source={"filename": str(tmp_path / "missing.py"), "line": 8},
    )
    write(tmp_path / "operators-42.jsonl", [source])
    write(
        tmp_path / "markers-42.jsonl",
        [clock(), {"kind": "external", "correlation": 7, "external_id": source["id"]}],
    )
    event = kernel()
    enrich_capture(tmp_path, [event], origin=0)
    assert event["args"]["operator"]["module_path"] == "net.proj"
    assert event["args"]["operator"]["source_status"] == "authoritative_codegen_origin"
    assert event["args"]["operator"]["origin_nodes"][0]["node"] == "mm_backward"
