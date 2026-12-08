"""Explicit compiler provenance capture; source origins are not runtime ownership."""

from __future__ import annotations

import ast
import atexit
import json
import os
import re
from bisect import bisect_right
from pathlib import Path
from typing import Any


def compile_with_provenance(model: Any, mode: str | None) -> Any:
    """Compile with the normal mode options and retain FX/Inductor origins.

    Diagnostic only: disables compiler caches to guarantee provenance belongs to
    this run. The extra compilation cost must not be used as training throughput.
    """
    import torch
    import torch._inductor as inductor
    from torch._inductor import debug

    directory = Path(os.environ["TRAINXRAY_DIR"])
    pid = os.getpid()
    fx_path = directory / f"compiler-fx-{pid}.jsonl"
    artifact_path = directory / f"compiler-{pid}.json"
    errors: list[str] = []
    options = dict(inductor.list_mode_options(mode or "default"))
    options.update(
        {
            "trace.enabled": True,
            "trace.debug_dir": str(directory / "compiler-artifacts"),
            "trace.provenance_tracking_level": 1,
            "triton.unique_kernel_names": True,
            "force_disable_caches": True,
        }
    )
    graphs = 0

    def save():
        try:
            information = debug.get_kernel_information_jsons()
            artifact_path.write_text(
                json.dumps(
                    {
                        "pid": pid,
                        "graphs": graphs,
                        "kernels": information,
                        "errors": errors,
                        "mode": mode,
                        "method": "PyTorch Inductor compiler provenance; source metadata, not runtime launch attribution",
                        "cache_disabled": True,
                    },
                    default=str,
                )
                + "\n"
            )
        except Exception as exc:
            artifact_path.write_text(
                json.dumps(
                    {
                        "pid": pid,
                        "graphs": graphs,
                        "kernels": {},
                        "errors": [*errors, str(exc)],
                    }
                )
                + "\n"
            )

    def backend(graph, inputs, **kwargs):
        nonlocal graphs
        graphs += 1
        try:
            with fx_path.open("a") as handle:
                for node in graph.graph.nodes:
                    modules = node.meta.get("nn_module_stack", {})
                    value = node.meta.get("example_value", node.meta.get("val"))
                    shape = (
                        [str(d) for d in value.shape]
                        if isinstance(value, torch.Tensor)
                        else None
                    )
                    handle.write(
                        json.dumps(
                            {
                                "graph": graphs,
                                "node": node.name,
                                "op": node.op,
                                "target": str(node.target),
                                "stack": node.meta.get("stack_trace"),
                                "modules": {
                                    str(key): [str(v) for v in values]
                                    for key, values in modules.items()
                                },
                                "shape": shape,
                                "dtype": str(value.dtype)
                                if isinstance(value, torch.Tensor)
                                else None,
                            }
                        )
                        + "\n"
                    )
        except Exception as exc:
            errors.append(f"FX metadata: {exc}")
        from trainxray.codegen_provenance import install_codegen_provenance

        install_codegen_provenance(directory)
        from trainxray.generated_ops import install_generated_op_capture

        install_generated_op_capture()
        compiled = inductor.compile(graph, inputs, options=options)
        from trainxray.compiled_operators import install_compiled_operator_capture

        install_compiled_operator_capture(directory)
        from trainxray.fused_launches import install_fused_launch_capture

        install_fused_launch_capture()
        return compiled

    atexit.register(save)
    return torch.compile(model, backend=backend)


def generated_origins(
    directory: Path, nodes: list[dict[str, Any]], issues: list[str]
) -> dict[str, list[dict[str, Any]]]:
    """Parse persisted code as syntax only; never import or execute artifacts."""
    result: dict[str, list[dict[str, Any]]] = {}
    by_node: dict[str, list[dict[str, Any]]] = {}
    for node in nodes:
        by_node.setdefault(str(node.get("node", "")), []).append(node)
    for path in sorted((directory / "compiler-artifacts").rglob("output_code.py")):
        try:
            source = path.read_text()
            comments = []
            for number, line in enumerate(source.splitlines(), 1):
                match = re.search(
                    r"# Topologically Sorted Source Nodes: \[(.*?)\], Original ATen: \[(.*?)\]",
                    line,
                )
                if match:
                    comments.append(
                        (
                            number,
                            [x.strip() for x in match[1].split(",") if x.strip()],
                            [x.strip() for x in match[2].split(",") if x.strip()],
                        )
                    )
            comment_lines = [row[0] for row in comments]
            for assignment in ast.parse(source).body:
                if not isinstance(assignment, ast.Assign) or not isinstance(
                    assignment.value, ast.Call
                ):
                    continue
                call = assignment.value
                if (
                    not isinstance(call.func, ast.Attribute)
                    or call.func.attr != "triton"
                    or not call.args
                ):
                    continue
                if not isinstance(call.args[0], ast.Constant) or not isinstance(
                    call.args[0].value, str
                ):
                    continue
                symbol = call.args[0].value
                index = bisect_right(comment_lines, assignment.lineno) - 1
                names, aten = (
                    (comments[index][1], comments[index][2]) if index >= 0 else ([], [])
                )
                origins = [node for name in names for node in by_node.get(name, [])]
                stacks = list(
                    dict.fromkeys(
                        node["stack"]
                        for node in origins
                        if isinstance(node.get("stack"), str)
                    )
                )
                result.setdefault(symbol, []).append(
                    {
                        "stack_traces": stacks,
                        "source_nodes": names,
                        "original_aten": aten,
                        "fx_nodes": origins,
                        "generated_code_file": str(path.relative_to(directory)),
                        "generated_code_line": assignment.lineno,
                        "method": "Inductor persisted generated-source symbol and source-node comments",
                    }
                )
        except (OSError, SyntaxError, ValueError, TypeError) as exc:
            issues.append(f"{path.name}: {exc}")
    return result


def enrich_compiler(directory: Path, events: list[dict[str, Any]]) -> dict[str, Any]:
    """Attach exact symbol matches as compiler-source candidates, not op IDs."""
    origins: dict[int, dict[str, list[dict[str, Any]]]] = {}
    reports = []
    issues = []
    fx_nodes = []
    for path in sorted(directory.glob("compiler-*.json")):
        try:
            report = json.loads(path.read_text())
            if not isinstance(report, dict) or type(report.get("pid")) is not int:
                raise ValueError("invalid compiler provenance object")
            pid = report["pid"]
            if int(path.stem.rsplit("-", 1)[1]) != pid:
                raise ValueError("compiler filename/body PID mismatch")
            if not isinstance(report.get("kernels"), dict):
                raise ValueError("invalid compiler kernel mapping")
            for error in report.get("errors", []):
                issues.append(f"{path.name}: {error}")
            reports.append(
                {key: value for key, value in report.items() if key != "kernels"}
            )
            by_name: dict[str, list[dict[str, Any]]] = {}

            def collect(mapping: Any):
                if not isinstance(mapping, dict):
                    return
                for key, value in mapping.items():
                    if isinstance(value, dict) and "stack_traces" in value:
                        by_name.setdefault(str(key), []).append(value)
                    elif isinstance(value, dict):
                        collect(value)

            collect(report.get("kernels", {}))
            origins[pid] = by_name
        except (OSError, ValueError, TypeError) as exc:
            issues.append(f"{path.name}: {exc}")
    for path in sorted(directory.glob("compiler-fx-*.jsonl")):
        try:
            pid = int(path.stem.rsplit("-", 1)[1])
            for line in path.read_text().splitlines():
                node = json.loads(line)
                if not isinstance(node, dict):
                    raise ValueError("invalid FX node")
                fx_nodes.append({**node, "pid": pid})
        except (OSError, ValueError, TypeError) as exc:
            issues.append(f"{path.name}: {exc}")
    # Compiler globals can be cleared after compilation; persisted source is the
    # authoritative fallback and includes backward code generated after backend().
    persisted = generated_origins(directory, fx_nodes, issues)
    pids = {report["pid"] for report in reports}
    if persisted:
        if len(pids) == 1:
            pid = next(iter(pids))
            for symbol, candidates in persisted.items():
                origins.setdefault(pid, {}).setdefault(symbol, []).extend(candidates)
        else:
            issues.append("compiler artifacts cannot be PID-scoped unambiguously")
    matched = 0
    for event in events:
        if event.get("cat") != "kernel":
            continue
        args = event.get("args", {})
        name = args.get("raw_name", event.get("name", ""))
        candidates = origins.get(args.get("pid"), {}).get(name, [])
        if candidates:
            args["compiler_provenance"] = {
                "method": "exact compiler symbol match",
                "confidence": "compiler source metadata; runtime call site not identified",
                "candidates": candidates,
            }
            matched += 1
    statuses = {}
    manifest_path = directory / "capture.json"
    require_status = False
    try:
        manifest = json.loads(manifest_path.read_text())
        require_status = (
            isinstance(manifest, dict)
            and manifest.get("provenance_schema_version") == 2
        )
    except (OSError, ValueError):
        pass
    for prefix, count_field in (
        ("codegen", "observer_errors"),
        ("compiled-operator", "errors"),
    ):
        paths = sorted(directory.glob(f"{prefix}-status-*.json"))
        if require_status and not paths:
            issues.append(f"missing requested {prefix} capture status")
        for path in paths:
            try:
                status = json.loads(path.read_text())
                if (
                    not isinstance(status, dict)
                    or type(status.get("pid")) is not int
                    or status["pid"] != int(path.stem.rsplit("-", 1)[1])
                ):
                    raise ValueError("invalid capture status PID")
                statuses[path.name] = status
                sidecar = directory / (
                    f"compiler-origins-{status['pid']}.jsonl"
                    if prefix == "codegen"
                    else f"operators-{status['pid']}.jsonl"
                )
                readable_records = 0
                try:
                    with sidecar.open() as handle:
                        for number, line in enumerate(handle, 1):
                            try:
                                row = json.loads(line)
                                if (
                                    not isinstance(row, dict)
                                    or row.get("pid") != status["pid"]
                                ):
                                    raise ValueError("invalid metadata PID")
                                if prefix == "codegen" and (
                                    not isinstance(row.get("aot_id"), list)
                                    or not isinstance(row.get("provenance_handle"), str)
                                    or not isinstance(row.get("origin_nodes"), list)
                                ):
                                    raise ValueError("invalid codegen origin record")
                                readable_records += 1
                            except (ValueError, TypeError) as exc:
                                issues.append(f"{sidecar.name}:{number}: {exc}")
                except (OSError, UnicodeError) as exc:
                    issues.append(f"{sidecar.name}: {exc}")
                if (
                    type(status.get("records")) is not int
                    or status["records"] != readable_records
                ):
                    issues.append(
                        f"{path.name}: record count does not match readable metadata ({readable_records})"
                    )
                if (
                    status.get("complete") is not True
                    or type(status.get(count_field)) is not int
                    or status[count_field] != 0
                ):
                    issues.append(
                        f"{path.name}: incomplete observer capture ({count_field}={status.get(count_field)!r})"
                    )
            except (OSError, ValueError, TypeError) as exc:
                issues.append(f"{path.name}: {exc}")
    for pattern in (
        "compiler-origin-errors-*.jsonl",
        "compiled-operator-errors-*.jsonl",
    ):
        for path in sorted(directory.glob(pattern)):
            try:
                for number, line in enumerate(path.read_text().splitlines(), 1):
                    error = json.loads(line)
                    if not isinstance(error, dict):
                        raise ValueError("invalid error record")
                    issues.append(
                        f"{path.name}:{number}: {error.get('stage', 'codegen')} {error.get('error', 'observer failure')}"
                    )
            except (OSError, ValueError, TypeError) as exc:
                issues.append(f"{path.name}: {exc}")
    return {
        "reports": reports,
        "capture_status": statuses,
        "fx_nodes": fx_nodes,
        "symbol_matched_kernel_count": matched,
        "origin_symbol_count": sum(len(value) for value in origins.values()),
        "health_issues": issues,
        "limitations": [
            "Compiler origins can describe several fused operations or reused call sites.",
            "Vendor GEMM symbols cannot be uniquely joined to Inductor extern calls by name.",
            "CUDA graph replay does not execute Python module hooks; source metadata is not a runtime ownership proof.",
        ],
    }
