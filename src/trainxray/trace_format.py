"""Lossless source references for portable Chrome trace operator metadata."""

from __future__ import annotations

_MINIMAL = ("id", "name", "module_path", "module_type", "execution", "phase")
_TRACE_ONLY = {"clock_uncertainty_ns", "clock_domain"}
_ALIASES = {"stack", "input_tensors", "output_tensors", "captured_operator"}
_RESERVED = {"operator_ref", "operator_ref_aliases", "operator_ref_graph_capture"}


def _reference(pid, identifier):
    if pid is None or identifier is None:
        return None
    return f"{pid}:{identifier}"


def _sources(events):
    sources = {}
    for event in events:
        if event.get("cat") != "operator":
            continue
        args = event.get("args", {})
        reference = _reference(args.get("pid"), args.get("id"))
        if reference is not None:
            sources[reference] = (
                None
                if reference in sources
                else {
                    key: value for key, value in args.items() if key not in _TRACE_ONLY
                }
            )
    return sources


def _eligible(event):
    return bool(
        set(str(event.get("cat", "")).split(",")) & {"kernel", "runtime", "driver"}
    )


def _minimal(source):
    return {key: source[key] for key in _MINIMAL if key in source}


def compact_operator_references(events: list[dict]) -> None:
    """Keep full CPU source records and replace exact duplicates with references.

    Clock annotations belong to the exported CPU interval, not its original source
    record. CUDA graph capture flags are retained separately. Other differences
    or ambiguous IDs leave the event untouched rather than guessing source data.
    """
    sources = _sources(events)
    for event in events:
        args = event.get("args", {})
        op = args.get("operator")
        if not _eligible(event) or not isinstance(op, dict) or _RESERVED & args.keys():
            continue
        reference = _reference(args.get("pid"), op.get("id"))
        source = sources.get(reference)
        if source is None:
            continue
        graph_capture = (
            op.get("captured_in_cuda_graph") is True
            and "captured_in_cuda_graph" not in source
        )
        expected = (
            {**source, "captured_in_cuda_graph": True} if graph_capture else source
        )
        if op != expected:
            continue
        aliases = []
        for key in sorted(_ALIASES):
            value = op if key == "captured_operator" else op.get(key)
            if (
                key in args
                and (key == "captured_operator" or key in op)
                and args[key] == value
            ):
                aliases.append(key)
                del args[key]
        args["operator"] = _minimal(op)
        args["operator_ref"] = reference
        args["operator_ref_aliases"] = aliases
        if graph_capture:
            args["operator_ref_graph_capture"] = True


def expand_operator_references(events: list[dict]) -> None:
    """Restore only resolvable references and aliases removed by this codec.

    Resolved operators share source objects in memory. Unknown or ambiguous
    references remain literal; no module ownership or metadata is fabricated.
    """
    sources = _sources(events)
    resolved = {}
    for event in events:
        args = event.get("args", {})
        reference = args.get("operator_ref")
        aliases = args.get("operator_ref_aliases")
        op = args.get("operator")
        if (
            not _eligible(event)
            or not isinstance(reference, str)
            or not isinstance(op, dict)
            or not isinstance(aliases, list)
            or any(not isinstance(key, str) or key not in _ALIASES for key in aliases)
            or reference != _reference(args.get("pid"), op.get("id"))
        ):
            continue
        source = sources.get(reference)
        if (
            source is None
            or op != _minimal(source)
            or any(
                alias != "captured_operator" and alias not in source
                for alias in aliases
            )
        ):
            continue
        graph_capture = args.get("operator_ref_graph_capture", False)
        if not isinstance(graph_capture, bool):
            continue
        key = (reference, graph_capture)
        if key not in resolved:
            resolved[key] = (
                {**source, "captured_in_cuda_graph": True} if graph_capture else source
            )
        source = resolved[key]
        args["operator"] = source
        for alias in aliases:
            if alias not in args:
                args[alias] = source if alias == "captured_operator" else source[alias]
        for name in _RESERVED:
            args.pop(name, None)
