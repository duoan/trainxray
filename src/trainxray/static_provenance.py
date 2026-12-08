"""Compile-cache-compatible static provenance for Inductor kernels (RFC P4).

Inductor writes a ``Source Nodes ... Original ATen`` comment above every kernel
launch in the generated wrapper; it comes from
``torch._inductor.utils.get_kernel_metadata``. We wrap that function and append
one more comment line with the origin nodes' module stacks and innermost user
source frames as compact JSON:

    # trainxray-origin: {"m": ["layers.0.attn.qkv"], "s": [["model.py", 42, "forward", "q = self.q(x)"]], ...}

Because the comment is part of the generated code, it is stored in Inductor's
FX graph cache with it: a later process that hits the cache loads the same
code, comment included, without recompiling and without disabling caches.
Every generated module a process loads (cache hit or miss) is listed in
``compiled-modules-PID.jsonl``; the report parses those files as text only
(never imports them) and maps triton kernel names and launch lines to origins.

Code compiled before trainxray was installed has no such comments: its kernels
are reported as ``provenance_missing`` with the ATen-level fallback. Clearing
or bumping the Inductor cache adds them on the next compile.

The comment changes no cache key (keys are computed from the inputs, not the
output), so enabling this adds no recompilations.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any

MARKER = "trainxray-origin:"
PATCHED_MODULES = (
    "torch._inductor.utils",
    "torch._inductor.ir",
    "torch._inductor.codegen.triton",
)
_FRAME = re.compile(r'File "([^"]+)", line (\d+), in ([^\n]+)\n\s*(.*)')
_lock = threading.Lock()
_written: set[str] = set()


def _module_path(stack: Any) -> str | None:
    """Deepest module of an nn_module_stack mapping, as ``path|Class``."""
    if not isinstance(stack, dict) or not stack:
        return None
    entry = list(stack.values())[-1]
    path, kind = (
        (entry[0], entry[1]) if isinstance(entry, (tuple, list)) else (entry, None)
    )
    text = str(path)
    # Dynamo spells paths L['self'].layers[0].attn (root named after the
    # compiled callable's argument), or L__self___layers_0 in older versions.
    text = re.sub(r"^L\['[^']*'\]\.?|^L__\w+?___?", "", text)
    text = re.sub(r"\[(\d+)\]", r".\1", text).replace("['", ".").replace("']", "")
    text = re.sub(r"\._modules\.", ".", text).strip(".") or "<root>"
    name = getattr(kind, "__name__", None) or (
        str(kind).rsplit(".", 1)[-1].strip("'>") if kind else ""
    )
    return f"{text}|{name}" if name else text


def _innermost_frame(stack_trace: Any) -> list[Any] | None:
    if not isinstance(stack_trace, str):
        return None
    frames = _FRAME.findall(stack_trace)
    if not frames:
        return None
    file, line, function, code = frames[-1]
    return [file, int(line), function.strip(), code.strip()[:160]]


def origin_record(node_schedule: Any) -> dict[str, Any] | None:
    from torch._inductor.utils import aggregate_origins

    modules: list[str] = []
    frames: list[list[Any]] = []
    atens: list[str] = []
    backward = False
    for node in aggregate_origins(node_schedule):
        if getattr(node, "op", None) != "call_function":
            continue
        meta = node.meta
        is_backward = (
            "fwd_nn_module_stack" in meta
            or meta.get("partitioner_tag") == "is_backward"
        )
        backward = backward or is_backward
        module = _module_path(
            meta.get("nn_module_stack") or meta.get("fwd_nn_module_stack")
        )
        if module and module not in modules:
            modules.append(module)
        frame = _innermost_frame(meta.get("stack_trace"))
        if frame and frame not in frames:
            frames.append(frame)
        aten = meta.get("original_aten")
        name = str(getattr(aten, "_overloadpacket", aten)) if aten is not None else None
        if name and name not in atens:
            atens.append(name)
    if not (modules or frames or atens):
        return None
    return {"m": modules[:12], "s": frames[:6], "a": atens[:12], "b": backward}


def _wrap(original: Any) -> Any:
    if getattr(original, "_trainxray_wrapped", False):
        return original

    def get_kernel_metadata(node_schedule: Any, wrapper: Any) -> Any:
        origins, detailed = original(node_schedule, wrapper)
        try:
            record = origin_record(node_schedule)
            if record and origins:
                comment = getattr(wrapper, "comment", "#")
                payload = json.dumps(record, separators=(",", ":"), ensure_ascii=True)
                origins = f"{origins}\n{comment} {MARKER} {payload}"
        except Exception:  # provenance must never break compilation
            pass
        return origins, detailed

    get_kernel_metadata._trainxray_wrapped = True  # type: ignore[attr-defined]
    return get_kernel_metadata


def patch_module(module: Any) -> None:
    original = getattr(module, "get_kernel_metadata", None)
    if original is not None:
        module.get_kernel_metadata = _wrap(original)


def _record_loaded(path: Any) -> None:
    directory = os.environ.get("TRAINXRAY_DIR")
    if not directory or not path:
        return
    text = str(path)
    with _lock:
        if text in _written:
            return
        _written.add(text)
        with (Path(directory) / f"compiled-modules-{os.getpid()}.jsonl").open(
            "a"
        ) as handle:
            handle.write(json.dumps({"path": text}) + "\n")


def patch_codecache(module: Any) -> None:
    cache = getattr(module, "PyCodeCache", None)
    if cache is None or getattr(cache, "_trainxray_wrapped", False):
        return
    original = cache.load_by_key_path.__func__

    def load_by_key_path(
        cls: Any, key: str, path: str, *args: Any, **kwargs: Any
    ) -> Any:
        result = original(cls, key, path, *args, **kwargs)
        try:
            _record_loaded(path)
        except OSError:
            pass
        return result

    cache.load_by_key_path = classmethod(load_by_key_path)
    cache._trainxray_wrapped = True


def install() -> None:
    """Patch already-imported Inductor modules and the rest as they are imported."""
    from trainxray.autosteps import after_import

    for name in PATCHED_MODULES:
        after_import(name, patch_module)
    after_import("torch._inductor.codecache", patch_codecache)


# -- report side: text parsing only ---------------------------------------------

_TRITON_LAUNCH = re.compile(r"^\s*(\w+)\.run\(")
_LAUNCH = re.compile(
    r"\.run\(|extern_kernels\.|torch\.ops\.|\baten\.|_kernel\(|\bcall_\w+\("
)
_DEFINE = re.compile(r"^(\w+) = async_compile\.\w+\('(\w+)'")
_STATEMENT = re.compile(r"^\s*[^#\s]")


def parse_generated(source: str) -> dict[str, Any]:
    """Origins by triton kernel name and by launch line number (1-based)."""
    by_kernel: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_line: dict[int, dict[str, Any]] = {}
    aliases: dict[str, str] = {}
    pending: dict[str, Any] | None = None
    for number, line in enumerate(source.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith(("#", "//")) and MARKER in stripped:
            try:
                pending = json.loads(stripped.split(MARKER, 1)[1])
            except ValueError:
                pending = None
            continue
        define = _DEFINE.match(line)
        if define:
            aliases[define.group(1)] = define.group(2)
        if not _STATEMENT.match(line) or stripped.startswith(("#", "//")):
            continue
        # The origin comment precedes its launch, possibly with buffer/stream
        # setup in between; a new origin comment replaces an unused one.
        if pending is not None and _LAUNCH.search(line):
            by_line[number] = pending
            launch = _TRITON_LAUNCH.match(line)
            if launch:
                by_kernel[launch.group(1)].append(pending)
            pending = None
    resolved: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for name, records in by_kernel.items():
        resolved[aliases.get(name, name)].extend(records)
    return {"by_kernel": dict(resolved), "by_line": by_line}


def common_module(paths: list[str]) -> str:
    """Lowest common ancestor of dotted module paths (``path|Class`` entries)."""
    if not paths:
        return "<unknown>"
    if len(set(paths)) == 1:
        path, _, kind = paths[0].partition("|")
        return f"{path} ({kind})" if kind else path
    parts = [p.partition("|")[0].split(".") for p in paths]
    prefix: list[str] = []
    for column in zip(*parts):
        if len(set(column)) != 1:
            break
        prefix.append(column[0])
    return ".".join(prefix) or "<root>"


def load_static_origins(capture_dir: Path, issues: list[str]) -> dict[str, Any]:
    by_kernel: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_file_line: dict[tuple[str, int], dict[str, Any]] = {}
    files: set[str] = set()
    modules = 0
    with_markers = 0
    for listing in sorted(capture_dir.glob("compiled-modules-*.jsonl")):
        for line in listing.read_text().splitlines():
            try:
                path = Path(json.loads(line)["path"])
                source = path.read_text()
            except (ValueError, KeyError, OSError, UnicodeError) as exc:
                issues.append(f"compiled module unreadable: {exc}")
                continue
            if "def call(" not in source and "async_compile" not in source:
                continue
            modules += 1
            files.add(str(path))
            parsed = parse_generated(source)
            if parsed["by_line"]:
                with_markers += 1
            for name, records in parsed["by_kernel"].items():
                by_kernel[name].extend(records)
            for number, record in parsed["by_line"].items():
                by_file_line[(str(path), number)] = record
    return {
        "by_kernel": dict(by_kernel),
        "by_file_line": by_file_line,
        "files": files,
        "modules": modules,
        "modules_with_origins": with_markers,
    }


def _resolve(records: list[dict[str, Any]]) -> dict[str, Any]:
    modules = sorted({m for r in records for m in r.get("m", [])})
    frames = [tuple(f) for r in records for f in r.get("s", [])]
    module = common_module(modules) if modules else "<no module stack>"
    return {
        "module": module,
        "fused_boundary": len(modules) > 1,
        "ambiguous": len({json.dumps(r, sort_keys=True) for r in records}) > 1,
        "backward": any(r.get("b") for r in records),
        "frame": list(frames[0]) if frames else None,
        "aten": sorted({a for r in records for a in r.get("a", [])})[:8],
    }


def static_attribution(
    events: list[dict[str, Any]],
    origins: dict[str, Any],
    launch_sites: dict[tuple[int, int, int], tuple[str, int]] | None = None,
) -> dict[str, Any]:
    """GPU time by module (fwd/bwd) from static origins.

    Triton kernels resolve by CUPTI kernel name. Extern kernels (cuBLAS,
    cuDNN, flash attention) are anonymous to CUPTI: they resolve only through a
    launch site ``(generated file, line)`` per correlation id (``--launch-stacks``).
    """
    by_kernel = origins["by_kernel"]
    by_file_line = origins["by_file_line"]
    module_ns: dict[tuple[str, bool], int] = defaultdict(int)
    line_ns: dict[tuple[str, int, str], int] = defaultdict(int)
    resolved_ns = total_ns = generated_ns = 0
    sources: dict[str, int] = defaultdict(int)
    cache: dict[str, dict[str, Any] | None] = {}
    for event in events:
        if event.get("kind") != "kernel":
            continue
        duration = event["end_ns"] - event["start_ns"]
        total_ns += duration
        name = event["name"]
        if name not in cache:
            records = by_kernel.get(name)
            cache[name] = _resolve(records) if records else None
        resolved = cache[name]
        source = "triton_name"
        site = None
        if launch_sites:
            key = (
                event["pid"],
                event.get("correlation", 0),
                event.get("graph_node_id") or 0,
            )
            site = launch_sites.get(key)
        if resolved is None and site is not None:
            record = by_file_line.get(site)
            if record is not None:
                resolved, source = _resolve([record]), "launch_site"
        # Compiled-code kernels: named by Inductor, or launched from a generated module.
        if resolved is not None or site is not None or name.startswith("triton_"):
            generated_ns += duration
        if resolved is None:
            continue
        resolved_ns += duration
        sources[source] += duration
        module_ns[(resolved["module"], resolved["backward"])] += duration
        if resolved["frame"]:
            file, line, function, code = resolved["frame"]
            line_ns[(f"{file}:{line}", resolved["backward"], code)] += duration
    top_modules = sorted(module_ns.items(), key=lambda kv: kv[1], reverse=True)[:30]
    top_lines = sorted(line_ns.items(), key=lambda kv: kv[1], reverse=True)[:30]
    return {
        "present": bool(by_kernel or by_file_line),
        "generated_modules": origins["modules"],
        "generated_modules_with_origins": origins["modules_with_origins"],
        "gpu_ms": total_ns / 1e6,
        "attributed_ms": resolved_ns / 1e6,
        "attributed_fraction": resolved_ns / total_ns if total_ns else 0.0,
        "compiled_code_gpu_ms": generated_ns / 1e6,
        # Without launch sites, extern kernels (cuBLAS/cuDNN/flash) launched by
        # compiled code are indistinguishable from eager ones: no honest denominator.
        "attributed_fraction_of_compiled": (
            resolved_ns / generated_ns if generated_ns else 0.0
        )
        if launch_sites is not None
        else None,
        "limitation": None
        if launch_sites is not None
        else "extern kernels (cuBLAS, cuDNN, flash attention) resolve only with --launch-stacks; "
        "only Inductor-named triton kernels are attributed",
        "outside_compiled_gpu_ms": (total_ns - generated_ns) / 1e6,
        "by_source_ms": {k: v / 1e6 for k, v in sources.items()},
        "top_modules": [
            {"module": m, "pass": "backward" if b else "forward", "gpu_ms": ns / 1e6}
            for (m, b), ns in top_modules
        ],
        "top_source_lines": [
            {
                "line": loc,
                "pass": "backward" if b else "forward",
                "code": code,
                "gpu_ms": ns / 1e6,
            }
            for (loc, b, code), ns in top_lines
        ],
        "method": "Inductor origin metadata embedded in cached generated code; triton kernels by name, "
        "extern kernels by launch site (needs --launch-stacks)",
    }


if __name__ == "__main__":  # pragma: no cover - debugging aid
    print(
        json.dumps(
            parse_generated(Path(sys.argv[1]).read_text())["by_kernel"], indent=1
        )[:4000]
    )
