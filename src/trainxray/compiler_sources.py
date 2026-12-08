"""Bounded, stdlib-only resolution of authoritative Inductor source provenance."""

from __future__ import annotations

import ast
import json
import os
import re
import threading
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path
from typing import Any

_SOURCE_COMMENT = re.compile(
    r"^\s*# Topologically Sorted Source Nodes: \[(.*?)\], Original ATen: \[(.*?)\]"
)
_SOURCE_FILES = 64
_SOURCE_MAX_BYTES = 8 * 1024 * 1024


def _module(value):
    if not isinstance(value, (tuple, list)) or len(value) < 2:
        return None
    path, kind = str(value[0]), str(value[1])
    prefix = "L['self'].model"
    if path == prefix:
        path = ""
    elif path.startswith(prefix + "."):
        path = path[len(prefix) + 1 :]
    else:
        # The training-loss wrapper and unrecognized compiler containers do not
        # name paths in the base model. Keep them unknown.
        return None
    if kind.startswith("<class '") and kind.endswith("'>"):
        kind = kind[8:-2].rsplit(".", 1)[-1]
    return {"module_path": path, "module_type": kind}


class CompiledSourceLookup:
    """CPU-only, bounded lookup of generated call-site provenance.

    ``resolve(filename, line)`` can also enrich existing operator JSONL records.
    AOT identity scopes debug handles, which are reused across compiled graphs.
    Broad source comments remain dependencies, never proof of a module owner.
    """

    def __init__(self, directory: Path, pid: int | None = None):
        self.directory = Path(directory)
        self.pid = os.getpid() if pid is None else pid
        self.source_lock = threading.RLock()
        self.sources = OrderedDict()
        self.mappings = OrderedDict()
        self.fx_nodes = {}
        self.codegen_origins = OrderedDict()
        self.codegen_offset = 0
        self.codegen_signature = None
        self.refresh()

    def refresh(self):
        nodes = {}
        path = self.directory / f"compiler-fx-{self.pid}.jsonl"
        try:
            with path.open() as handle:
                for line in handle:
                    try:
                        node = json.loads(line)
                    except (ValueError, TypeError):
                        continue
                    if isinstance(node, dict) and isinstance(node.get("node"), str):
                        nodes.setdefault(node["node"], []).append(node)
        except (OSError, UnicodeError):
            pass
        self.fx_nodes = nodes

    @staticmethod
    def _aot_header(text):
        match = re.match(r"^\s*# AOT ID:\s*(\[.*\])", text)
        if match:
            try:
                value = ast.literal_eval(match[1])
                if isinstance(value, list) and all(
                    isinstance(item, str) for item in value
                ):
                    return tuple(value)
            except (ValueError, SyntaxError):
                pass
        return ()

    def origins(self, filename, line):
        details = self.source_details(filename, line)
        return details["comment_source_nodes"], details["original_aten"]

    def source_details(self, filename, line):
        empty = {
            "comment_source_nodes": [],
            "original_aten": [],
            "aot_id": [],
            "provenance_handle": None,
        }
        with self.source_lock:
            try:
                path = Path(filename)
                stat = path.stat()
                key = (filename, stat.st_mtime_ns, stat.st_size)
                if stat.st_size > _SOURCE_MAX_BYTES:
                    return empty
                if key not in self.sources:
                    comments, handles, aot = [], [], ()
                    with path.open() as handle:
                        for number, text in enumerate(handle, 1):
                            aot = aot or self._aot_header(text)
                            match = _SOURCE_COMMENT.search(text)
                            if match:
                                comments.append(
                                    (
                                        number,
                                        [
                                            value.strip()
                                            for value in match[1].split(",")
                                            if value.strip()
                                        ],
                                        [
                                            value.strip()
                                            for value in match[2].split(",")
                                            if value.strip()
                                        ],
                                    )
                                )
                            debug = re.match(
                                r"^\s*# \[Provenance debug handles\]\s*(.*?)\s*$", text
                            )
                            if debug:
                                handles.append((number, debug[1]))
                    self.sources[key] = (comments, handles, aot)
                    if len(self.sources) > _SOURCE_FILES:
                        self.sources.popitem(last=False)
                self.sources.move_to_end(key)
                comments, handles, aot = self.sources[key]
                comment_index = bisect_right([row[0] for row in comments], line) - 1
                handle_index = bisect_right([row[0] for row in handles], line) - 1
                comment = comments[comment_index] if comment_index >= 0 else (0, [], [])
                debug = handles[handle_index] if handle_index >= 0 else None
                return {
                    "comment_source_nodes": comment[1],
                    "original_aten": comment[2],
                    "aot_id": list(aot),
                    "provenance_handle": debug[1]
                    if debug and debug[0] >= comment[0]
                    else None,
                }
            except (OSError, UnicodeError, ValueError):
                return empty

    def _aot_mappings(self, aot):
        with self.source_lock:
            if aot not in self.mappings:
                matches = []
                for source in sorted(
                    (self.directory / "compiler-artifacts").rglob("output_code.py")
                ):
                    try:
                        with source.open() as handle:
                            identity = self._aot_header(handle.readline(4096))
                        if identity != aot:
                            continue
                        mapping_path = source.with_name(
                            "inductor_provenance_tracking_node_mappings.json"
                        )
                        if mapping_path.stat().st_size > _SOURCE_MAX_BYTES:
                            continue
                        mapping = json.loads(mapping_path.read_text())
                        if isinstance(mapping, dict):
                            matches.append(
                                (str(mapping_path.relative_to(self.directory)), mapping)
                            )
                    except (OSError, UnicodeError, ValueError, TypeError):
                        continue
                self.mappings[aot] = matches
                if len(self.mappings) > _SOURCE_FILES:
                    self.mappings.popitem(last=False)
            self.mappings.move_to_end(aot)
            return self.mappings[aot]

    def module_candidates(self, names):
        candidates = {}
        for name in names:
            for node in self.fx_nodes.get(name, []):
                modules = node.get("modules", {})
                if not isinstance(modules, dict) or not modules:
                    continue
                candidate = _module(next(reversed(modules.values())))
                if candidate is not None:
                    key = (candidate["module_path"], candidate["module_type"])
                    candidates[key] = candidate
        return list(candidates.values())

    def _refresh_codegen(self):
        path = self.directory / f"compiler-origins-{self.pid}.jsonl"
        with self.source_lock:
            try:
                stat = path.stat()
                signature = (stat.st_dev, stat.st_ino)
                if (
                    signature != self.codegen_signature
                    or stat.st_size < self.codegen_offset
                ):
                    self.codegen_origins.clear()
                    self.codegen_offset = 0
                    self.codegen_signature = signature
                with path.open() as handle:
                    handle.seek(self.codegen_offset)
                    while True:
                        line = handle.readline(_SOURCE_MAX_BYTES + 1)
                        if not line or not line.endswith("\n"):
                            break
                        self.codegen_offset = handle.tell()
                        try:
                            record = json.loads(line)
                            if (
                                not isinstance(record, dict)
                                or record.get("pid") != self.pid
                            ):
                                continue
                            aot, debug = (
                                record.get("aot_id"),
                                record.get("provenance_handle"),
                            )
                            if not isinstance(aot, list) or not all(
                                isinstance(value, str) for value in aot
                            ):
                                continue
                            if not isinstance(debug, str) or not isinstance(
                                record.get("origin_nodes"), list
                            ):
                                continue
                            key = tuple(aot)
                            by_handle = self.codegen_origins.setdefault(key, {})
                            # Bound retained compiler metadata; unsupported excess
                            # remains unknown instead of retaining every graph.
                            if len(by_handle) < 4096 or debug in by_handle:
                                records = by_handle.setdefault(debug, [])
                                if len(records) < 16:
                                    records.append(record)
                            self.codegen_origins.move_to_end(key)
                            if len(self.codegen_origins) > _SOURCE_FILES:
                                self.codegen_origins.popitem(last=False)
                        except (ValueError, TypeError):
                            continue
            except (OSError, UnicodeError, ValueError):
                pass

    def _codegen_source(self, details):
        self._refresh_codegen()
        records = self.codegen_origins.get(tuple(details["aot_id"]), {}).get(
            details["provenance_handle"], []
        )
        if not records:
            return None
        origins = [
            node
            for record in records
            for node in record["origin_nodes"]
            if isinstance(node, dict)
        ]
        exact = [node for node in origins if node.get("role") == "exact"]
        all_candidates, exact_candidates = {}, {}
        complete = bool(exact)
        for node in origins:
            stack = node.get("fwd_nn_module_stack") or node.get("modules")
            candidate = (
                _module(next(reversed(stack.values())))
                if isinstance(stack, dict) and stack
                else None
            )
            if candidate:
                key = (candidate["module_path"], candidate["module_type"])
                all_candidates[key] = candidate
                if node.get("role") == "exact":
                    exact_candidates[key] = candidate
            elif node.get("role") == "exact":
                complete = False
        module = (
            next(iter(exact_candidates.values()))
            if complete and len(exact_candidates) == 1
            else {}
        )
        invocations = list(
            dict.fromkeys(
                node["source_module_invocation"]
                for node in exact
                if isinstance(node.get("source_module_invocation"), str)
            )
        )
        sequences = list(
            dict.fromkeys(
                node["seq_nr"] for node in exact if type(node.get("seq_nr")) is int
            )
        )
        names = list(
            dict.fromkeys(
                node["node"] for node in exact if isinstance(node.get("node"), str)
            )
        )
        return {
            **details,
            "source_nodes": names,
            "source_nodes_kind": "post_gradient_origin_nodes",
            "provenance_mapping_files": [f"compiler-origins-{self.pid}.jsonl"],
            "source_status": "authoritative_codegen_origin",
            "module_origin_status": "unique_authoritative_codegen_origin"
            if module
            else "codegen_origin_module_unavailable",
            "module_path": module.get("module_path"),
            "module_type": module.get("module_type"),
            "module_candidates": list(all_candidates.values()),
            "source_module_invocation": invocations[0]
            if len(invocations) == 1
            else None,
            "source_module_invocations": invocations,
            "seq_nr": sequences[0] if len(sequences) == 1 else None,
            "codegen_origin_nodes": origins,
            "origin_nodes": origins,
        }

    def resolve(self, filename: str, line: int) -> dict[str, Any]:
        details = self.source_details(filename, line)
        recorded = self._codegen_source(details)
        if recorded is not None:
            return recorded
        names, files = [], []
        aot, debug = tuple(details["aot_id"]), details["provenance_handle"]
        if aot and debug:
            for filename, mapping in self._aot_mappings(aot):
                cpp_to_post, post_to_pre = (
                    mapping.get("cppCodeToPost"),
                    mapping.get("postToPre"),
                )
                if not isinstance(cpp_to_post, dict) or not isinstance(
                    post_to_pre, dict
                ):
                    continue
                post_nodes = cpp_to_post.get(debug, [])
                if not isinstance(post_nodes, list):
                    continue
                mapped = []
                for post in post_nodes:
                    if not isinstance(post, str):
                        continue
                    pre_nodes = post_to_pre.get(post, [])
                    if isinstance(pre_nodes, list):
                        mapped.extend(pre for pre in pre_nodes if isinstance(pre, str))
                if mapped:
                    names.extend(mapped)
                    files.append(filename)
        names = list(dict.fromkeys(names))
        candidates = self.module_candidates(names or details["comment_source_nodes"])
        complete = bool(names) and all(self.module_candidates([name]) for name in names)
        module = candidates[0] if complete and len(candidates) == 1 else {}
        return {
            **details,
            "source_nodes": names,
            "provenance_mapping_files": files,
            "source_status": "authoritative_provenance"
            if names
            else "source_comments_only"
            if details["comment_source_nodes"]
            else "source_unavailable",
            "module_origin_status": "unique_authoritative_candidate"
            if module
            else "ambiguous_candidates"
            if len(candidates) > 1
            else "unavailable",
            "module_path": module.get("module_path"),
            "module_type": module.get("module_type"),
            "module_candidates": candidates,
        }
