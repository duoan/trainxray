"""Conservative, cached GPU symbol descriptions; raw symbols remain evidence."""

from __future__ import annotations

import re
import subprocess
from functools import lru_cache


@lru_cache(maxsize=8192)
def _demangle(name: str) -> str:
    if not name.startswith("_Z"):
        return name
    try:
        result = subprocess.run(
            ["c++filt", "--", name],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        return result.stdout.strip() or name
    except (OSError, subprocess.TimeoutExpired):
        return name


@lru_cache(maxsize=8192)
def describe_kernel(name: str) -> dict:
    """Describe only facts encoded in the symbol, never an inferred model layer."""
    demangled = _demangle(name)
    lower = demangled.lower()
    details: dict = {}
    precision = next(
        (
            p.upper()
            for p in ("bf16", "fp16", "fp32", "fp64", "tf32", "int8")
            if p in lower
        ),
        None,
    )
    family = "unknown"
    display = demangled
    if "cutlass" in lower:
        family = "CUTLASS"
        match = re.search(
            r"cutlass_(\d+)_([a-z0-9]+)_([a-z0-9]+)_([a-z])(\d+)gemm(?:_([a-z0-9]+))?",
            lower,
        )
        if match:
            sm, execution, dtype, accumulator, instruction, epilogue = match.groups()
            precision = dtype.upper()
            details.update(sm=int(sm), architecture=f"SM{sm}", execution=execution)
            details["accumulator"] = {
                "s": "FP32",
                "d": "FP64",
                "h": "FP16",
                "i": "INT32",
            }.get(accumulator, accumulator)
            # CUTLASS uses s16816 for the standard 16 x 8 x 16 tensor instruction.
            if instruction == "16816":
                details["instruction_shape"] = [16, 8, 16]
            elif instruction == "884":
                details["instruction_shape"] = [8, 8, 4]
            display = f"{precision} GEMM"
            if epilogue == "relu":
                display += " (ReLU-named variant)"
                details["epilogue_name"] = "ReLU"
                details["actual_activation"] = "not inferable from symbol alone"
        tile = re.search(r"_(\d+)x(\d+)_(\d+)x(\d+)_([nt]{2})_align(\d+)", lower)
        if tile:
            m, n, k, stages, layout, alignment = tile.groups()
            details.update(
                tile_shape=[int(m), int(n), int(k)],
                stages=int(stages),
                layout=layout,
                alignment_elements=int(alignment),
            )
    elif "triton" in lower:
        family = "Triton"
        operations = []
        for token, label in [
            ("matmul", "Matmul"),
            ("gemm", "GEMM"),
            ("softmax", "Softmax"),
            ("layer_norm", "Layer norm"),
            ("rms_norm", "RMS norm"),
            ("relu", "ReLU"),
            ("gelu", "GELU"),
            ("add", "Add"),
            ("mul", "Multiply"),
        ]:
            if re.search(r"(?:^|_)" + token + r"(?:_|\d|$)", lower):
                operations.append(label)
        fused = "fused" in lower
        details.update(fused=fused, operations=operations)
        display = (
            "Triton "
            + ("fused " if fused else "")
            + (" + ".join(operations) or "kernel")
        )
    elif "gemm" in lower:
        family = "GEMM"
        display = f"{precision + ' ' if precision else ''}GEMM"
    return dict(
        display_name=display,
        family=family,
        precision=precision,
        details=details,
        raw_name=name,
        demangled_name=demangled,
    )
