import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from trainxray.static_provenance import (
    MARKER,
    _module_path,
    common_module,
    parse_generated,
    static_attribution,
)

GENERATED = f"""
# kernel path: /tmp/x/ab/cabc.py
# Topologically Sorted Source Nodes: [input_2], Original ATen: [aten.gelu]
# {MARKER} {{"m":["fc|Linear"],"s":[],"a":["aten.gelu"],"b":false}}
triton_poi_fused_gelu_0 = async_compile.triton('triton_poi_fused_gelu_0', '''
@triton.jit
def triton_poi_fused_gelu_0(in_ptr0, xnumel):
    pass
''', device_str='cuda')

def call(args):
    with torch.cuda._DeviceGuard(0):
        buf0 = empty_strided_cuda((512, 4096), (4096, 1), torch.float32)
        # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.addmm]
# {MARKER} {{"m":["blocks.0.mlp.up|Linear"],"s":[["model.py",88,"forward","x = self.up(x)"]],"a":["aten.addmm"],"b":false}}
        extern_kernels.addmm(a, b, c, out=buf0)
        buf1 = empty_strided_cuda((512, 4096), (4096, 1), torch.float32)
        # Topologically Sorted Source Nodes: [input_2], Original ATen: [aten.gelu]
# {MARKER} {{"m":["blocks.0.act|GELU"],"s":[],"a":["aten.gelu"],"b":true}}
        raw_stream0 = get_raw_stream(0)
        triton_poi_fused_gelu_0.run(buf0, buf1, 2097152, stream=raw_stream0)
        return (buf1, )
"""


def test_parse_generated_maps_names_and_launch_lines():
    parsed = parse_generated(GENERATED)
    assert set(parsed["by_kernel"]) == {"triton_poi_fused_gelu_0"}
    assert parsed["by_kernel"]["triton_poi_fused_gelu_0"][0]["m"] == [
        "blocks.0.act|GELU"
    ]
    lines = GENERATED.splitlines()
    launch_lines = sorted(parsed["by_line"])
    assert [lines[n - 1].strip().split("(")[0] for n in launch_lines] == [
        "extern_kernels.addmm",
        "triton_poi_fused_gelu_0.run",
    ]


def test_module_path_normalization_and_common_module():
    from torch import nn

    assert (
        _module_path({"1": ("L['self'].layers[3].attn", nn.Linear)})
        == "layers.3.attn|Linear"
    )
    assert _module_path({"1": ("L['fn'][1]", nn.GELU)}) == "1|GELU"
    assert _module_path({}) is None
    assert common_module(["a.b.c|Linear"]) == "a.b.c (Linear)"
    assert common_module(["a.b.c|Linear", "a.b.d|GELU"]) == "a.b"
    assert common_module(["x|Linear", "y|GELU"]) == "<root>"


def test_static_attribution_triton_names_and_launch_sites(tmp_path):
    path = tmp_path / "gen.py"
    path.write_text(GENERATED)
    parsed = parse_generated(GENERATED)
    origins = {
        "by_kernel": parsed["by_kernel"],
        "by_file_line": {(str(path), n): r for n, r in parsed["by_line"].items()},
        "files": {str(path)},
        "modules": 1,
        "modules_with_origins": 1,
    }
    extern_line = min(parsed["by_line"])
    events = [
        {
            "kind": "kernel",
            "name": "triton_poi_fused_gelu_0",
            "start_ns": 0,
            "end_ns": 100,
            "pid": 1,
            "correlation": 1,
        },
        {
            "kind": "kernel",
            "name": "ampere_sgemm_128x64",
            "start_ns": 0,
            "end_ns": 300,
            "pid": 1,
            "correlation": 2,
        },
        {
            "kind": "kernel",
            "name": "vectorized_elementwise",
            "start_ns": 0,
            "end_ns": 50,
            "pid": 1,
            "correlation": 3,
        },
    ]
    with_sites = static_attribution(
        events, origins, {(1, 2, 0): (str(path), extern_line)}
    )
    assert with_sites["attributed_fraction_of_compiled"] == 1.0
    assert with_sites["outside_compiled_gpu_ms"] == pytest.approx(50 / 1e6)
    modules = {(m["module"], m["pass"]) for m in with_sites["top_modules"]}
    assert modules == {
        ("blocks.0.mlp.up (Linear)", "forward"),
        ("blocks.0.act (GELU)", "backward"),
    }
    assert with_sites["top_source_lines"][0]["line"] == "model.py:88"
    without = static_attribution(events, origins, None)
    assert without["attributed_fraction_of_compiled"] is None and without["limitation"]
    assert without["attributed_ms"] == pytest.approx(100 / 1e6)


@pytest.mark.slow
def test_gpu_origins_survive_inductor_cache_hit(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "TORCHINDUCTOR_CACHE_DIR": str(tmp_path / "inductor")}
    results = []
    for run in ("cold", "warm"):
        output = tmp_path / run
        subprocess.run(
            [
                sys.executable,
                "-m",
                "trainxray",
                "capture",
                "--launch-stacks",
                "--metrics-backend",
                "none",
                "--output",
                str(output),
                "--",
                sys.executable,
                str(root / "examples" / "train_transformer.py"),
                "--steps",
                "20",
                "--log-every",
                "1000",
            ],
            cwd=root,
            env=env,
            check=True,
        )
        results.append(
            json.loads((output / "summary.json").read_text())["static_provenance"]
        )
    cold, warm = results
    for result in results:
        assert (
            result["generated_modules_with_origins"] == result["generated_modules"] > 0
        )
        assert result["attributed_fraction_of_compiled"] >= 0.99
    # Same module attribution on a cache hit (ties among identical blocks reorder ranks).
    warm_top = {m["module"] for m in warm["top_modules"][:10]}
    cold_all = {m["module"] for m in cold["top_modules"]}
    assert warm_top <= cold_all
