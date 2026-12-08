"""Launch-stack joins, graph clone resolution, and folded/pprof encodings."""

import gzip
import json
import subprocess
import sys
from array import array
from pathlib import Path

import pytest

from trainxray.launch_profile import (
    NO_PYTHON_STACK,
    build_launch_profile,
    encode_pprof,
    export_launch_profile,
    generated_origin,
)

USER = ["/work/train.py", "forward", 12]
LIB = ["/venv/lib/python3.10/site-packages/torch/nn/modules/linear.py", "forward", 125]


def write_capture(
    directory: Path, records: list[dict], launches: list[tuple[int, int]]
):
    (directory / "stacks-42.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )
    packed = array("Q", [(corr << 32) | stack for corr, stack in launches])
    (directory / "launches-42.bin").write_bytes(packed.tobytes())


def kernel(start: int, end: int, correlation: int, node: int = 0, name: str = "k"):
    return dict(
        kind="kernel",
        name=name,
        start_ns=start,
        end_ns=end,
        pid=42,
        device=0,
        context=1,
        stream=7,
        correlation=correlation,
        graph_node_id=node,
    )


@pytest.fixture
def capture(tmp_path: Path) -> Path:
    write_capture(
        tmp_path,
        [
            {"kind": "stack", "stack_id": 2, "frames": [LIB, USER]},
            {
                "kind": "stack",
                "stack_id": 3,
                "frames": [
                    [
                        "/venv/lib/python3.10/site-packages/torch/cuda/graphs.py",
                        "replay",
                        9,
                    ]
                ],
            },
            {
                "kind": "stack",
                "stack_id": 4,
                "frames": [
                    ["/venv/lib/python3.10/site-packages/torch/x.py", "instantiate", 3]
                ],
            },
            # node 100 captured inside a kernel launch; 200 is its instantiated clone.
            {
                "kind": "graph_node",
                "graph_node_id": 100,
                "stack_id": 2,
                "captured": True,
            },
            {
                "kind": "graph_node",
                "graph_node_id": 200,
                "stack_id": 4,
                "captured": False,
            },
            {
                "kind": "graph_clone",
                "graph_node_id": 200,
                "original_graph_node_id": 100,
            },
            # node 300 only ever seen outside capture: weak evidence still used.
            {
                "kind": "graph_node",
                "graph_node_id": 300,
                "stack_id": 4,
                "captured": False,
            },
        ],
        [(1, 2), (2, NO_PYTHON_STACK), (3, 3)],
    )
    return tmp_path


def test_join_sources_and_fractions(capture: Path):
    events = [
        kernel(0, 100, 1),  # launch -> stack 2
        kernel(100, 400, 2),  # launch from a thread without Python frames
        kernel(400, 1000, 3, node=200, name="gemm"),  # clone chain -> captured stack 2
        kernel(1000, 1100, 3, node=300),  # weak node stack 4
        kernel(1100, 1200, 3, node=999),  # unknown node -> graph launch stack 3
        kernel(1200, 1300, 77),  # no launch record
        {"kind": "memcpy", "name": "memcpy", "start_ns": 0, "end_ns": 5, "pid": 42},
    ]
    summary, aggregate, _ = build_launch_profile(capture, events)
    by_source = summary["by_source"]
    assert by_source["launch"]["kernel_count"] == 2
    assert by_source["graph_capture"] == {"kernel_count": 1, "gpu_ms": 0.0006}
    assert by_source["graph_node"]["kernel_count"] == 1
    assert by_source["graph_launch"]["kernel_count"] == 1
    assert by_source["unattributed"]["kernel_count"] == 1
    assert summary["kernel_count"] == 6
    assert summary["attributed_gpu_fraction"] == pytest.approx(1200 / 1300)
    assert summary["no_python_frames_gpu_fraction"] == pytest.approx(300 / 1300)
    assert aggregate[(42, 2, "gemm")] == [600, 1]
    top = summary["top_user_lines"][0]
    assert top["user_frame"] == "/work/train.py:12 (forward)"
    assert top["gpu_ms"] == pytest.approx(0.0007)
    assert top["top_kernels"][0]["name"] == "gemm"
    assert not summary["health_issues"]


def test_backward_kernels_join_forward_stack_by_sequence(tmp_path: Path):
    import struct

    write_capture(
        tmp_path,
        [{"kind": "stack", "stack_id": 2, "frames": [LIB, USER]}],
        [(1, 2), (5, NO_PYTHON_STACK), (6, NO_PYTHON_STACK), (7, NO_PYTHON_STACK)],
    )
    # Forward thread 3 created node seq 40 for stack 2; a later launch reusing
    # seq 40 (e.g. a no-grad op) must not steal ownership.
    (tmp_path / "fwdseq-42.bin").write_bytes(
        struct.pack("<QII", 40, 3, 2) + struct.pack("<QII", 40, 3, 99)
    )
    (tmp_path / "bwdseq-42.bin").write_bytes(
        struct.pack("<IIQ", 5, 3, 40) + struct.pack("<IIQ", 6, 3, 41)
    )
    events = [
        kernel(0, 10, 1),
        kernel(10, 40, 5, name="mm_bwd"),
        kernel(40, 50, 6),
        kernel(50, 60, 7),
    ]
    summary, aggregate, stacks = build_launch_profile(tmp_path, events)
    assert summary["by_source"]["backward_seq"] == {
        "kernel_count": 1,
        "gpu_ms": 0.00003,
    }
    assert summary["backward_unmatched"]["kernel_count"] == 1  # seq 41 has no forward
    assert summary["no_python_frames_gpu_fraction"] == pytest.approx(20 / 60)
    derived = next(sid for (_, sid, name) in aggregate if name == "mm_bwd")
    assert stacks[42][derived][0] == ["<autograd>", "[backward]", 0]
    assert stacks[42][derived][1:] == [LIB, USER]
    users = {line["user_frame"] for line in summary["top_user_lines"]}
    assert "[backward] /work/train.py:12 (forward)" in users


def test_undefined_stack_is_reported_not_guessed(tmp_path: Path):
    write_capture(tmp_path, [], [(1, 9)])
    summary, aggregate, _ = build_launch_profile(tmp_path, [kernel(0, 10, 1)])
    assert summary["by_source"]["unattributed"]["kernel_count"] == 1
    assert not aggregate
    assert any("stack 9" in issue for issue in summary["health_issues"])


def _decode(buffer: bytes) -> list[tuple[int, int, object]]:
    """Minimal protobuf wire decoder: (field, wire type, value) triples."""
    out, i = [], 0

    def varint():
        nonlocal i
        shift = value = 0
        while True:
            byte = buffer[i]
            i += 1
            value |= (byte & 0x7F) << shift
            shift += 7
            if byte < 0x80:
                return value

    while i < len(buffer):
        key = varint()
        number, wire = key >> 3, key & 7
        if wire == 0:
            out.append((number, wire, varint()))
        elif wire == 2:
            length = varint()
            out.append((number, wire, buffer[i : i + length]))
            i += length
        else:
            raise AssertionError(f"unexpected wire type {wire}")
    return out


def _varints(payload: bytes) -> list[int]:
    values, value, shift = [], 0, 0
    for byte in payload:
        value |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            values.append(value)
            value = shift = 0
    return values


def test_folded_and_pprof_outputs(capture: Path):
    events = [kernel(0, 100, 1, name="gemm"), kernel(100, 400, 2, name="bwd")]
    summary = export_launch_profile(capture, events, requested=True)
    assert summary["complete"] and summary["outputs"]
    folded = (capture / "gpu_launch.folded").read_text().splitlines()
    assert "forward (train.py:12);forward (linear.py:125);[gpu] gemm 100" in folded
    assert "[no Python frames];[gpu] bwd 300" in folded

    fields = _decode(gzip.decompress((capture / "gpu_launch.pb.gz").read_bytes()))
    strings = [value.decode() for number, _, value in fields if number == 6]
    assert strings[0] == ""
    assert {
        "gpu_time",
        "nanoseconds",
        "kernels",
        "[gpu] gemm",
        "/work/train.py",
    } <= set(strings)
    samples = [_decode(value) for number, _, value in fields if number == 2]
    values = sorted(
        _varints(next(v for n, _, v in sample if n == 2)) for sample in samples
    )
    assert values == [[100, 1], [300, 1]]  # [gpu_time ns, kernel count]


def test_pprof_location_ids_are_consistent():
    aggregate = {(42, 2, "k"): [5, 1]}
    payload = encode_pprof(aggregate, {42: {2: [USER]}})
    fields = _decode(payload)
    location_ids = {_decode(v)[0][2] for n, _, v in fields if n == 4}
    function_ids = {_decode(v)[0][2] for n, _, v in fields if n == 5}
    assert location_ids == {1, 2} and function_ids == {1, 2}


def test_generated_origin_reads_inductor_comment(tmp_path: Path):
    directory = tmp_path / "torchinductor_user" / "ab"
    directory.mkdir(parents=True)
    source = directory / "cab.py"
    source.write_text(
        "def call(args):\n"
        "    # Topologically Sorted Source Nodes: [linear], Original ATen: [aten.mm]\n"
        "    extern_kernels.mm(a, b, out=c)\n"
        "    triton_poi_fused_0.run(c)\n"
    )
    assert generated_origin(str(source), 3) == "[aten.mm]"
    assert generated_origin(str(source), 4) == "[aten.mm]"
    assert generated_origin(str(source), 1) is None
    assert generated_origin("/elsewhere/model.py", 3) is None


def test_requested_without_native_output_is_unhealthy(tmp_path: Path):
    summary = export_launch_profile(tmp_path, [], requested=True)
    assert not summary["present"] and not summary["complete"]
    assert summary["health_issues"]


@pytest.mark.slow
def test_gpu_capture_attributes_compiled_and_eager(tmp_path: Path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    root = Path(__file__).resolve().parents[1]
    for name, extra in (("compiled", []), ("eager", ["--no-compile"])):
        output = tmp_path / name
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
                "6",
                *extra,
            ],
            cwd=root,
            check=True,
        )
        summary = json.loads((output / "summary.json").read_text())
        launch = summary["launch_stacks"]
        assert launch["complete"], launch["health_issues"]
        assert launch["attributed_gpu_fraction"] > 0.99
        users = [line["user_frame"] for line in launch["top_user_lines"]]
        assert any("train_transformer.py" in user for user in users)
        if name == "eager":
            # Eager backward joins forward stacks through autograd sequence numbers.
            assert launch["by_source"]["backward_seq"]["kernel_count"] > 0
            assert launch["no_python_frames_gpu_fraction"] < 0.05
            assert any(user.startswith("[backward] ") for user in users)
