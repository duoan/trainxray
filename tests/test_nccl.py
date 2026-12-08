import json
import shutil
import subprocess
from pathlib import Path

import pytest

from trainxray.nccl import arrival_skew, build_nccl_profiler, summarize_nccl

ROOT = Path(__file__).resolve().parents[1]
MS = 1_000_000


def op(rank, seq, start, *, func="AllReduce", dur=2 * MS, gpu=1 * MS):
    return {
        "kind": "nccl",
        "op": "coll",
        "func": func,
        "seq": seq,
        "count": 1 << 20,
        "datatype": "ncclFloat32",
        "algo": "RING",
        "proto": "SIMPLE",
        "channels": 2,
        "comm_id": 7,
        "comm_name": "default_pg:0",
        "rank": rank,
        "nranks": 4,
        "start_ns": start,
        "enqueued_ns": start + 10,
        "end_ns": start + dur,
        "complete": True,
        "channels_seen": 2,
        "gpu_timer_start": 100,
        "gpu_timer_end": 100 + gpu,
    }


def test_arrival_skew_names_the_rank_everyone_waits_for():
    ops = []
    for seq in range(50):
        base = seq * 100 * MS
        for rank in range(4):
            late = 5 * MS if rank == 2 else rank * 10_000
            ops.append(op(rank, seq, base + late))
    result = arrival_skew(ops)
    assert result["instances"] == 50
    assert result["laggard_rank"] == 2
    assert result["last_arrival_share"]["2"] == 1.0
    assert result["median_skew_ms"] == pytest.approx(5.0)
    assert result["wait_ms_by_rank"]["2"] == 0.0


def test_arrival_skew_no_laggard_when_balanced():
    ops = [
        op(rank, seq, seq * 100 * MS + ((rank + seq) % 4) * 1000)
        for seq in range(40)
        for rank in range(4)
    ]
    assert arrival_skew(ops)["laggard_rank"] is None


def test_summarize_reads_records_and_tolerates_torn_line(tmp_path):
    lines = [{"kind": "comm", "comm_id": 7, "nranks": 4, "rank": 0}]
    lines += [op(0, seq, seq * MS) for seq in range(10)]
    lines += [{"kind": "comm_end", "comm_id": 7, "dropped": 0, "incomplete": 3}]
    (tmp_path / "nccl-11.jsonl").write_text(
        "\n".join(json.dumps(x) for x in lines) + '\n{"kind": "nc'
    )
    summary = summarize_nccl(tmp_path)
    assert summary["present"] and summary["ops"] == 10 and summary["incomplete"] == 3
    (row,) = summary["by_function"]
    assert (
        row["func"] == "AllReduce"
        and row["algo"] == "RING"
        and row["median_ms"] == pytest.approx(2.0)
    )
    assert row["busbw_gbps"] == pytest.approx(4.19, abs=0.01)  # 4 MiB per op over 1 ms
    assert summarize_nccl(tmp_path / "missing") == {"present": False}


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ unavailable")
def test_plugin_builds_and_exports_v5():
    library, reason = build_nccl_profiler()
    assert library is not None, reason
    symbols = subprocess.run(
        ["nm", "-D", str(library)], capture_output=True, text=True
    ).stdout
    assert " D ncclProfiler_v5" in symbols


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ unavailable")
def test_plugin_lifetime_under_sanitizers(tmp_path):
    """Replays NCCL's call order: collectives stop (enqueue) before their channel
    children start; slots recycle past the ring size. ASan/UBSan must stay quiet."""
    binary = tmp_path / "harness"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O1",
            "-g",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
            "-pthread",
            str(ROOT / "tests/native/nccl_plugin_harness.cpp"),
            str(ROOT / "src/trainxray/nccl_profiler/plugin.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], env={"TRAINXRAY_DIR": str(tmp_path)}, check=True)
    summary = summarize_nccl(tmp_path)
    (coll,) = [r for r in summary["by_function"] if r["op"] == "coll"]
    assert coll["count"] == coll["complete"] == 200
    assert coll["gpu_median_ms"] == pytest.approx(4003 / 1e6, abs=1e-4)
    assert summary["incomplete"] == 10000 and summary["dropped"] == 0


@pytest.mark.slow
def test_gpu_nccl_plugin_records_real_ops(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not torch.distributed.is_nccl_available():
        pytest.skip("CUDA/NCCL unavailable")
    script = tmp_path / "p2p.py"
    script.write_text(
        "import os, torch, torch.distributed as dist\n"
        "os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT='29541', RANK='0', WORLD_SIZE='1')\n"
        "dist.init_process_group('nccl', device_id=torch.device('cuda:0'))\n"
        "x = torch.ones(1 << 20, device='cuda'); y = torch.empty_like(x)\n"
        "for _ in range(8):\n"
        "    for r in dist.batch_isend_irecv([dist.P2POp(dist.isend, x, 0), dist.P2POp(dist.irecv, y, 0)]):\n"
        "        r.wait()\n"
        "torch.cuda.synchronize(); dist.destroy_process_group()\n"
    )
    import sys

    output = tmp_path / "cap"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "trainxray",
            "capture",
            "--nccl",
            "--metrics-backend",
            "none",
            "--output",
            str(output),
            "--",
            sys.executable,
            str(script),
        ],
        cwd=ROOT,
        check=True,
    )
    summary = json.loads((output / "summary.json").read_text())["nccl"]
    funcs = {r["func"]: r["count"] for r in summary["by_function"]}
    assert funcs == {"Send": 8, "Recv": 8}
    assert summary["plugin"]["library"].endswith(".so")
