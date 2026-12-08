import json
import subprocess
import sys
from pathlib import Path

import pytest

from trainxray.memory import analyze_snapshot

MB = 2**20


def frames(line):
    return [
        {
            "filename": "/usr/lib/python3/site-packages/torch/x.py",
            "line": 1,
            "name": "lib",
        },
        {"filename": "/work/train.py", "line": line, "name": "step"},
    ]


def snapshot():
    # 100 MB were already allocated before the (truncated) trace window starts.
    trace = [
        {
            "action": "segment_alloc",
            "addr": 0,
            "size": 600 * MB,
            "frames": [],
            "time_us": 1,
        },
        {
            "action": "alloc",
            "addr": 1,
            "size": 200 * MB,
            "frames": frames(10),
            "time_us": 2,
        },
        {
            "action": "alloc",
            "addr": 2,
            "size": 250 * MB,
            "frames": frames(20),
            "time_us": 3,
        },
        {
            "action": "free_requested",
            "addr": 2,
            "size": 250 * MB,
            "frames": [],
            "time_us": 4,
        },
        {
            "action": "free_completed",
            "addr": 2,
            "size": 250 * MB,
            "frames": [],
            "time_us": 5,
        },
        {
            "action": "oom",
            "addr": 0,
            "size": 900 * MB,
            "device_free": 10 * MB,
            "frames": frames(30),
            "time_us": 6,
        },
    ]
    segments = [
        {
            "device": 0,
            "address": 0,
            "total_size": 1000 * MB,
            "allocated_size": 300 * MB,
            "blocks": [
                {"size": 100 * MB, "state": "active_allocated"},
                {"size": 200 * MB, "state": "active_allocated"},
                {"size": 700 * MB, "state": "inactive"},
            ],
        }
    ]
    return {"device_traces": [trace], "segments": segments}


def test_peak_reconstruction_from_truncated_trace():
    device = analyze_snapshot(snapshot())["0"]
    assert device["end_allocated_mb"] == 300
    assert device["peak_allocated_mb"] == 550  # 100 pre-window + 200 + 250
    assert device["reserved_at_peak_mb"] == 1000
    assert device["fragmentation_at_peak_mb"] == 450
    assert device["allocated_before_trace_window_mb"] == 100
    assert [(s["site"], s["mb"]) for s in device["peak_sites"]] == [
        ("/work/train.py:20 (step)", 250),
        ("/work/train.py:10 (step)", 200),
    ]
    (oom,) = device["ooms"]
    assert (
        oom["requested_bytes"] == 900 * MB and oom["site"] == "/work/train.py:30 (step)"
    )


@pytest.mark.slow
def test_gpu_oom_snapshot(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    script = tmp_path / "oom.py"
    script.write_text(
        "import torch\ntorch.ones(1024, device='cuda').sum().item()  # some GPU activity\n"
        "keep = []\ntry:\n    for _ in range(256):\n"
        "        keep.append(torch.empty(1 << 30, dtype=torch.uint8, device='cuda'))\n"
        "except torch.OutOfMemoryError:\n    pass\nkeep.clear()\n"
    )
    output = tmp_path / "mem"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "trainxray",
            "capture",
            "--memory",
            "--metrics-backend",
            "none",
            "--output",
            str(output),
            "--",
            sys.executable,
            str(script),
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
    memory = json.loads((output / "summary.json").read_text())["memory"]
    reasons = [s["reason"] for s in memory["snapshots"]]
    assert reasons == ["oom", "exit"]
    oom = memory["snapshots"][0]["devices"]["0"]
    assert oom["ooms"] and oom["ooms"][0]["requested_bytes"] == 1 << 30
    assert oom["peak_sites"][0]["site"].startswith(str(script))
    assert oom["peak_allocated_mb"] >= 1024
