import json
import subprocess
import sys
from pathlib import Path

import pytest

from trainxray.cupti import detect_launcher
from trainxray.distributed import change_point, diagnose, render_text

MS = 1_000_000


def synthetic(
    ranks=4,
    steps=40,
    episode=range(20, 25),
    culprit=None,
    comm_slow=False,
    persistent_from=None,
    slow_kernel_rank=None,
):
    """Synchronous DP: compute kernel, then an NCCL all-reduce in which early ranks spin."""
    step_rows, kernels, ids = {}, {}, {}
    for rank in range(ranks):
        pid = 1000 + rank
        ids[pid] = {"rank": rank, "host": "h", "pid": pid}
        rows, events, t = {}, [], 0
        for step in range(steps):
            hot = step in episode or (
                persistent_from is not None and step >= persistent_from
            )
            compute = 5.0
            if hot and culprit is not None and rank == culprit:
                compute += 10.0
            slowest = 5.0 + (10.0 if hot and culprit is not None else 0.0)
            comm = 2.0 + (slowest - compute) + (10.0 if hot and comm_slow else 0.0)
            gemm = 1.0 * (1.3 if rank == slow_kernel_rank else 1.0)
            total = compute + comm + 3.0
            events.append((t, t + int(compute * MS), "volta_sgemm_compute"))
            for k in range(8):  # a shared kernel for L3
                start = t + int(k * 0.5 * MS)
                events.append((start, start + int(gemm * 0.1 * MS), "shared_gemm"))
            c0 = t + int(compute * MS)
            events.append(
                (c0, c0 + int(comm * MS), "ncclDevKernel_AllReduce_Sum_f32_RING_LL")
            )
            rows[step] = {
                "host_ms": total,
                "phases": {"data": 0.5, "forward": 1.0, "backward": total - 1.5},
                "gpu_phases": {},
                "gpu_start_ns": t,
                "gpu_end_ns": t + int(total * MS),
            }
            t += int(total * MS)
        step_rows[pid], kernels[pid] = rows, events
    return step_rows, kernels, ids


def test_compute_culprit_with_nccl_waiters():
    result = diagnose(*synthetic(culprit=3))
    (episode,) = result["episodes"]
    assert (episode["first_step"], episode["last_step"]) == (20, 24)
    l2 = episode["l2"]
    assert l2["culprits"][0]["rank"] == 3 and l2["culprits"][0]["cause"] == "compute"
    assert l2["waiting_ranks"] == [0, 1, 2]
    assert all(l2["ranks"][r]["comm_ms"] > 5 for r in (0, 1, 2))  # waiters spin in NCCL
    assert l2["compute_balance"] == "severe"
    assert "rank 3 compute slow" in render_text(result)


def test_slow_collective_on_all_ranks():
    result = diagnose(*synthetic(comm_slow=True))
    (episode,) = result["episodes"]
    assert (
        episode["l2"]["verdict"] == "collective slow on all ranks (no rank-local cause)"
    )
    assert (
        not episode["l2"]["culprits"] and episode["l2"]["compute_balance"] == "balanced"
    )


def test_persistent_degradation_from_change_point():
    result = diagnose(*synthetic(episode=range(0), culprit=1, persistent_from=25))
    (episode,) = result["episodes"]
    assert episode["kind"] == "persistent" and episode["first_step"] == 25
    assert episode["l2"]["culprits"][0]["rank"] == 1


def test_l3_flags_rank_with_slower_shared_kernel_and_l4_overlap():
    result = diagnose(*synthetic(culprit=0, slow_kernel_rank=2))
    found = {
        (o["rank"], o["kernel"]) for o in result["l3_whole_run"]["outlier_kernels"]
    }
    assert (2, "shared_gemm") in found  # slower shared kernel
    assert (0, "volta_sgemm_compute") in found  # the culprit's slow episode compute
    assert not any(rank in (1, 3) for rank, _ in found)
    l4 = result["l4"]["ranks"][1]
    assert 0 <= l4["bubble_fraction"] < 0.5 and l4["comm_overlap_fraction"] == 0


def test_change_point_ignores_noise():
    import random

    rng = random.Random(1)
    assert change_point([10 + rng.gauss(0, 0.3) for _ in range(60)]) is None
    shift = change_point([10.0] * 30 + [13.0] * 30)
    assert shift["step_index"] == 30 and shift["relative_shift"] == pytest.approx(0.3)


def test_single_rank_is_not_distributed():
    rows, kernels, ids = synthetic(ranks=1)
    assert not diagnose(rows, kernels, ids)["present"]


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (["torchrun", "--nproc-per-node", "2", "t.py"], "torchrun"),
        (
            ["/usr/bin/python3", "-m", "torch.distributed.run", "t.py"],
            "torch.distributed.run",
        ),
        (["accelerate", "launch", "t.py"], "accelerate"),
        (["python", "t.py"], None),
        (["python", "-m", "mypkg"], None),
    ],
)
def test_detect_launcher(command, expected):
    assert detect_launcher(command) == expected


@pytest.mark.slow
def test_gpu_torchrun_four_ranks_localizes_compute_fault(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "ddp"
    torchrun = Path(sys.executable).with_name("torchrun")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "trainxray",
            "capture",
            "--auto-steps",
            "--metrics-backend",
            "none",
            "--output",
            str(output),
            "--",
            str(torchrun),
            "--nproc-per-node",
            "4",
            str(root / "examples" / "ddp_train.py"),
            "--slow-rank",
            "1",
            "--slow-kind",
            "compute",
        ],
        cwd=root,
        check=True,
        timeout=600,
    )
    summary = json.loads((output / "summary.json").read_text())
    assert summary["valid_complete"]
    assert (
        len(list(output.glob("identity-*.json"))) == 4
    )  # ranks only, not the launcher
    episodes = summary["distributed"]["episodes"]
    hit = [e for e in episodes if e["first_step"] <= 30 <= e["last_step"]]
    assert hit and hit[0]["l2"]["culprits"][0]["rank"] == 1
    assert hit[0]["l2"]["culprits"][0]["cause"] == "compute"
    assert (output / "distributed.html").exists()


def test_parallel_coordinates_recorded_at_mesh_creation(tmp_path, monkeypatch):
    from trainxray import parallel

    class Shape:
        shape = (2, 2)

    class FakeMesh:
        mesh_dim_names = ("dp", "tp")
        mesh = Shape()

        def get_coordinate(self):
            return [1, 0]

    monkeypatch.setattr(parallel, "_coords", {})
    monkeypatch.setattr(parallel, "_sizes", {})
    monkeypatch.setattr(parallel, "_written", False)
    parallel._record_mesh(FakeMesh())
    assert parallel.coordinates() == {
        "coords": {"dp": 1, "tp": 0},
        "sizes": {"dp": 2, "tp": 2},
    }
    monkeypatch.setenv("TRAINXRAY_DIR", str(tmp_path))
    parallel.write_coordinates()
    (path,) = tmp_path.glob("parallel-*.json")
    assert parallel.read_coordinates(tmp_path) == {
        int(path.stem.split("-")[1]): {"dp": 1, "tp": 0}
    }


def test_culprit_rendered_with_coordinates():
    rows, kernels, ids = synthetic(culprit=3)
    ids[1003]["coords"] = {"dp": 1, "tp": 1}
    assert "culprit rank 3 (dp=1, tp=1): compute" in render_text(
        diagnose(rows, kernels, ids)
    )


def test_side_stream_work_past_end_marker_counts():
    rows, kernels, ids = synthetic(ranks=2, episode=range(0))
    pid = 1000
    row = rows[pid][5]
    row["gpu_end_ns"] -= 3 * MS  # end marker before the NCCL kernel finishes
    result = diagnose(rows, kernels, ids)
    assert result["present"]
    from trainxray.distributed import attach_gpu_usage

    steps = {0: rows[pid]}
    attach_gpu_usage(steps, {0: kernels[pid]})
    assert steps[0][5]["comm_ms"] == pytest.approx(
        2.0
    )  # whole all-reduce still counted
