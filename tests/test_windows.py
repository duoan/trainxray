"""ARGUS-style clustering, mixture W1 and windowed anomaly detection."""

import math
import random

import pytest

from trainxray.windows import (
    cluster_durations,
    kernel_windows,
    mixture_cdf,
    wasserstein1,
)


def lognormal(
    rng: random.Random, median_ns: float, sigma: float, n: int
) -> list[float]:
    return [median_ns * math.exp(rng.gauss(0, sigma)) for _ in range(n)]


def test_unimodal_stays_one_cluster():
    rng = random.Random(1)
    clusters = cluster_durations(lognormal(rng, 50_000, 0.05, 500))
    assert len(clusters) == 1
    assert clusters[0]["count"] == 500
    assert clusters[0]["p50_ns"] == pytest.approx(50_000, rel=0.02)


def test_bimodal_splits_at_valley_and_keeps_counts():
    rng = random.Random(2)
    data = lognormal(rng, 20_000, 0.05, 300) + lognormal(rng, 400_000, 0.05, 100)
    clusters = cluster_durations(data)
    assert [c["count"] for c in clusters] == [300, 100]
    assert clusters[0]["p50_ns"] == pytest.approx(20_000, rel=0.02)
    assert clusters[1]["p50_ns"] == pytest.approx(400_000, rel=0.02)


def test_small_side_is_not_split_off_as_noise():
    rng = random.Random(3)
    # 3 outliers out of 400 are fewer than max(5, 3% n) = 12: no extra cluster.
    data = lognormal(rng, 20_000, 0.05, 397) + [2_000_000] * 3
    assert len(cluster_durations(data)) == 1


def test_degenerate_inputs():
    assert cluster_durations([]) == []
    assert cluster_durations([7] * 50) == [{"count": 50, "p50_ns": 7.0, "p99_ns": 7.0}]
    assert cluster_durations([0, 0, 1])[0]["count"] == 3  # floored at 1 ns


def test_mixture_cdf_and_w1_scale():
    a = [{"count": 10, "p50_ns": 1000.0, "p99_ns": 1100.0}]
    b = [{"count": 10, "p50_ns": 2000.0, "p99_ns": 2200.0}]
    assert mixture_cdf(a, 1000.0) == pytest.approx(0.5)
    assert wasserstein1(a, a) == pytest.approx(0.0, abs=1e-6)
    # Two narrow distributions ~1000 ns apart: W1 is about their mean shift.
    assert wasserstein1(a, b) == pytest.approx(1000, rel=0.05)
    assert wasserstein1(a, b) == pytest.approx(wasserstein1(b, a))


def kernel_events(rng: random.Random, windows: int, slow_window: int | None):
    events = []
    step = 1_000_000  # 1 ms apart, 100 kernels per 100 ms window
    t = 0
    for w in range(windows):
        for i in range(100):
            fast = 20_000 if i % 2 else 300_000  # bimodal by position
            scale = 1.5 if w == slow_window else 1.0
            duration = int(fast * scale * math.exp(rng.gauss(0, 0.03)))
            events.append(
                dict(
                    kind="kernel",
                    name="gemm",
                    pid=1,
                    device=0,
                    stream=7,
                    start_ns=t,
                    end_ns=t + duration,
                )
            )
            t += step
    return events


def test_windowed_summary_detects_degraded_window_only():
    rng = random.Random(4)
    summary = kernel_windows(
        kernel_events(rng, 8, slow_window=5), window_ns=100_000_000
    )
    assert summary["window_count"] == 8
    assert summary["multimodal_groups"] == 8  # each window keeps both modes
    assert [a["window"] for a in summary["anomalies"]] == [5]
    assert (
        summary["anomalies"][0]["window_typical_ns"]
        > summary["anomalies"][0]["pooled_typical_ns"]
    )
    assert summary["cluster_records"] == 16
    assert summary["kernel_events"] == 800


def test_steady_windows_raise_no_anomaly():
    rng = random.Random(5)
    summary = kernel_windows(
        kernel_events(rng, 8, slow_window=None), window_ns=100_000_000
    )
    assert summary["anomalies"] == []


def test_adaptive_window_and_empty_input():
    assert kernel_windows([])["present"] is False
    rng = random.Random(6)
    summary = kernel_windows(
        kernel_events(rng, 4, None), target_windows=4, min_window_ns=1
    )
    assert summary["window_count"] == 4


@pytest.fixture(scope="module")
def native_cluster():
    import ctypes

    from trainxray.cupti import build_collector

    try:
        library = ctypes.CDLL(str(build_collector()))
    except (RuntimeError, OSError) as exc:  # no CUDA SDK / compiler on this host
        pytest.skip(f"native collector unavailable: {exc}")
    function = library.trainxray_cluster_durations
    function.restype = ctypes.c_size_t
    function.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
    ]

    def run(values: list[float]) -> list[dict[str, float]]:
        data = (ctypes.c_double * max(1, len(values)))(*values)
        out = (ctypes.c_double * 48)()
        count = function(data, len(values), out, 16)
        return [
            {
                "count": int(out[3 * i]),
                "p50_ns": out[3 * i + 1],
                "p99_ns": out[3 * i + 2],
            }
            for i in range(min(count, 16))
        ]

    return run


@pytest.mark.parametrize("seed", range(40))
def test_native_clustering_matches_reference(native_cluster, seed):
    rng = random.Random(seed)
    modes = rng.randint(1, 3)
    data: list[float] = []
    for _ in range(modes):
        data += lognormal(
            rng,
            rng.choice([5e3, 4e4, 3e5, 2e6]),
            rng.uniform(0.02, 0.3),
            rng.randint(3, 200),
        )
    rng.shuffle(data)
    data = [float(int(d)) for d in data]  # collector durations are integer ns
    expected = cluster_durations(data)
    actual = native_cluster(data)
    assert [c["count"] for c in actual] == [c["count"] for c in expected]
    for a, e in zip(actual, expected):
        assert a["p50_ns"] == pytest.approx(e["p50_ns"], rel=1e-12)
        assert a["p99_ns"] == pytest.approx(e["p99_ns"], rel=1e-12)


def test_native_clustering_large_input_uses_quantile_sample(native_cluster):
    rng = random.Random(99)
    data = [
        float(int(d))
        for d in lognormal(rng, 2e4, 0.05, 3000) + lognormal(rng, 4e5, 0.05, 1000)
    ]
    assert (
        [c["count"] for c in native_cluster(data)]
        == [c["count"] for c in cluster_durations(data)]
        == [3000, 1000]
    )


@pytest.mark.slow
def test_gpu_flight_windows_rank_contended_window_first(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "flight"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "trainxray",
            "capture",
            "--flight",
            "--window-ms",
            "250",
            "--metrics-backend",
            "none",
            "--output",
            str(output),
            "--",
            sys.executable,
            str(root / "examples" / "train_transformer.py"),
            "--no-compile",
            "--steps",
            "220",
            "--log-every",
            "1000",
            "--gpu-contention-steps",
            "120:140",
        ],
        cwd=root,
        check=True,
    )
    windows = json.loads((output / "summary.json").read_text())["kernel_windows"]
    assert windows["present"] and windows["source"] == "native online collector"
    contended = {
        row["window"]
        for row in windows["windows"]
        for group in row["groups"]
        if "sleep" in group["name"].lower() or "spin" in group["name"].lower()
    }
    assert contended, "spin kernels should appear in the window summaries"
    assert windows["window_ranking"], "contention should produce a flagged window"
    assert windows["window_ranking"][0]["window"] in contended
