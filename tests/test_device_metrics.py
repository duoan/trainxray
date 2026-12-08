import json
import subprocess
import sys
from pathlib import Path

import pytest

from trainxray.device_metrics import (
    device_condition,
    probe_hardware_profiling,
    slowdown_episodes,
    summarize_device_metrics,
)
from trainxray.perfetto_export import build_perfetto_bytes


def rows():
    out = []
    for i in range(100):
        capped = 40 <= i < 60
        out.append(
            {
                "device": 0,
                "timestamp_ns": i * 100_000_000,
                "util_gpu": 0 if i < 5 else 95,
                "sm_clock_mhz": 2000 if capped else 2800,
                "power_w": 300.0 if capped else 250.0,
                "temp_c": 70,
                "clock_reasons": ["sw_power_cap"]
                if capped
                else (["gpu_idle"] if i < 5 else []),
            }
        )
    return out


def test_summary_and_episodes():
    summary = summarize_device_metrics(rows())["devices"]["0"]
    assert (
        summary["power_w_max"] == 300.0 and summary["sm_clock_mhz_busy_median"] == 2800
    )
    assert summary["slowdown_fraction_of_busy"] == pytest.approx(20 / 95)
    assert summary["clock_reason_seconds"]["sw_power_cap"] == pytest.approx(2.0)
    (episode,) = slowdown_episodes(rows())
    assert episode["reasons"] == ["sw_power_cap"] and episode["samples"] == 20
    assert episode["min_sm_clock_mhz"] == 2000


def test_device_condition_distinguishes_throttled_window():
    data = rows()
    hot = device_condition(data, 40 * 10**8, 50 * 10**8)
    assert hot["throttled"] and hot["slowdown_reasons"] == {"sw_power_cap": 1.0}
    cool = device_condition(data, 10 * 10**8, 20 * 10**8)
    assert not cool["throttled"] and cool["sm_clock_mhz_median"] == 2800
    assert device_condition(data, -10, -5) is None


def test_probe_shape():
    probe = probe_hardware_profiling()
    assert {
        "profiling_admin_only",
        "has_admin",
        "dcgm_processes",
        "pc_sampling",
        "reasons",
    } <= set(probe)
    if probe["profiling_admin_only"] and not probe["has_admin"]:
        assert probe["pc_sampling"] == "unavailable" and probe["reasons"]


def test_perfetto_device_counter_tracks():
    data = build_perfetto_bytes([], {}, rows())
    assert "GPU 0 · SM clock (MHz) [NVML]".encode() in data
    assert b"sw_power_cap" in data


@pytest.mark.slow
def test_gpu_capture_records_device_metrics(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "dev"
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
            "150",
            "--log-every",
            "1000",
        ],
        cwd=root,
        check=True,
    )
    summary = json.loads((output / "summary.json").read_text())
    device = summary["device"]
    assert device["present"] and device["devices"]["0"]["samples"] > 5
    assert device["devices"]["0"]["util_gpu_mean"] > 0
    assert device["hardware_profiling"]["pc_sampling"] in {"available", "unavailable"}
    for row in summary["kernel_windows"].get("window_ranking", []):
        assert "device_condition" in row
