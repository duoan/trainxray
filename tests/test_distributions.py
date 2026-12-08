"""Kernel density and temporal distribution changes use bounded diagnostics."""

import math

import pytest

from trainxray.distributions import kernel_distributions


def kernels(durations: list[int], **changes: object) -> list[dict]:
    return [
        dict(
            kind="kernel",
            pid=42,
            device=0,
            stream=1,
            name="gemm",
            start_ns=i * 1_000_000,
            end_ns=i * 1_000_000 + d,
            **changes,
        )
        for i, d in enumerate(durations)
    ]


def test_degenerate_and_single_sample_are_finite() -> None:
    row = kernel_distributions(kernels([0]))[0]
    assert row["full_count"] == row["sampled_count"] == 1
    assert row["drift"]["score"] is None
    kde = row["kde"]
    assert kde["bandwidth_log"] >= 0.05
    assert len(kde["duration_ms"]) == len(kde["density"]) == 64
    assert all(math.isfinite(x) and x >= 0 for x in kde["density"])
    assert kde["modes_ms"]
    constant = kernel_distributions(kernels([1000] * 10))[0]
    assert constant["drift"]["score"] == 0
    assert constant["p50_ms"] == constant["p99_ms"] == 0.001


def test_bimodal_fixture_has_two_modes() -> None:
    row = kernel_distributions(kernels([1000] * 100 + [1_000_000] * 100))[0]
    assert len(row["kde"]["modes_ms"]) == 2
    assert row["kde"]["modes_ms"][0] < 0.01
    assert row["kde"]["modes_ms"][1] > 0.1
    assert row["sampled_count"] == 128
    assert row["full_count"] == 200
    assert row == kernel_distributions(kernels([1000] * 100 + [1_000_000] * 100))[0]


def test_temporal_change_is_normalized_and_input_order_independent() -> None:
    changed = kernels([1000] * 100 + [10_000] * 100)
    result = kernel_distributions(changed)[0]
    assert result["drift"]["score"] == pytest.approx(9000 / 5500)
    assert result == kernel_distributions(list(reversed(changed)))[0]
    steady = kernel_distributions(kernels([1000, 10_000] * 100))[0]
    assert steady["drift"]["score"] == 0
    assert "wasserstein" in result["drift"]["method"]


def test_grouping_keeps_ranks_devices_streams_and_kernels_separate() -> None:
    events = kernels([1000])
    for field, value in [("pid", 7), ("device", 1), ("stream", 8), ("name", "other")]:
        changed = dict(events[0])
        changed[field] = value
        events.append(changed)
    events.append(dict(events[0], kind="memcpy"))
    rows = kernel_distributions(events)
    assert len(rows) == 5
    assert all(row["full_count"] == 1 for row in rows)
    assert kernel_distributions([]) == []
