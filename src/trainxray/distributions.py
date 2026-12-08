"""Bounded, per-kernel distribution diagnostics using only the standard library.

Density is estimated on log duration, not wall-clock activity or utilization.
Temporal drift compares halves of one PID/device/stream/kernel group, never ranks.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

_MAX_SAMPLES = 128
_GRID_SIZE = 64
_MIN_BANDWIDTH = 0.05


def _quantile(ordered: list[float], fraction: float) -> float:
    position = (len(ordered) - 1) * fraction
    left = math.floor(position)
    right = math.ceil(position)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def _sample(ordered: list[float]) -> list[float]:
    if len(ordered) <= _MAX_SAMPLES:
        return ordered
    return [_quantile(ordered, i / (_MAX_SAMPLES - 1)) for i in range(_MAX_SAMPLES)]


def _kde(durations_ns: list[float]) -> dict[str, Any]:
    # The floor represents one nanosecond. Preserve zero durations in the exact
    # quantiles; clipping here makes log density well-defined for timer ties.
    logs = [math.log(max(value, 1.0) / 1e6) for value in durations_ns]
    count = len(logs)
    mean = math.fsum(logs) / count
    variance = math.fsum((value - mean) ** 2 for value in logs) / max(1, count - 1)
    std = math.sqrt(variance)
    iqr_scale = (_quantile(logs, 0.75) - _quantile(logs, 0.25)) / 1.34
    scale = min(std, iqr_scale) if iqr_scale > 0 else std
    bandwidth = max(_MIN_BANDWIDTH, 0.9 * scale * count**-0.2)
    low, high = logs[0] - 3 * bandwidth, logs[-1] + 3 * bandwidth
    grid = [low + (high - low) * i / (_GRID_SIZE - 1) for i in range(_GRID_SIZE)]
    normalizer = count * bandwidth * math.sqrt(2 * math.pi)
    density = [
        math.fsum(math.exp(-0.5 * ((point - value) / bandwidth) ** 2) for value in logs)
        / normalizer
        for point in grid
    ]
    modes = [
        math.exp(grid[i])
        for i in range(1, _GRID_SIZE - 1)
        if density[i] >= density[i - 1] and density[i] > density[i + 1]
    ]
    return {
        "transform": "natural_log_duration_ms",
        "duration_ms": [math.exp(value) for value in grid],
        "density": density,
        "density_units": "per natural-log millisecond",
        "modes_ms": modes,
        "bandwidth_log": bandwidth,
        "bandwidth_lower_bound_log": _MIN_BANDWIDTH,
        "duration_floor_ns": 1,
        "method": "Gaussian KDE on deterministic quantile sample; Silverman bandwidth",
    }


def _drift(temporal_ns: list[float]) -> dict[str, Any]:
    split = len(temporal_ns) // 2
    first, second = sorted(temporal_ns[:split]), sorted(temporal_ns[split:])
    score = None
    if first and second:
        # A bounded quantile approximation avoids a quadratic pairwise distance.
        distance = (
            math.fsum(
                abs(
                    _quantile(first, (i + 0.5) / _GRID_SIZE)
                    - _quantile(second, (i + 0.5) / _GRID_SIZE)
                )
                for i in range(_GRID_SIZE)
            )
            / _GRID_SIZE
        )
        score = distance / max(1.0, math.fsum(temporal_ns) / len(temporal_ns))
    return {
        "score": score,
        "method": "wasserstein1_64_midpoint_quantiles / pooled_mean_duration",
        "first_count": len(first),
        "second_count": len(second),
        "scope": "first vs second temporal half within this PID/device/stream/kernel",
        "interpretation": "descriptive distribution change, not an anomaly probability or cross-rank comparison",
        "normalization_floor_ns": 1,
    }


def kernel_distributions(events: list[dict]) -> list[dict]:
    """Summarize raw native kernel events independently per PID/device/stream/name.

    Sorting costs O(n log n); each group's density uses at most 128 observations
    and 64 grid points. p50/p99 retain the full population. Drift compares the
    first and second halves ordered by start timestamp. Its normalized score is
    not a probability and may exceed one. A singleton has no drift estimate.
    """
    groups: dict[tuple, list[tuple[float, float]]] = defaultdict(list)
    for event in events:
        if event.get("kind") != "kernel":
            continue
        key = tuple(event[field] for field in ("pid", "device", "stream", "name"))
        groups[key].append((event["start_ns"], event["end_ns"] - event["start_ns"]))
    result = []
    for (pid, device, stream, name), records in sorted(groups.items()):
        records.sort()
        temporal = [duration for _, duration in records]
        ordered = sorted(temporal)
        sampled = _sample(ordered)
        result.append(
            {
                "pid": pid,
                "device": device,
                "stream": stream,
                "name": name,
                "full_count": len(ordered),
                "sampled_count": len(sampled),
                "p50_ms": _quantile(ordered, 0.5) / 1e6,
                "p99_ms": _quantile(ordered, 0.99) / 1e6,
                "kde": _kde(sampled),
                "drift": _drift(temporal),
            }
        )
    return result
