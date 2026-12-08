"""ARGUS-style windowed kernel summaries (reference implementation).

ARGUS (§5.2) compresses every (kernel, stream, rank) group within a time window
into a few clusters, each kept as a triple (count, p50, p99). Same-named kernels
are multimodal (different shapes, positions, communication groups), so one
global p50/p99 would hide degradations; clustering on log duration separates the
modes first. Distributions are later compared through log-normal mixtures
rebuilt from the triples and the Wasserstein-1 distance (§6.2).

This module is the pure-Python reference. The native collector implements the
same clustering online (``trainxray_cluster_durations`` in collector.cpp); tests
check that both produce identical clusters on identical input.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from collections import defaultdict
from statistics import NormalDist
from typing import Any, Iterable

MAX_SAMPLES = 256
GRID = 64
MIN_BANDWIDTH = 0.05  # natural-log units
MIN_SIDE_COUNT = 5
MIN_SIDE_FRACTION = 0.03
VALLEY_SPACING_BANDWIDTHS = 2.0
Z99 = 2.326347874040841
_NORMAL = NormalDist()


def _quantile(ordered: list[float], fraction: float) -> float:
    position = (len(ordered) - 1) * fraction
    left = math.floor(position)
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def _triple(values: list[float]) -> dict[str, float]:
    return {
        "count": len(values),
        "p50_ns": _quantile(values, 0.5),
        "p99_ns": _quantile(values, 0.99),
    }


def cluster_durations(durations_ns: Iterable[float]) -> list[dict[str, float]]:
    """Split durations into modes at KDE valleys; return (count, p50, p99) per mode.

    Linear after sorting: the density uses at most MAX_SAMPLES deterministic
    quantile points on a GRID-point grid. A valley becomes a boundary only if
    both sides keep at least max(5, 3% of n) observations and it lies at least
    two bandwidths from the previous boundary.
    """
    # Durations are floored at 1 ns; quantiles are taken on nanoseconds, the
    # density on natural-log nanoseconds.
    values = sorted(max(float(value), 1.0) for value in durations_ns)
    logs = [math.log(value) for value in values]
    n = len(values)
    if n == 0:
        return []
    min_side = max(MIN_SIDE_COUNT, math.ceil(MIN_SIDE_FRACTION * n))
    if n < 2 * min_side or values[0] == values[-1]:
        return [_triple(values)]
    if n <= MAX_SAMPLES:
        sample = logs
    else:
        sample = [_quantile(logs, i / (MAX_SAMPLES - 1)) for i in range(MAX_SAMPLES)]
    m = len(sample)
    mean = math.fsum(sample) / m
    std = math.sqrt(math.fsum((x - mean) ** 2 for x in sample) / (m - 1))
    bandwidth = max(MIN_BANDWIDTH, 1.06 * std * m**-0.2)
    low, high = sample[0] - 3 * bandwidth, sample[-1] + 3 * bandwidth
    step = (high - low) / (GRID - 1)
    grid = [low + step * i for i in range(GRID)]
    density = [
        math.fsum(math.exp(-0.5 * ((point - x) / bandwidth) ** 2) for x in sample)
        for point in grid
    ]
    boundaries: list[float] = []
    previous_cut = 0
    for i in range(1, GRID - 1):
        if not (density[i] < density[i - 1] and density[i] <= density[i + 1]):
            continue
        cut = bisect_left(logs, grid[i])
        if cut - previous_cut < min_side or n - cut < min_side:
            continue
        if (
            boundaries
            and grid[i] - boundaries[-1] < VALLEY_SPACING_BANDWIDTHS * bandwidth
        ):
            continue
        boundaries.append(grid[i])
        previous_cut = cut
    clusters = []
    start = 0
    for boundary in boundaries:
        cut = bisect_left(logs, boundary)
        clusters.append(_triple(values[start:cut]))
        start = cut
    clusters.append(_triple(values[start:]))
    return clusters


def _components(clusters: list[dict[str, float]]) -> list[tuple[float, float, float]]:
    total = sum(c["count"] for c in clusters) or 1
    components = []
    for c in clusters:
        mu = math.log(max(c["p50_ns"], 1.0))
        sigma = max(1e-3, (math.log(max(c["p99_ns"], 1.0)) - mu) / Z99)
        components.append((c["count"] / total, mu, sigma))
    return components


def mixture_cdf(clusters: list[dict[str, float]], duration_ns: float) -> float:
    """CDF of the log-normal mixture rebuilt from (count, p50, p99) triples."""
    if duration_ns <= 0:
        return 0.0
    x = math.log(duration_ns)
    return math.fsum(
        w * _NORMAL.cdf((x - mu) / sigma) for w, mu, sigma in _components(clusters)
    )


def wasserstein1(a: list[dict[str, float]], b: list[dict[str, float]]) -> float:
    """W1 in nanoseconds between two rebuilt mixtures: integral of |F_a - F_b| dx."""
    if not a or not b:
        return float("nan")
    parts = _components(a) + _components(b)
    low = min(mu - 6 * sigma for _, mu, sigma in parts)
    high = max(mu + 6 * sigma for _, mu, sigma in parts)
    points = 512
    xs = [math.exp(low + (high - low) * i / (points - 1)) for i in range(points)]
    gaps = [abs(mixture_cdf(a, x) - mixture_cdf(b, x)) for x in xs]
    return math.fsum(
        (xs[i + 1] - xs[i]) * (gaps[i] + gaps[i + 1]) / 2 for i in range(points - 1)
    )


def _typical_ns(clusters: list[dict[str, float]]) -> float:
    """Count-weighted mean of cluster medians: a stable scale for mixtures."""
    total = sum(c["count"] for c in clusters)
    if not total:
        return 0.0
    return math.fsum(c["count"] * c["p50_ns"] for c in clusters) / total


def summarize_windows(
    groups: dict[tuple, dict[int, list[dict[str, float]]]],
    *,
    origin_ns: int,
    window_ns: int,
    min_relative_w1: float = 0.05,
    min_count: int = 20,
    exclude_edges: bool = True,
) -> dict[str, Any]:
    """Anomaly detection over per-window cluster summaries.

    ``groups`` maps (pid, device, stream, name) -> {window index: clusters}. The
    group's pooled distribution is the mixture of all its window clusters, so the
    same function serves offline exports and the online collector's summaries.
    A window is anomalous when its relative W1 to the pooled mixture exceeds both
    the group's Tukey fence (Q3 + 1.5 IQR over its windows) and min_relative_w1.
    Only slowdowns count (fail-slow): the window's typical duration must exceed
    the pooled one. Group-windows with fewer than ``min_count`` kernels are not
    scored, and with ``exclude_edges`` the first window (warm-up) and the last
    (partial) are summarized but never flagged. Flagged windows are ranked by
    excess GPU time: sum over flagged groups of count x (typical - pooled).
    This is a single-rank temporal check, not the ARGUS cross-rank detector.
    """
    all_indexes = {index for per_window in groups.values() for index in per_window}
    edges = (
        {min(all_indexes), max(all_indexes)}
        if exclude_edges and len(all_indexes) > 2
        else set()
    )
    windows: dict[int, list[dict[str, Any]]] = defaultdict(list)
    anomalies = []
    records = 0
    for key, per_window in groups.items():
        pid, device, stream, name = key
        pooled = [c for clusters in per_window.values() for c in clusters]
        pooled_typical = _typical_ns(pooled)
        scale = max(pooled_typical, 1.0)
        scores = {}
        for index, clusters in sorted(per_window.items()):
            records += len(clusters)
            score = wasserstein1(clusters, pooled) / scale
            if index not in edges and sum(c["count"] for c in clusters) >= min_count:
                scores[index] = score
            windows[index].append(
                {
                    "pid": pid,
                    "device": device,
                    "stream": stream,
                    "name": name,
                    "clusters": clusters,
                    "relative_w1_to_pooled": score,
                }
            )
        if len(scores) < 3:
            continue
        ordered = sorted(scores.values())
        q1, q3 = _quantile(ordered, 0.25), _quantile(ordered, 0.75)
        fence = max(q3 + 1.5 * (q3 - q1), min_relative_w1)
        for index, score in scores.items():
            typical = _typical_ns(per_window[index])
            if score > fence and typical > pooled_typical:
                count = sum(c["count"] for c in per_window[index])
                anomalies.append(
                    {
                        "window": index,
                        "start_ns": origin_ns + index * window_ns,
                        "pid": pid,
                        "device": device,
                        "stream": stream,
                        "name": name,
                        "relative_w1": score,
                        "fence": fence,
                        "window_typical_ns": typical,
                        "pooled_typical_ns": pooled_typical,
                        "count": count,
                        "excess_gpu_ns": count * (typical - pooled_typical),
                    }
                )
    anomalies.sort(key=lambda a: a["excess_gpu_ns"], reverse=True)
    ranking: dict[int, dict[str, Any]] = {}
    for anomaly in anomalies:
        row = ranking.setdefault(
            anomaly["window"],
            {
                "window": anomaly["window"],
                "start_ns": anomaly["start_ns"],
                "excess_gpu_ns": 0.0,
                "kernel_groups": 0,
            },
        )
        row["excess_gpu_ns"] += anomaly["excess_gpu_ns"]
        row["kernel_groups"] += 1
    window_ranking = sorted(
        ranking.values(), key=lambda r: r["excess_gpu_ns"], reverse=True
    )
    window_rows = [
        {"window": index, "start_ns": origin_ns + index * window_ns, "groups": rows}
        for index, rows in sorted(windows.items())
    ]
    return {
        "present": bool(window_rows),
        "window_ns": window_ns,
        "window_count": len(window_rows),
        "group_count": len(groups),
        "kernel_events": sum(
            c["count"] for g in groups.values() for cl in g.values() for c in cl
        ),
        "cluster_records": records,
        "summary_bytes": len(json.dumps(window_rows, separators=(",", ":"))),
        "multimodal_groups": sum(
            1 for rows in windows.values() for row in rows if len(row["clusters"]) > 1
        ),
        "windows": window_rows,
        "edge_windows_excluded": sorted(edges),
        "window_ranking": window_ranking,
        "anomalies": anomalies[:50],
        "method": "ARGUS-style log-KDE valley clustering per window; W1 on rebuilt log-normal mixtures",
        "scope": "single-rank temporal comparison within each pid/device/stream/kernel group",
    }


def kernel_windows(
    events: Iterable[dict[str, Any]],
    *,
    window_ns: int | None = None,
    target_windows: int = 8,
    min_window_ns: int = 100_000_000,
    min_relative_w1: float = 0.05,
) -> dict[str, Any]:
    """Offline: window raw kernel events, cluster each window, then detect.

    ``window_ns=None`` picks span / target_windows (at least min_window_ns),
    which suits finite captures; the online collector uses a fixed window.
    """
    kernels = [
        (
            e["start_ns"],
            e["end_ns"] - e["start_ns"],
            (e["pid"], e["device"], e["stream"], e["name"]),
        )
        for e in events
        if e.get("kind") == "kernel"
    ]
    if not kernels:
        return {"present": False, "windows": [], "anomalies": []}
    origin = min(start for start, _, _ in kernels)
    span = max(start for start, _, _ in kernels) - origin + 1
    if window_ns is None:
        window_ns = max(min_window_ns, math.ceil(span / target_windows))
    raw: dict[tuple, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for start, duration, key in kernels:
        raw[key][(start - origin) // window_ns].append(duration)
    groups = {
        key: {
            index: cluster_durations(durations)
            for index, durations in by_window.items()
        }
        for key, by_window in raw.items()
    }
    return summarize_windows(
        groups, origin_ns=origin, window_ns=window_ns, min_relative_w1=min_relative_w1
    )


def read_native_windows(paths: Iterable, issues: list[str]) -> dict[str, Any]:
    """Online: load collector windows-PID.jsonl summaries and run detection."""
    groups: dict[tuple, dict[int, list[dict[str, float]]]] = defaultdict(dict)
    origin = None
    window_ns = None
    late = 0
    for path in paths:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as exc:
            issues.append(f"{path.name}: cannot read: {exc}")
            continue
        for number, line in enumerate(lines, 1):
            try:
                row = json.loads(line)
                if row.get("kind") == "window_meta":
                    origin = (
                        row["origin_ns"]
                        if origin is None
                        else min(origin, row["origin_ns"])
                    )
                    window_ns = row["window_ns"]
                    late += int(row.get("late_events", 0))
                    continue
                key = (row["pid"], row["device"], row["stream"], row["name"])
                groups[key][int(row["window"])] = [
                    {"count": c[0], "p50_ns": float(c[1]), "p99_ns": float(c[2])}
                    for c in row["clusters"]
                ]
            except (ValueError, KeyError, TypeError, IndexError):
                issues.append(f"{path.name}: invalid window record at line {number}")
    if not groups or window_ns is None:
        return {"present": False, "windows": [], "anomalies": []}
    summary = summarize_windows(groups, origin_ns=origin or 0, window_ns=window_ns)
    summary["late_events"] = late
    summary["source"] = "native online collector"
    return summary


def compression_ratio(raw_event_bytes: int, summary: dict[str, Any]) -> float | None:
    if not summary.get("summary_bytes"):
        return None
    return raw_event_bytes / summary["summary_bytes"]


__all__ = [
    "cluster_durations",
    "read_native_windows",
    "summarize_windows",
    "compression_ratio",
    "kernel_windows",
    "mixture_cdf",
    "wasserstein1",
]
