"""Multi-rank diagnosis engine (RFC P3, after ARGUS section 6 / Table 2).

Input: per-rank step records (host phase spans and, when GPU markers exist,
GPU step boundaries) plus per-rank kernel activity. Four levels:

* L1, iteration timing per rank: steps above a rolling median are grouped into
  episodes. An episode is *transient* when short and the series returns to its
  baseline, *persistent* when a change point splits the series into
  significantly different levels.
* L2, parallel-group routing per episode: synchronous data parallel couples
  step time across ranks, so step time alone cannot find the culprit. Each
  rank's excess is split by cause:
    - GPU compute busy time (non-collective kernels inside GPU step bounds);
    - collective kernel time (NCCL kernels: waiting ranks spin in them);
    - host input time (the ``data`` phase, before any collective).
  A rank whose compute or input excess is an outlier among ranks (robust
  z-score) is the culprit; ranks with step excess but no local excess are
  waiting on it. Excess on every rank with no local cause means the
  collective or a shared resource is slow. The CV of compute time across
  ranks classifies the group as balanced (<0.02), mild (<0.05) or severe.
* L3, cross-rank kernels: for kernels every rank runs, the episode's duration
  mixtures are compared across ranks (W1, IQR fence over ranks); kernels
  that only some ranks run with significant time are listed separately
  (an injected or rank-specific workload).
* L4, bubbles: per rank GPU idle fraction inside steps, the fraction of
  collective time overlapped with compute, and per step the critical-rank
  estimate (the rank with the most compute: a proxy for a wait-for
  critical path, which needs collective-level events, RFC P3.3).
"""

from __future__ import annotations

import html
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from trainxray.windows import _quantile, _typical_ns, cluster_durations, wasserstein1

LOCAL_PHASES = ("data",)  # host phases that precede every collective in a step
COMM_MARKERS = ("nccl", "ncclDevKernel", "ncclKernel")
SPIKE_RATIO = 1.25
MIN_EPISODE_EXCESS_MS = 1.0


def is_collective(name: str) -> bool:
    lowered = name.lower()
    return "nccl" in lowered or "all_reduce" in lowered or "allreduce" in lowered


def _union_ms(intervals: list[tuple[int, int]]) -> float:
    total, end = 0, None
    start = 0
    for s, e in sorted(intervals):
        if end is None or s > end:
            if end is not None:
                total += end - start
            start, end = s, e
        else:
            end = max(end, e)
    if end is not None:
        total += end - start
    return total / 1e6


def _overlap_ms(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> float:
    def merged(intervals):
        out: list[list[int]] = []
        for s, e in sorted(intervals):
            if out and s <= out[-1][1]:
                out[-1][1] = max(out[-1][1], e)
            else:
                out.append([s, e])
        return out

    x, y, i, j, total = merged(a), merged(b), 0, 0, 0
    while i < len(x) and j < len(y):
        lo, hi = max(x[i][0], y[j][0]), min(x[i][1], y[j][1])
        if hi > lo:
            total += hi - lo
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return total / 1e6


def _robust_z(values: dict[Any, float]) -> dict[Any, float]:
    data = list(values.values())
    med = statistics.median(data)
    mad = statistics.median(abs(v - med) for v in data)
    scale = max(1.4826 * mad, 0.05 * abs(med), 1e-9)
    return {k: (v - med) / scale for k, v in values.items()}


# -- input normalization ------------------------------------------------------


def rank_identities(capture_dir: Path) -> dict[int, dict[str, Any]]:
    from trainxray.parallel import read_coordinates

    parallel = read_coordinates(capture_dir)
    ranks: dict[int, dict[str, Any]] = {}
    for path in sorted(capture_dir.glob("status-*.json")):
        try:
            status = json.loads(path.read_text())
        except (ValueError, OSError):
            continue
        pid = int(status.get("pid") or path.stem.split("-", 1)[1])
        identity = status.get("identity") or {}
        rank_text = str(identity.get("rank") or "")
        ranks[pid] = {
            "coords": parallel.get(pid, {}),
            "pid": pid,
            "host": identity.get("host") or "",
            "rank": int(rank_text) if rank_text.isdigit() else None,
            "local_rank": identity.get("local_rank") or "",
            "world_size": identity.get("world_size") or "",
        }
    return ranks


def steps_from_intervals(
    intervals: list[dict[str, Any]],
) -> dict[int, dict[int, dict[str, Any]]]:
    """Per pid, per step: host duration, host phases, GPU bounds (when marked)."""
    steps: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
    for item in intervals:
        if item.get("incomplete"):
            continue
        row = steps[item["pid"]].setdefault(
            item["step"], {"phases": {}, "gpu_phases": {}}
        )
        gpu = item.get("timing") == "GPU stream boundaries"
        if item["kind"] == "step":
            if gpu:
                row["gpu_start_ns"], row["gpu_end_ns"] = (
                    item["start_ns"],
                    item["end_ns"],
                )
            else:
                row["host_ms"] = item["duration_ms"]
                row["host_start_ns"] = item["start_ns"]
        elif item["kind"] == "phase":
            target = row["gpu_phases"] if gpu else row["phases"]
            target[item["name"]] = target.get(item["name"], 0.0) + item["duration_ms"]
    return {
        pid: {s: r for s, r in rows.items() if "host_ms" in r}
        for pid, rows in steps.items()
    }


def steps_from_flight(capture_dir: Path) -> dict[int, dict[int, dict[str, Any]]]:
    steps: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
    for path in sorted(capture_dir.glob("steps-*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            steps[record["pid"]][record["step"]] = {
                "host_ms": record["duration_ms"],
                "phases": record.get("phases") or {},
                "gpu_phases": {},
            }
    return steps


def attach_gpu_usage(
    steps: dict[int, dict[int, dict[str, Any]]],
    kernels: dict[int, list[tuple[int, int, str]]],
) -> None:
    """Add compute/collective busy ms and their overlap inside GPU step bounds."""
    for pid, rows in steps.items():
        events = sorted(kernels.get(pid, []))
        if not events:
            continue
        starts = [e[0] for e in events]
        import bisect

        ordered = sorted(rows.items())
        for position, (_, row) in enumerate(ordered):
            if "gpu_start_ns" not in row:
                continue
            lo, hi = row["gpu_start_ns"], row["gpu_end_ns"]
            # Markers sit on the current stream; side-stream work (NCCL,
            # copies) may run past the step's end marker. Extend to the next
            # step's start marker so every stream's work counts once.
            following = (
                ordered[position + 1][1] if position + 1 < len(ordered) else None
            )
            if following is not None and following.get("gpu_start_ns", 0) > hi:
                hi = following["gpu_start_ns"]
            compute: list[tuple[int, int]] = []
            comm: list[tuple[int, int]] = []
            index = max(0, bisect.bisect_left(starts, lo) - 64)
            while index < len(events) and events[index][0] < hi:
                start, end, name = events[index]
                index += 1
                if end <= lo:
                    continue
                span = (max(start, lo), min(end, hi))
                (comm if is_collective(name) else compute).append(span)
            row["gpu_ms"] = (hi - lo) / 1e6
            row["compute_ms"] = _union_ms(compute)
            row["comm_ms"] = _union_ms(comm)
            row["overlap_ms"] = _overlap_ms(compute, comm)


# -- levels ---------------------------------------------------------------------


def _rolling_baseline(series: list[float], index: int, width: int = 16) -> float | None:
    window = series[max(0, index - width) : index]
    return statistics.median(window) if len(window) >= 4 else None


def change_point(series: list[float], min_segment: int = 8) -> dict[str, Any] | None:
    """Best single mean shift (least squares); returned when large and significant."""
    n = len(series)
    if n < 2 * min_segment:
        return None
    prefix = [0.0]
    for value in series:
        prefix.append(prefix[-1] + value)
    total = prefix[-1]
    best, best_split = 0.0, None
    for split in range(min_segment, n - min_segment + 1):
        left, right = prefix[split] / split, (total - prefix[split]) / (n - split)
        gain = split * (n - split) / n * (left - right) ** 2
        if gain > best:
            best, best_split = gain, split
    if best_split is None:
        return None
    left, right = series[:best_split], series[best_split:]
    ml, mr = statistics.fmean(left), statistics.fmean(right)
    pooled = (
        statistics.pvariance(left) * len(left)
        + statistics.pvariance(right) * len(right)
    ) / n
    se = (pooled * (1 / len(left) + 1 / len(right))) ** 0.5
    t = abs(mr - ml) / se if se > 0 else float("inf")
    shift = (mr - ml) / ml if ml else 0.0
    if abs(shift) < 0.10 or t < 6.0:
        return None
    return {
        "step_index": best_split,
        "before_ms": ml,
        "after_ms": mr,
        "relative_shift": shift,
        "t": t,
    }


def level1(
    per_rank: dict[int, list[tuple[int, float]]], skip: int = 2
) -> dict[str, Any]:
    """Episodes of slow steps, merged across ranks (synchronous ranks share them)."""
    flagged: dict[int, set[int]] = defaultdict(set)
    shifts = {}
    for rank, series in per_rank.items():
        series = series[skip:]
        values = [v for _, v in series]
        for index, (step, value) in enumerate(series):
            baseline = _rolling_baseline(values, index)
            if (
                baseline
                and value > SPIKE_RATIO * baseline
                and value - baseline > MIN_EPISODE_EXCESS_MS
            ):
                flagged[step].add(rank)
        shift = change_point(values)
        if shift:
            shift["step"] = series[shift.pop("step_index")][0]
            shifts[rank] = shift
    episodes: list[dict[str, Any]] = []
    for step in sorted(flagged):
        if episodes and step - episodes[-1]["last_step"] <= 2:
            episodes[-1]["last_step"] = step
            episodes[-1]["steps"].append(step)
            episodes[-1]["ranks"] |= flagged[step]
        else:
            episodes.append(
                {
                    "first_step": step,
                    "last_step": step,
                    "steps": [step],
                    "ranks": set(flagged[step]),
                }
            )
    for episode in episodes:
        episode["kind"] = "transient"
    rising = [shift["step"] for shift in shifts.values() if shift["relative_shift"] > 0]
    if rising:
        # A level shift: the rolling baseline adapts after it, so spike flags
        # stop. The episode is the whole tail from the shift on.
        start = min(rising)
        tail = sorted(
            {
                step
                for series in per_rank.values()
                for step, _ in series
                if step >= start
            }
        )
        absorbed = [e for e in episodes if e["last_step"] >= start - 2]
        ranks = {r for r, shift in shifts.items() if shift["relative_shift"] > 0}
        for episode in absorbed:
            ranks |= set(episode["ranks"])
        episodes = [e for e in episodes if e["last_step"] < start - 2]
        episodes.append(
            {
                "first_step": start,
                "last_step": tail[-1],
                "steps": tail,
                "ranks": ranks,
                "kind": "persistent",
            }
        )
    for episode in episodes:
        episode["ranks"] = sorted(episode["ranks"])
        episode["length"] = len(episode["steps"])
    return {"episodes": episodes, "change_points": shifts, "spike_ratio": SPIKE_RATIO}


def level2(
    steps: dict[int, dict[int, dict[str, Any]]], episode: dict[str, Any], skip: int = 2
) -> dict[str, Any]:
    in_episode = set(episode["steps"])
    margin = set(range(episode["first_step"] - 2, episode["last_step"] + 3))
    excess: dict[int, dict[str, float]] = {}
    for rank, rows in steps.items():
        base = [r for s, r in rows.items() if s >= skip and s not in margin]
        hot = [r for s, r in rows.items() if s in in_episode]
        if len(base) < 4 or not hot:
            continue

        def delta(field, base=base, hot=hot):
            b = [r[field] for r in base if field in r]
            h = [r[field] for r in hot if field in r]
            return statistics.median(h) - statistics.median(b) if b and h else 0.0

        def phase_delta(names, base=base, hot=hot):
            b = [sum(r["phases"].get(n, 0.0) for n in names) for r in base]
            h = [sum(r["phases"].get(n, 0.0) for n in names) for r in hot]
            return statistics.median(h) - statistics.median(b)

        excess[rank] = {
            "step_ms": delta("host_ms"),
            "compute_ms": delta("compute_ms"),
            "comm_ms": delta("comm_ms"),
            "input_ms": phase_delta(LOCAL_PHASES),
            "has_gpu": any("compute_ms" in r for r in hot),
        }
    if len(excess) < 2:
        return {"verdict": "insufficient_ranks", "ranks": excess}
    step_excess = statistics.median(e["step_ms"] for e in excess.values())
    threshold = max(0.2 * step_excess, MIN_EPISODE_EXCESS_MS)
    culprits = []
    for cause, field in (("compute", "compute_ms"), ("input", "input_ms")):
        values = {r: e[field] for r, e in excess.items()}
        z = _robust_z(values)
        for rank, value in values.items():
            if value >= threshold and z[rank] >= 3.0:
                culprits.append(
                    {"rank": rank, "cause": cause, "excess_ms": value, "z": z[rank]}
                )
    culprits.sort(key=lambda c: c["excess_ms"], reverse=True)
    culprit_ranks = {c["rank"] for c in culprits}
    waiting = sorted(
        r
        for r, e in excess.items()
        if r not in culprit_ranks and e["step_ms"] >= threshold
    )
    compute_hot = [
        statistics.median(
            [
                r["compute_ms"]
                for s, r in steps[rank].items()
                if s in in_episode and "compute_ms" in r
            ]
            or [0.0]
        )
        for rank in excess
    ]
    mean = statistics.fmean(compute_hot) if compute_hot else 0.0
    cv = statistics.pstdev(compute_hot) / mean if mean > 0 else None
    balance = (
        None
        if cv is None
        else ("balanced" if cv < 0.02 else "mild" if cv < 0.05 else "severe")
    )
    if culprits:
        verdict = (
            f"rank {culprits[0]['rank']} {culprits[0]['cause']} slow; others wait on it"
        )
    elif all(e["step_ms"] >= threshold for e in excess.values()):
        comm = statistics.median(e["comm_ms"] for e in excess.values())
        if not any(e["has_gpu"] for e in excess.values()):
            verdict = (
                "synchronized slowdown on all ranks, no rank-local input cause "
                "(no GPU step bounds: collective vs shared resource not separable)"
            )
        elif comm >= threshold:
            verdict = "collective slow on all ranks (no rank-local cause)"
        else:
            verdict = "synchronized slowdown with no rank-local cause (communication or shared resource)"
    else:
        verdict = "unattributed"
    return {
        "verdict": verdict,
        "culprits": culprits,
        "waiting_ranks": waiting,
        "compute_cv": cv,
        "compute_balance": balance,
        "threshold_ms": threshold,
        "ranks": excess,
    }


def level3(
    kernels: dict[int, list[tuple[int, int, str]]],
    span: tuple[int, int] | None,
    min_share: float = 0.01,
    min_excess_ms: float = 1.0,
) -> dict[str, Any]:
    """Cross-rank kernel comparison inside ``span`` (all time when None)."""
    durations: dict[str, dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    rank_total: dict[int, float] = defaultdict(float)
    for rank, events in kernels.items():
        for start, end, name in events:
            if span and (end <= span[0] or start >= span[1]):
                continue
            durations[name][rank].append(float(end - start))
            rank_total[rank] += end - start
    ranks = sorted(kernels)
    unique = []
    outliers = []
    for name, per_rank in durations.items():
        present = sorted(per_rank)
        if len(present) < len(ranks):
            for rank in present:
                share = sum(per_rank[rank]) / max(rank_total[rank], 1.0)
                if share >= min_share:
                    unique.append(
                        {
                            "kernel": name,
                            "rank": rank,
                            "ranks_running_it": present,
                            "count": len(per_rank[rank]),
                            "gpu_ms": sum(per_rank[rank]) / 1e6,
                            "share": share,
                        }
                    )
            continue
        if len(ranks) < 3:
            continue
        mixtures = {r: cluster_durations(per_rank[r]) for r in ranks}
        scores = {}
        for rank in ranks:
            scale = max(_typical_ns(mixtures[rank]), 1.0)
            others = [
                wasserstein1(mixtures[rank], mixtures[o]) / scale
                for o in ranks
                if o != rank
            ]
            scores[rank] = statistics.median(others)
        ordered = sorted(scores.values())
        q1, q3 = _quantile(ordered, 0.25), _quantile(ordered, 0.75)
        fence = max(q3 + 1.5 * (q3 - q1), 0.05)
        typical = {r: _typical_ns(mixtures[r]) for r in ranks}
        median_typical = statistics.median(typical.values())
        for rank, score in scores.items():
            excess_ms = len(per_rank[rank]) * (typical[rank] - median_typical) / 1e6
            if (
                score > fence
                and typical[rank] > median_typical
                and excess_ms >= min_excess_ms
            ):
                outliers.append(
                    {
                        "kernel": name,
                        "rank": rank,
                        "relative_w1": score,
                        "fence": fence,
                        "typical_ns": typical[rank],
                        "peer_typical_ns": median_typical,
                        "excess_gpu_ms": excess_ms,
                    }
                )
    unique.sort(key=lambda u: u["gpu_ms"], reverse=True)
    outliers.sort(key=lambda o: o["excess_gpu_ms"], reverse=True)
    return {"rank_specific_kernels": unique[:20], "outlier_kernels": outliers[:20]}


def level4(
    steps: dict[int, dict[int, dict[str, Any]]], skip: int = 2
) -> dict[str, Any]:
    per_rank = {}
    critical: dict[int, int] = defaultdict(int)
    by_step: dict[int, dict[int, float]] = defaultdict(dict)
    for rank, rows in steps.items():
        usable = [
            r
            for s, r in rows.items()
            if s >= skip and "gpu_ms" in r and r["gpu_ms"] > 0
        ]
        if not usable:
            continue
        gpu = sum(r["gpu_ms"] for r in usable)
        busy = sum(r["compute_ms"] + r["comm_ms"] - r["overlap_ms"] for r in usable)
        comm = sum(r["comm_ms"] for r in usable)
        per_rank[rank] = {
            "steps": len(usable),
            "bubble_fraction": max(0.0, 1 - busy / gpu),
            "comm_overlap_fraction": (sum(r["overlap_ms"] for r in usable) / comm)
            if comm > 0
            else None,
            "compute_ms_per_step": statistics.median(r["compute_ms"] for r in usable),
        }
        for s, r in rows.items():
            if s >= skip and "compute_ms" in r:
                by_step[s][rank] = r["compute_ms"]
    for values in by_step.values():
        if len(values) > 1:
            critical[max(values, key=values.get)] += 1
    return {
        "ranks": per_rank,
        "critical_rank_steps": dict(critical),
        "method": "critical rank = most GPU compute in the step (proxy; collective-level "
        "wait-for reconstruction needs the NCCL profiler plugin)",
    }


# -- entry points ---------------------------------------------------------------


def diagnose(
    steps_by_pid: dict[int, dict[int, dict[str, Any]]],
    kernels_by_pid: dict[int, list[tuple[int, int, str]]],
    identities: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    def rank_of(pid: int) -> int:
        rank = identities.get(pid, {}).get("rank")
        return rank if rank is not None else pid

    steps = {rank_of(pid): rows for pid, rows in steps_by_pid.items() if rows}
    kernels = {
        rank_of(pid): events
        for pid, events in kernels_by_pid.items()
        if pid in steps_by_pid
    }
    if len(steps) < 2:
        return {"present": False, "reason": "fewer than two ranks with step records"}
    attach_gpu_usage(steps, kernels)
    series = {
        rank: sorted((s, r["host_ms"]) for s, r in rows.items())
        for rank, rows in steps.items()
    }
    l1 = level1(series)
    results = []
    for episode in l1["episodes"]:
        l2 = level2(steps, episode)
        bounds = [
            (r["gpu_start_ns"], r["gpu_end_ns"])
            for rows in steps.values()
            for s, r in rows.items()
            if s in set(episode["steps"]) and "gpu_start_ns" in r
        ]
        span = (
            (min(b[0] for b in bounds), max(b[1] for b in bounds)) if bounds else None
        )
        l3 = (
            level3(kernels, span)
            if span
            else {"rank_specific_kernels": [], "outlier_kernels": []}
        )
        results.append(
            {**episode, "l2": l2, "l3": l3, "span_ns": list(span) if span else None}
        )
    medians = {
        rank: statistics.median(v for _, v in s[2:]) if len(s) > 2 else None
        for rank, s in series.items()
    }
    return {
        "present": True,
        "ranks": sorted(steps),
        "identities": {
            rank_of(pid): ident
            for pid, ident in identities.items()
            if pid in steps_by_pid
        },
        "median_step_ms": medians,
        "l1": {k: v for k, v in l1.items() if k != "episodes"},
        "episodes": results,
        "l3_whole_run": level3(kernels, None),
        "l4": level4(steps),
        "heatmap": {
            str(rank): {str(s): r["host_ms"] for s, r in sorted(rows.items())}
            for rank, rows in steps.items()
        },
    }


def diagnose_capture(
    capture_dir: Path,
    intervals: list[dict[str, Any]] | None = None,
    events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    identities = rank_identities(capture_dir)
    steps = (
        steps_from_intervals(intervals) if intervals else steps_from_flight(capture_dir)
    )
    kernels: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    for event in events or []:
        if event.get("kind") == "kernel":
            kernels[event["pid"]].append(
                (event["start_ns"], event["end_ns"], event["name"])
            )
    result = diagnose(steps, kernels, identities)
    _attach_nccl(result, [capture_dir])
    return result


def _attach_nccl(result: dict[str, Any], directories: list[Path]) -> None:
    """Cross-rank collective arrival from the NCCL profiler plugin, when loaded."""
    from trainxray.nccl import arrival_skew, read_nccl

    ops = [
        row
        for directory in directories
        for rows in read_nccl(directory).values()
        for row in rows
        if row.get("kind") == "nccl"
    ]
    if ops:
        result["nccl_arrival"] = arrival_skew(ops)


def render_text(result: dict[str, Any]) -> str:
    if not result.get("present"):
        return f"distributed: {result.get('reason', 'not present')}"
    lines = [
        f"ranks {result['ranks']}  median step ms "
        + ", ".join(f"r{r}={m:.2f}" for r, m in result["median_step_ms"].items() if m)
    ]
    arrival = result.get("nccl_arrival") or {}
    if arrival.get("instances"):
        laggard = arrival.get("laggard_rank")
        lines.append(
            f"  NCCL arrival over {arrival['instances']} collectives: median skew "
            f"{arrival['median_skew_ms']:.2f} ms, p95 {arrival['p95_skew_ms']:.2f} ms"
            + (
                f"; rank {laggard} arrives last most often (everyone waits on it)"
                if laggard is not None
                else ""
            )
        )
    for rank, shift in result["l1"]["change_points"].items():
        lines.append(
            f"  L1 rank {rank}: level shift at step {shift['step']} "
            f"{shift['before_ms']:.2f} -> {shift['after_ms']:.2f} ms"
        )
    for ep in result["episodes"]:
        lines.append(
            f"episode steps {ep['first_step']}-{ep['last_step']} ({ep['kind']}, ranks {ep['ranks']})"
        )
        lines.append(
            f"  L2 {ep['l2']['verdict']}; compute balance {ep['l2'].get('compute_balance')}"
        )
        for c in ep["l2"].get("culprits", [])[:3]:
            coords = (result.get("identities", {}).get(c["rank"]) or {}).get(
                "coords"
            ) or {}
            where = (
                (" (" + ", ".join(f"{k}={v}" for k, v in coords.items()) + ")")
                if coords
                else ""
            )
            lines.append(
                f"     culprit rank {c['rank']}{where}: {c['cause']} "
                f"+{c['excess_ms']:.1f} ms/step (z={c['z']:.1f})"
            )
        if ep["l2"].get("waiting_ranks"):
            lines.append(f"     waiting ranks {ep['l2']['waiting_ranks']}")
        for u in ep["l3"]["rank_specific_kernels"][:2]:
            lines.append(
                f"  L3 only ranks {u['ranks_running_it']} ran {u['kernel'][:60]} ({u['gpu_ms']:.1f} ms)"
            )
        for o in ep["l3"]["outlier_kernels"][:2]:
            lines.append(
                f"  L3 rank {o['rank']} slower {o['kernel'][:60]} (+{o['excess_gpu_ms']:.2f} ms)"
            )
    for rank, row in result["l4"]["ranks"].items():
        overlap = row["comm_overlap_fraction"]
        lines.append(
            f"  L4 rank {rank}: GPU bubble {row['bubble_fraction']:.0%}"
            + (f", comm overlapped {overlap:.0%}" if overlap is not None else "")
        )
    return "\n".join(lines)


def write_heatmap_html(result: dict[str, Any], path: Path) -> None:
    """Rank x step heatmap of step time relative to each rank's median, plus findings."""
    heat = result["heatmap"]
    ranks = sorted(heat, key=int)
    steps = sorted({int(s) for row in heat.values() for s in row})
    cell, left, top = 10, 60, 24
    width, height = left + cell * len(steps) + 20, top + cell * len(ranks) + 30
    rects = []
    for y, rank in enumerate(ranks):
        median = statistics.median(heat[rank].values())
        for x, step in enumerate(steps):
            value = heat[rank].get(str(step))
            if value is None:
                continue
            ratio = min(max(value / median - 1, 0.0), 1.0) if median else 0.0
            color = f"rgb({int(235 - 20 * ratio)},{int(240 - 190 * ratio)},{int(245 - 200 * ratio)})"
            rects.append(
                f'<rect x="{left + x * cell}" y="{top + y * cell}" width="{cell - 1}" height="{cell - 1}" '
                f'fill="{color}"><title>rank {rank} step {step}: {value:.2f} ms</title></rect>'
            )
        rects.append(
            f'<text x="{left - 6}" y="{top + y * cell + 8}" text-anchor="end" font-size="9">rank {rank}</text>'
        )
    for x, step in enumerate(steps):
        if step % 10 == 0:
            rects.append(
                f'<text x="{left + x * cell}" y="{top - 6}" font-size="9">{step}</text>'
            )
    report = html.escape(render_text(result))
    path.write_text(
        "<!doctype html><meta charset=utf-8><title>trainxray distributed</title>"
        "<style>body{font:13px system-ui;margin:24px}pre{background:#f6f6f6;padding:12px}</style>"
        "<h2>Rank × step: step time above the rank's median</h2>"
        f'<svg width="{width}" height="{height}">{"".join(rects)}</svg>'
        f"<h2>Diagnosis</h2><pre>{report}</pre>"
    )


def diagnose_directories(directories: list[Path]) -> dict[str, Any]:
    """Merge captures from several hosts (one directory each) and diagnose them.

    Ranks come from each collector's torchrun identity; PIDs are made unique per
    directory. Clocks: CLOCK_REALTIME per host, so cross-host span alignment
    assumes NTP/PTP-synchronized hosts (L1/L2 use per-rank durations and do not
    depend on it; L3 episode spans do).
    """
    steps_all: dict[int, dict[int, dict[str, Any]]] = {}
    kernels_all: dict[int, list[tuple[int, int, str]]] = {}
    identities_all: dict[int, dict[str, Any]] = {}
    for index, directory in enumerate(directories):
        summary = json.loads((directory / "summary.json").read_text())
        flight = summary.get("mode") == "flight"
        intervals = (
            None if flight else (summary.get("layers") or {}).get("semantic_intervals")
        )
        identities = rank_identities(directory)
        steps = (
            steps_from_intervals(intervals)
            if intervals
            else steps_from_flight(directory)
        )
        kernels: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
        for path in sorted(directory.glob("events-*.jsonl")):
            with path.open() as handle:
                for line in handle:
                    if '"kind":"kernel"' not in line:
                        continue
                    event = json.loads(line)
                    kernels[event["pid"]].append(
                        (event["start_ns"], event["end_ns"], event["name"])
                    )
        offset = index << 32  # keep PIDs from different hosts apart
        for pid, rows in steps.items():
            steps_all[offset + pid] = rows
        for pid, events in kernels.items():
            kernels_all[offset + pid] = events
        for pid, identity in identities.items():
            identities_all[offset + pid] = {**identity, "capture_dir": str(directory)}
    result = diagnose(steps_all, kernels_all, identities_all)
    _attach_nccl(result, directories)
    return result
