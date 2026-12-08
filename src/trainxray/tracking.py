"""Publish lightweight CUPTI and benchmark profile summaries to Trackio or W&B."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

MetricsBackend = Literal["trackio", "wandb", "none"]
AlertLevel = Literal["info", "warn", "error"]
DEFAULT_METRICS_PROJECT = "trainxray"
TOP_TABLE_LIMIT = 50
BENCHMARK_TABLE_LIMIT = 30
_TRACKIO_BATCH_SIZE = 128
_OPERATOR_ROW_RE = re.compile(
    r"^\s*(.+?)\s{2,}([\d.]+%)\s+([\d.]+\S*)\s+([\d.]+%)\s+([\d.]+\S*)\s+.*?\s+(\d+)\s*(?:\[.*\])?\s*$"
)


class MetricTracker(ABC):
    run_id: str | None = None

    @abstractmethod
    def log(self, metrics: dict[str, Any], *, step: int, event: str) -> None:
        """Record metrics at an optimizer step."""

    def log_table(
        self,
        name: str,
        columns: list[str],
        rows: list[list[Any]],
        *,
        step: int,
        event: str,
    ) -> None:
        """Record a structured table at a given step."""
        raise NotImplementedError

    def alert(
        self,
        title: str,
        text: str,
        *,
        level: AlertLevel = "warn",
        step: int | None = None,
        alert_id: str | None = None,
    ) -> None:
        """Emit a structured diagnostic alert for this run."""
        raise NotImplementedError

    @abstractmethod
    def finish(self, stats: dict[str, Any], *, step: int, interrupted: bool) -> None:
        """Record final summary metrics and completion status."""

    @abstractmethod
    def close(self) -> None:
        """Flush and release the tracker, including after an exception."""


class _DisabledTracker(MetricTracker):
    def log(self, metrics: dict[str, Any], *, step: int, event: str) -> None:
        pass

    def log_table(
        self,
        name: str,
        columns: list[str],
        rows: list[list[Any]],
        *,
        step: int,
        event: str,
    ) -> None:
        pass

    def alert(
        self,
        title: str,
        text: str,
        *,
        level: AlertLevel = "warn",
        step: int | None = None,
        alert_id: str | None = None,
    ) -> None:
        pass

    def finish(self, stats: dict[str, Any], *, step: int, interrupted: bool) -> None:
        pass

    def close(self) -> None:
        pass


class TrackioTracker(MetricTracker):
    """Lightweight Trackio publisher for profiling captures and benchmarks."""

    def __init__(
        self,
        *,
        project: str,
        name: str,
        metadata: dict[str, Any],
        run_id: str,
        output: Path | None = None,
        group: str | None = None,
    ):
        from trackio.sqlite_storage import SQLiteStorage
        from trackio.utils import to_json_safe

        self.project = project
        SQLiteStorage.validate_project_name(self.project)
        self.name = name
        self.run_id = run_id
        self.metadata = to_json_safe(metadata)
        if group is not None and "_Group" not in self.metadata:
            self.metadata["_Group"] = group
        self.output = output
        self.records: list[dict[str, Any]] = []
        self.log_config = True

    def log(self, metrics: dict[str, Any], *, step: int, event: str) -> None:
        from trackio.fragments import metric_record

        self.records.append(
            metric_record(
                {
                    "project": self.project,
                    "run": self.name,
                    "run_id": self.run_id,
                    "step": step,
                    "metrics": {**metrics, "optimizer_step": step},
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "config": self.metadata if self.log_config else None,
                    "log_id": f"{self.run_id}:{event}:{step}",
                }
            )
        )
        self.log_config = False
        if len(self.records) >= _TRACKIO_BATCH_SIZE:
            self.flush()

    def log_table(
        self,
        name: str,
        columns: list[str],
        rows: list[list[Any]],
        *,
        step: int,
        event: str,
    ) -> None:
        from trackio.table import Table
        from trackio.utils import to_json_safe

        table = Table(columns=columns, data=rows)
        self.log(
            {name: to_json_safe(table._to_dict(self.project, self.name, step))},
            step=step,
            event=event,
        )

    def alert(
        self,
        title: str,
        text: str,
        *,
        level: AlertLevel = "warn",
        step: int | None = None,
        alert_id: str | None = None,
    ) -> None:
        from trackio.fragments import alert_record

        self.records.append(
            alert_record(
                {
                    "project": self.project,
                    "run": self.name,
                    "run_id": self.run_id,
                    "title": title,
                    "text": text,
                    "level": level,
                    "step": step,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "alert_id": f"{self.run_id}:{alert_id}" if alert_id else None,
                }
            )
        )
        if len(self.records) >= _TRACKIO_BATCH_SIZE:
            self.flush()

    def flush(self) -> None:
        from trackio.fragments import FragmentWriter, import_records

        if not self.records:
            return
        if self.output is None:
            import_records(self.records)
        else:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            with self.output.open("ab") as stream:
                stream.write(FragmentWriter.serialize_records(self.records))
        self.records.clear()

    def finish(self, stats: dict[str, Any], *, step: int, interrupted: bool) -> None:
        self.log(
            {**stats, "timing/finished": int(not interrupted)},
            step=step,
            event="summary",
        )
        self.flush()

    def close(self) -> None:
        self.flush()


class WandbTracker(MetricTracker):
    """Lightweight Weights & Biases publisher for profiling captures and benchmarks."""

    def __init__(
        self,
        *,
        project: str,
        entity: str | None,
        tags: tuple[str, ...],
        name: str,
        metadata: dict[str, Any],
        run_id: str | None,
        group: str | None = None,
    ):
        import wandb

        self.wandb: Any = wandb
        self.run = wandb.init(
            entity=entity,
            project=project,
            name=name,
            config=metadata,
            tags=list(tags),
            id=run_id,
            resume="allow" if run_id else None,
            group=group,
        )
        self.run_id = self.run.id
        self.closed = False
        wandb.define_metric("optimizer_step")
        wandb.define_metric("*", step_metric="optimizer_step")
        print(f"WANDB_RUN_URL={self.run.url}")

    def log(self, metrics: dict[str, Any], *, step: int, event: str) -> None:
        self.wandb.log({**metrics, "optimizer_step": step})

    def log_table(
        self,
        name: str,
        columns: list[str],
        rows: list[list[Any]],
        *,
        step: int,
        event: str,
    ) -> None:
        self.log(
            {name: self.wandb.Table(columns=columns, data=rows)},
            step=step,
            event=event,
        )

    def alert(
        self,
        title: str,
        text: str,
        *,
        level: AlertLevel = "warn",
        step: int | None = None,
        alert_id: str | None = None,
    ) -> None:
        self.wandb.alert(
            title=title,
            text=text,
            level=getattr(self.wandb.AlertLevel, level.upper()),
        )

    def finish(self, stats: dict[str, Any], *, step: int, interrupted: bool) -> None:
        self.run.summary.update(stats)
        self._finish(255 if interrupted else 0)

    def _finish(self, exit_code: int) -> None:
        if not self.closed:
            self.closed = True
            self.wandb.finish(exit_code=exit_code)

    def close(self) -> None:
        self._finish(1)


def _new_metrics_run_id(backend: MetricsBackend) -> str:
    run_id = uuid4().hex
    return run_id[:8] if backend == "wandb" else run_id


def open_metric_tracker(
    *,
    backend: MetricsBackend,
    project: str,
    name: str,
    metadata: dict[str, Any],
    tags: tuple[str, ...] = (),
    group: str | None = None,
    wandb_entity: str | None = None,
    run_id: str | None = None,
    output: Path | None = None,
) -> MetricTracker:
    """Create a standalone MetricTracker for profiling captures and benchmarks."""
    if backend == "trackio":
        return TrackioTracker(
            project=project,
            name=name,
            metadata=metadata,
            run_id=run_id or _new_metrics_run_id(backend),
            output=output,
            group=group,
        )
    if backend == "wandb":
        return WandbTracker(
            project=project,
            entity=wandb_entity,
            tags=tags,
            name=name,
            metadata=metadata,
            run_id=run_id,
            group=group,
        )
    return _DisabledTracker()


@dataclass(frozen=True)
class ProfileMetricsOptions:
    backend: MetricsBackend = "none"
    project: str = DEFAULT_METRICS_PROJECT
    name: str | None = None
    group: str | None = None
    tags: tuple[str, ...] = ()
    wandb_entity: str | None = None


def add_metrics_cli_args(
    parser: argparse.ArgumentParser,
    *,
    default_backend: MetricsBackend = "trackio",
    default_project: str = DEFAULT_METRICS_PROJECT,
    default_wandb_entity: str | None = None,
) -> None:
    """Register shared --metrics-* CLI options on a profile parser."""
    parser.add_argument(
        "--metrics-backend",
        choices=("none", "trackio", "wandb"),
        default=default_backend,
        help=f"Metrics backend for profile summaries (default: {default_backend})",
    )
    parser.add_argument(
        "--metrics-project",
        default=default_project,
        help=f"Metrics project name (default: {default_project})",
    )
    parser.add_argument(
        "--metrics-name",
        default=None,
        help="Run name in the metrics backend (default: output directory name)",
    )
    parser.add_argument(
        "--metrics-group",
        default=None,
        help="Optional run group in the metrics backend",
    )
    parser.add_argument(
        "--metrics-tag",
        action="append",
        default=[],
        dest="metrics_tags",
        help="Tag to attach to the metrics run (repeatable)",
    )
    parser.add_argument(
        "--wandb-entity",
        default=default_wandb_entity,
        help="W&B entity when --metrics-backend=wandb",
    )


def options_from_args(args: argparse.Namespace) -> ProfileMetricsOptions:
    """Build ProfileMetricsOptions from parsed argparse arguments."""
    return ProfileMetricsOptions(
        backend=args.metrics_backend,
        project=args.metrics_project,
        name=args.metrics_name,
        group=args.metrics_group,
        tags=tuple(args.metrics_tags or ()),
        wandb_entity=args.wandb_entity,
    )


def _deterministic_run_id(backend: MetricsBackend, directory: Path) -> str | None:
    if backend != "trackio":
        return None
    return hashlib.sha256(str(directory.resolve()).encode("utf-8")).hexdigest()[:32]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    weight = rank - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def _preferred_step_diagnostics(
    diagnostics: dict[str, Any],
) -> tuple[str | None, dict[str, Any] | None]:
    """Return the first GPU (or fallback CPU) step-level diagnostics block."""
    gpu_match: tuple[str, dict[str, Any]] | None = None
    cpu_match: tuple[str, dict[str, Any]] | None = None
    for key, value in diagnostics.items():
        if not isinstance(value, dict) or not key.endswith(" steps"):
            continue
        if "GPU stream boundaries" in key and gpu_match is None:
            gpu_match = (key, value)
        elif "CPU submission" in key and cpu_match is None:
            cpu_match = (key, value)
    return gpu_match or cpu_match or (None, None)


def _collect_step_series(
    layers: dict[str, Any],
    outlier_steps: set[int],
) -> list[tuple[int, dict[str, float | int]]]:
    intervals = layers.get("semantic_intervals")
    if not isinstance(intervals, list) or not intervals:
        return []

    has_gpu_timing = any(
        isinstance(item, dict) and item.get("timing") == "GPU stream boundaries"
        for item in intervals
    )
    preferred_timing = "GPU stream boundaries" if has_gpu_timing else "CPU submission"

    by_step: dict[int, dict[str, float | int]] = {}
    for item in intervals:
        if not isinstance(item, dict) or item.get("timing") != preferred_timing:
            continue
        step_val = item.get("step")
        if not isinstance(step_val, int):
            continue
        row = by_step.setdefault(step_val, {})
        kind = item.get("kind")
        duration = item.get("duration_ms")
        if kind == "step":
            if isinstance(duration, (int, float)):
                row["step/duration_ms"] = float(duration)
            busy = item.get("device_busy_ms")
            if isinstance(busy, (int, float)):
                row["step/gpu_busy_ms"] = float(busy)
                if isinstance(duration, (int, float)) and duration > 0:
                    row["step/gpu_busy_pct"] = 100.0 * float(busy) / float(duration)
        elif kind == "phase":
            phase_name = str(item.get("name") or "unknown")
            if isinstance(duration, (int, float)):
                key = f"step/phase/{phase_name}_ms"
                row[key] = float(row.get(key, 0.0)) + float(duration)

    series: list[tuple[int, dict[str, float | int]]] = []
    for step_num in sorted(by_step):
        metrics = by_step[step_num]
        metrics["step/is_straggler"] = 1 if step_num in outlier_steps else 0
        series.append((step_num, metrics))
    return series


def _step_metrics_from_online_record(item: dict[str, Any]) -> dict[str, float | int]:
    metrics: dict[str, float | int] = {
        "step/duration_ms": float(item.get("duration_ms") or 0.0),
        "step/is_straggler": 1 if item.get("is_straggler") else 0,
    }
    phases = item.get("phases")
    if isinstance(phases, dict):
        for phase_name, dur in phases.items():
            if isinstance(dur, (int, float)):
                metrics[f"step/phase/{phase_name}_ms"] = float(dur)
    return metrics


def _collect_online_step_series(
    capture_dir: Path,
) -> list[tuple[int, dict[str, float | int]]]:
    by_step: dict[int, dict[str, float | int]] = {}
    for path in sorted(capture_dir.glob("steps-*.jsonl")):
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                step_num = item.get("step")
                if isinstance(step_num, int):
                    by_step[step_num] = _step_metrics_from_online_record(item)
        except (OSError, ValueError):
            continue
    return [(step_num, by_step[step_num]) for step_num in sorted(by_step)]


def _cupti_config(
    resolved_dir: Path,
    summary: dict[str, Any],
    capture_meta: dict[str, Any] | None,
    options: ProfileMetricsOptions,
) -> dict[str, Any]:
    config: dict[str, Any] = {
        "source": "cupti",
        "mode": summary.get("mode", "full"),
        "capture_dir": str(resolved_dir),
        "summary_json": str(resolved_dir / "summary.json"),
        "valid_complete": bool(summary.get("valid_complete", False)),
        "analysis_complete": bool(summary.get("analysis_complete", True)),
        "capture_state": summary.get("capture_state"),
        "metrics_tags": list(options.tags),
    }
    for filename, key in (
        ("timeline.html", "timeline_html"),
        ("trace.pftrace.gz", "perfetto_trace"),
    ):
        candidate = resolved_dir / filename
        if candidate.is_file():
            config[key] = str(candidate)
    if capture_meta:
        for key in (
            "command",
            "layers",
            "operators",
            "provenance",
            "cpu_rate",
            "buffer_mb",
            "buffers",
            "flush_ms",
            "returncode",
        ):
            if key in capture_meta:
                config[key] = capture_meta[key]
    return config


def _cupti_summary_scalars(
    summary: dict[str, Any],
    capture_meta: dict[str, Any] | None,
    step_diag: dict[str, Any] | None,
) -> dict[str, float | int]:
    scalars: dict[str, float | int] = {
        "profile/valid_complete": int(bool(summary.get("valid_complete", False))),
        "profile/analysis_complete": int(bool(summary.get("analysis_complete", True))),
        "profile/event_count": int(summary.get("event_count") or 0),
    }
    if capture_meta and isinstance(
        capture_meta.get("workload_wall_seconds"), (int, float)
    ):
        scalars["profile/workload_wall_s"] = float(
            capture_meta["workload_wall_seconds"]
        )

    gpu_devices = summary.get("gpu_devices") or []
    if gpu_devices:
        busy_ms = sum(float(d.get("busy_ms") or 0.0) for d in gpu_devices)
        span_ms = max(float(d.get("activity_span_ms") or 0.0) for d in gpu_devices)
        scalars["profile/gpu_busy_ms"] = busy_ms
        scalars["profile/gpu_span_ms"] = span_ms
        if span_ms > 0:
            scalars["profile/gpu_busy_pct"] = 100.0 * busy_ms / span_ms
        if any("gaps" in d for d in gpu_devices if isinstance(d, dict)):
            gaps = sorted(
                float(g["duration_ms"])
                for d in gpu_devices
                for g in (d.get("gaps") or [])
                if isinstance(g, dict)
                and isinstance(g.get("duration_ms"), (int, float))
            )
            scalars["profile/gpu_gap_count"] = len(gaps)
            scalars["profile/gpu_gap_total_ms"] = sum(gaps)
            if gaps:
                scalars["profile/gpu_gap_p50_ms"] = _percentile(gaps, 50.0)
                scalars["profile/gpu_gap_p99_ms"] = _percentile(gaps, 99.0)
                scalars["profile/gpu_gap_max_ms"] = gaps[-1]
        else:
            gap_count = sum(int(d.get("gap_count") or 0) for d in gpu_devices)
            gap_total = sum(float(d.get("gap_total_ms") or 0.0) for d in gpu_devices)
            scalars["profile/gpu_gap_count"] = gap_count
            scalars["profile/gpu_gap_total_ms"] = gap_total
            if gap_count > 0:
                scalars["profile/gpu_gap_p50_ms"] = max(
                    float(d.get("gap_p50_ms") or 0.0) for d in gpu_devices
                )
                scalars["profile/gpu_gap_p99_ms"] = max(
                    float(d.get("gap_p99_ms") or 0.0) for d in gpu_devices
                )
                scalars["profile/gpu_gap_max_ms"] = max(
                    float(d.get("gap_max_ms") or 0.0) for d in gpu_devices
                )

    native_status = summary.get("native_status") or []
    kernel_count = 0
    memcpy_count = 0
    memset_count = 0
    sync_count = 0
    dropped = 0
    starvation = 0
    parse_errors = 0
    for entry in native_status:
        status = entry.get("status") if isinstance(entry, dict) else None
        if not isinstance(status, dict):
            continue
        counts = status.get("counts") or {}
        kernel_count += int(counts.get("kernel") or 0)
        memcpy_count += int(counts.get("memcpy") or 0)
        memset_count += int(counts.get("memset") or 0)
        sync_count += int(counts.get("synchronization") or 0)
        dropped += int(status.get("dropped_records") or 0)
        starvation += int(status.get("buffer_starvation") or 0)
        parse_errors += int(status.get("parse_errors") or 0)
    scalars["profile/kernel_count"] = kernel_count
    scalars["profile/memcpy_count"] = memcpy_count
    scalars["profile/memset_count"] = memset_count
    scalars["profile/sync_count"] = sync_count
    scalars["profile/dropped_records"] = dropped
    scalars["profile/buffer_starvation"] = starvation
    scalars["profile/parse_errors"] = parse_errors

    sync_stats = summary.get("synchronization_stats") or []
    sync_only = [
        s
        for s in sync_stats
        if isinstance(s, dict) and s.get("kind") == "synchronization"
    ]
    sync_source = (
        sync_only if sync_only else [s for s in sync_stats if isinstance(s, dict)]
    )
    if sync_source:
        scalars["profile/sync_wait_ms"] = sum(
            float(s.get("without_gpu_overlap_ms") or s.get("wait_ms") or 0.0)
            for s in sync_source
        )
    elif isinstance(summary.get("sync_wait_ms"), (int, float)):
        scalars["profile/sync_wait_ms"] = float(summary["sync_wait_ms"])

    if isinstance(summary.get("dumps_written"), int):
        scalars["profile/dumps_written"] = summary["dumps_written"]

    if step_diag:
        if isinstance(step_diag.get("median_ms"), (int, float)):
            scalars["profile/step_median_ms"] = float(step_diag["median_ms"])
        if isinstance(step_diag.get("mad_ms"), (int, float)):
            scalars["profile/step_mad_ms"] = float(step_diag["mad_ms"])
        outliers = step_diag.get("outliers") or []
        scalars["profile/step_outlier_count"] = len(outliers)
    elif isinstance(summary.get("online_steps"), dict):
        online_steps = summary["online_steps"]
        if isinstance(online_steps.get("median_ms"), (int, float)):
            scalars["profile/step_median_ms"] = float(online_steps["median_ms"])
        if isinstance(online_steps.get("mad_ms"), (int, float)):
            scalars["profile/step_mad_ms"] = float(online_steps["mad_ms"])
        if isinstance(online_steps.get("straggler_count"), int):
            scalars["profile/step_outlier_count"] = online_steps["straggler_count"]

    attribution = summary.get("attribution")
    if isinstance(attribution, dict):
        coverage = attribution.get("coverage")
        if isinstance(coverage, dict):
            frac = coverage.get("matched_kernel_fraction")
            if isinstance(frac, (int, float)):
                scalars["profile/attribution_coverage_pct"] = 100.0 * float(frac)
            if isinstance(coverage.get("matched_kernel_count"), int):
                scalars["profile/matched_kernel_count"] = coverage[
                    "matched_kernel_count"
                ]
            if isinstance(coverage.get("unmatched_kernel_count"), int):
                scalars["profile/unmatched_kernel_count"] = coverage[
                    "unmatched_kernel_count"
                ]

    return scalars


def _publish_cupti_tables(
    tracker: Any,
    summary: dict[str, Any],
    step_diag: dict[str, Any] | None,
    *,
    step: int,
) -> None:
    kernel_stats = summary.get("kernel_stats") or []
    if kernel_stats:
        top_kernels = sorted(
            (k for k in kernel_stats if isinstance(k, dict)),
            key=lambda k: float(k.get("total_ms") or 0.0),
            reverse=True,
        )[:TOP_TABLE_LIMIT]
        tracker.log_table(
            "profile/top_kernels",
            ["name", "device", "stream", "count", "total_ms", "p50_ms", "p99_ms"],
            [
                [
                    str(k.get("name") or ""),
                    k.get("device"),
                    k.get("stream"),
                    int(k.get("count") or 0),
                    round(float(k.get("total_ms") or 0.0), 4),
                    round(float(k.get("p50_ms") or 0.0), 4),
                    round(float(k.get("p99_ms") or 0.0), 4),
                ]
                for k in top_kernels
            ],
            step=step,
            event="table_top_kernels",
        )

    attribution = summary.get("attribution")
    if isinstance(attribution, dict):
        op_stats = attribution.get("operator_stats") or []
        if op_stats:
            top_ops = sorted(
                (o for o in op_stats if isinstance(o, dict)),
                key=lambda o: float(o.get("gpu_busy_ms") or o.get("cpu_ms") or 0.0),
                reverse=True,
            )[:TOP_TABLE_LIMIT]
            tracker.log_table(
                "profile/top_operators",
                [
                    "name",
                    "module_path",
                    "count",
                    "cpu_ms",
                    "gpu_busy_ms",
                    "kernel_count",
                ],
                [
                    [
                        str(o.get("name") or ""),
                        str(o.get("module_path") or ""),
                        int(o.get("count") or 0),
                        round(float(o.get("cpu_ms") or 0.0), 4),
                        round(float(o.get("gpu_busy_ms") or 0.0), 4),
                        int(o.get("kernel_count") or 0),
                    ]
                    for o in top_ops
                ],
                step=step,
                event="table_top_operators",
            )

        mod_stats = attribution.get("module_stats") or []
        if mod_stats:
            top_mods = sorted(
                (m for m in mod_stats if isinstance(m, dict)),
                key=lambda m: float(m.get("gpu_busy_ms") or m.get("cpu_ms") or 0.0),
                reverse=True,
            )[:TOP_TABLE_LIMIT]
            tracker.log_table(
                "profile/top_modules",
                ["module_path", "module_type", "gpu_busy_ms", "cpu_ms", "kernel_count"],
                [
                    [
                        str(m.get("module_path") or ""),
                        str(m.get("module_type") or ""),
                        round(float(m.get("gpu_busy_ms") or 0.0), 4),
                        round(float(m.get("cpu_ms") or 0.0), 4),
                        int(m.get("kernel_count") or 0),
                    ]
                    for m in top_mods
                ],
                step=step,
                event="table_top_modules",
            )

    outliers = (step_diag or {}).get("outliers") or []
    if outliers and step_diag is not None:
        median_ms = float(step_diag.get("median_ms") or 0.0)
        threshold_ms = float(step_diag.get("threshold_ms") or 0.0)
        tracker.log_table(
            "profile/straggler_steps",
            ["step", "timing", "duration_ms", "median_ms", "threshold_ms"],
            [
                [
                    o.get("step"),
                    str(o.get("timing") or ""),
                    round(float(o.get("duration_ms") or 0.0), 4),
                    round(median_ms, 4),
                    round(threshold_ms, 4),
                ]
                for o in outliers[:TOP_TABLE_LIMIT]
                if isinstance(o, dict)
            ],
            step=step,
            event="table_straggler_steps",
        )


def _emit_cupti_alerts(
    tracker: Any,
    summary: dict[str, Any],
    scalars: dict[str, float | int],
    step_diag: dict[str, Any] | None,
    *,
    final_step: int,
) -> None:
    if not summary.get("valid_complete", False):
        issues = summary.get("health_issues") or []
        issue_text = (
            "; ".join(str(i) for i in issues[:5]) or "See summary.json health_issues"
        )
        tracker.alert(
            title="CUPTI capture incomplete/invalid",
            text=issue_text,
            level="error",
            step=final_step,
            alert_id="invalid_capture",
        )

    dropped = int(scalars.get("profile/dropped_records", 0))
    starvation = int(scalars.get("profile/buffer_starvation", 0))
    if dropped > 0 or starvation > 0:
        tracker.alert(
            title="CUPTI collector drops/starvation",
            text=f"dropped_records={dropped}, buffer_starvation={starvation}",
            level="warn",
            step=final_step,
            alert_id="collector_drops",
        )

    if not summary.get("analysis_complete", True):
        tracker.alert(
            title="CUPTI detailed analysis incomplete",
            text="Check attribution/compiler_provenance health_issues in summary.json.",
            level="warn",
            step=final_step,
            alert_id="analysis_incomplete",
        )

    outliers = (step_diag or {}).get("outliers") or []
    steady_outliers = [
        o for o in outliers if isinstance(o, dict) and o.get("step") != 0
    ]
    if steady_outliers:
        preview = ", ".join(
            f"step {o.get('step')} ({float(o.get('duration_ms') or 0.0):.2f} ms)"
            for o in steady_outliers[:5]
        )
        tracker.alert(
            title="Steady-state step stragglers detected",
            text=f"{len(steady_outliers)} non-step-0 outlier(s): {preview}",
            level="warn",
            step=final_step,
            alert_id="straggler_steps",
        )


def publish_cupti_capture(
    capture_dir: Path,
    options: ProfileMetricsOptions,
) -> str | None:
    """Publish one CUPTI capture directory's lightweight summary to the metrics backend."""
    if options.backend == "none":
        return None
    resolved = capture_dir.resolve()
    summary_path = resolved / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"CUPTI summary.json not found: {summary_path}")
    summary = _read_json(summary_path)
    capture_path = resolved / "capture.json"
    capture_meta = _read_json(capture_path) if capture_path.is_file() else None

    raw_layers = summary.get("layers")
    layers: dict[str, Any] = raw_layers if isinstance(raw_layers, dict) else {}
    raw_diag = layers.get("iteration_phase_diagnostics")
    diagnostics: dict[str, Any] = raw_diag if isinstance(raw_diag, dict) else {}
    _, step_diag = _preferred_step_diagnostics(diagnostics)
    outlier_steps = {
        int(o["step"])
        for o in ((step_diag or {}).get("outliers") or [])
        if isinstance(o, dict) and isinstance(o.get("step"), int)
    }
    step_series = _collect_step_series(layers, outlier_steps)
    if not step_series:
        step_series = _collect_online_step_series(resolved)
    final_step = step_series[-1][0] if step_series else 0

    run_name = options.name or resolved.name
    group = options.group if options.group is not None else "cupti"
    config = _cupti_config(resolved, summary, capture_meta, options)
    scalars = _cupti_summary_scalars(summary, capture_meta, step_diag)

    tracker = open_metric_tracker(
        backend=options.backend,
        project=options.project,
        name=run_name,
        metadata=config,
        tags=options.tags,
        group=group,
        wandb_entity=options.wandb_entity,
        run_id=_deterministic_run_id(options.backend, resolved),
    )
    try:
        for step_num, step_metrics in step_series:
            tracker.log(step_metrics, step=step_num, event="profile_step")
        _publish_cupti_tables(tracker, summary, step_diag, step=final_step)
        _emit_cupti_alerts(tracker, summary, scalars, step_diag, final_step=final_step)
        tracker.finish(
            scalars,
            step=final_step,
            interrupted=not bool(summary.get("valid_complete", False)),
        )
        return tracker.run_id
    finally:
        tracker.close()


def _parse_operators_txt(path: Path) -> list[list[Any]]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    cuda_idx = next(
        (i for i, line in enumerate(lines) if line.startswith("CUDA operators")),
        None,
    )
    section = lines[cuda_idx:] if cuda_idx is not None else lines
    rows: list[list[Any]] = []
    for line in section:
        if not line.strip() or line.startswith("-") or "Self CPU" in line:
            continue
        match = _OPERATOR_ROW_RE.match(line)
        if not match:
            continue
        name, self_pct, self_time, total_pct, total_time, calls = match.groups()
        rows.append(
            [
                name.strip(),
                self_pct,
                self_time,
                total_pct,
                total_time,
                int(calls),
            ]
        )
        if len(rows) >= BENCHMARK_TABLE_LIMIT:
            break
    return rows


def publish_benchmark(
    output_dir: Path,
    options: ProfileMetricsOptions,
) -> str | None:
    """Publish a benchmark output directory's summary to the metrics backend."""
    if options.backend == "none":
        return None
    resolved = output_dir.resolve()
    summary_path = resolved / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Benchmark summary.json not found: {summary_path}")
    summary = _read_json(summary_path)

    model_info = summary.get("model")
    model_name = (
        model_info.get("name") if isinstance(model_info, dict) else str(model_info)
    )
    config: dict[str, Any] = {
        "source": "benchmark",
        "output_dir": str(resolved),
        "summary_json": str(summary_path),
        "model_name": model_name,
        "model": model_info,
        "parameter_count": summary.get("parameter_count"),
        "batch_size": summary.get("batch_size"),
        "sequence_length": summary.get("sequence_length"),
        "precision": summary.get("precision"),
        "compiled": summary.get("compiled"),
        "compile_mode": summary.get("compile_mode"),
        "device": summary.get("device"),
        "gpu": summary.get("gpu"),
        "torch_version": summary.get("torch_version"),
        "cuda_version": summary.get("cuda_version"),
        "optimizer": summary.get("optimizer"),
        "metrics_tags": list(options.tags),
    }
    for filename, key in (
        ("trace.json", "trace_json"),
        ("operators.txt", "operators_txt"),
    ):
        candidate = resolved / filename
        if candidate.is_file():
            config[key] = str(candidate)

    scalars: dict[str, float | int] = {}
    for src_key, dst_key in (
        ("mean_step_ms", "benchmark/mean_step_ms"),
        ("tokens_per_second", "benchmark/tokens_per_second"),
        ("last_loss", "benchmark/last_loss"),
    ):
        value = summary.get(src_key)
        if isinstance(value, (int, float)):
            scalars[dst_key] = float(value)

    alloc_bytes = summary.get("cuda_peak_allocated_bytes")
    if isinstance(alloc_bytes, (int, float)):
        scalars["benchmark/cuda_peak_allocated_gib"] = float(alloc_bytes) / (1024**3)
    res_bytes = summary.get("cuda_peak_reserved_bytes")
    if isinstance(res_bytes, (int, float)):
        scalars["benchmark/cuda_peak_reserved_gib"] = float(res_bytes) / (1024**3)

    run_name = options.name or resolved.name
    group = options.group if options.group is not None else "benchmark"
    tracker = open_metric_tracker(
        backend=options.backend,
        project=options.project,
        name=run_name,
        metadata=config,
        tags=options.tags,
        group=group,
        wandb_entity=options.wandb_entity,
        run_id=_deterministic_run_id(options.backend, resolved),
    )
    try:
        op_rows = _parse_operators_txt(resolved / "operators.txt")
        if op_rows:
            tracker.log_table(
                "benchmark/top_operators",
                [
                    "name",
                    "self_cpu_pct",
                    "self_cpu",
                    "cpu_total_pct",
                    "cpu_total",
                    "calls",
                ],
                op_rows,
                step=0,
                event="table_benchmark_operators",
            )
        tracker.finish(scalars, step=0, interrupted=False)
        return tracker.run_id
    finally:
        tracker.close()


def publish_profile_dir(
    directory: Path,
    options: ProfileMetricsOptions,
) -> str | None:
    """Auto-detect a CUPTI capture or benchmark directory and publish it."""
    summary_path = directory.resolve() / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"summary.json not found in {directory}")
    summary = _read_json(summary_path)
    if "valid_complete" in summary or "capture_state" in summary:
        return publish_cupti_capture(directory, options)
    if "mean_step_ms" in summary or "tokens_per_second" in summary:
        return publish_benchmark(directory, options)
    raise ValueError(
        f"Unrecognized profile summary format in {summary_path}; "
        "expected CUPTI capture or benchmark summary.json."
    )


class LiveProfilePublisher:
    """Incrementally stream flight-mode steps, aggregates, and alerts to Trackio/W&B."""

    def __init__(
        self,
        output_dir: Path,
        options: ProfileMetricsOptions,
        *,
        run_name: str,
        config: dict[str, Any],
    ):
        self.output_dir = output_dir.resolve()
        self.options = options
        self.tracker = open_metric_tracker(
            backend=options.backend,
            project=options.project,
            name=run_name,
            metadata=config,
            tags=options.tags,
            group=options.group if options.group is not None else "cupti",
            wandb_entity=options.wandb_entity,
            run_id=_deterministic_run_id(options.backend, self.output_dir),
        )
        self._offsets: dict[Path, int] = {}
        self._last_records_seen = -1
        self._last_step = 0
        self._agg_seq = 0

    def _read_new_jsonl(self, path: Path) -> list[dict[str, Any]]:
        offset = self._offsets.get(path, 0)
        try:
            with path.open("rb") as handle:
                handle.seek(offset)
                chunk = handle.read()
        except OSError:
            return []
        if not chunk:
            return []
        last_nl = chunk.rfind(b"\n")
        if last_nl < 0:
            return []
        complete_bytes = chunk[: last_nl + 1]
        self._offsets[path] = offset + len(complete_bytes)
        records: list[dict[str, Any]] = []
        for line in complete_bytes.decode("utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                parsed = json.loads(line)
                if isinstance(parsed, dict):
                    records.append(parsed)
            except ValueError:
                continue
        return records

    def poll(self) -> None:
        if self.options.backend == "none":
            return
        dirty = False
        for spath in sorted(self.output_dir.glob("steps-*.jsonl")):
            for item in self._read_new_jsonl(spath):
                step_num = item.get("step")
                if not isinstance(step_num, int):
                    continue
                self.tracker.log(
                    _step_metrics_from_online_record(item),
                    step=step_num,
                    event="profile_step",
                )
                self._last_step = max(self._last_step, step_num)
                dirty = True

        for tpath in sorted(self.output_dir.glob("triggers-*.jsonl")):
            for trig in self._read_new_jsonl(tpath):
                if trig.get("reason") != "straggler":
                    continue
                step_val = trig.get("step")
                dump_idx = trig.get("dump_index")
                self.tracker.alert(
                    title="Steady-state step straggler (live)",
                    text=f"Triggered dump #{dump_idx} at step {step_val} ({trig.get('events', 0)} events)",
                    level="warn",
                    step=step_val if isinstance(step_val, int) else self._last_step,
                    alert_id=f"live_straggler_{dump_idx}",
                )
                dirty = True

        for apath in sorted(self.output_dir.glob("aggregate-*.json")):
            try:
                agg = _read_json(apath)
            except (OSError, ValueError):
                continue
            seen = int(agg.get("records_seen") or 0)
            if seen <= self._last_records_seen:
                continue
            self._last_records_seen = seen
            self._agg_seq += 1
            gpu_devices = agg.get("gpu_devices") or []
            busy_ms = sum(float(d.get("busy_ms") or 0.0) for d in gpu_devices)
            span_ms = max(
                (float(d.get("activity_span_ms") or 0.0) for d in gpu_devices),
                default=0.0,
            )
            online_metrics: dict[str, float | int] = {
                "online/gpu_busy_ms": busy_ms,
                "online/sync_wait_ms": float(agg.get("sync_wait_ms") or 0.0),
                "online/kernel_count": int(
                    (agg.get("counts") or {}).get("kernel") or 0
                ),
                "online/dumps_written": int(agg.get("dumps_written") or 0),
            }
            if span_ms > 0:
                online_metrics["online/gpu_busy_pct"] = 100.0 * busy_ms / span_ms
            if gpu_devices:
                online_metrics["online/gpu_gap_p99_ms"] = max(
                    float(d.get("gap_p99_ms") or 0.0) for d in gpu_devices
                )
            self.tracker.log(
                online_metrics,
                step=self._last_step,
                event=f"online_agg_{self._agg_seq}",
            )
            dirty = True

        if dirty:
            flush = getattr(self.tracker, "flush", None)
            if callable(flush):
                flush()

    def close(self) -> None:
        try:
            self.poll()
        finally:
            flush = getattr(self.tracker, "flush", None)
            if callable(flush):
                flush()
