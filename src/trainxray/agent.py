"""Resident per-host trainxray agent (RFC P0-b).

Collectors (one per training process) stream KB-scale messages over a Unix
socket: per-window kernel clusters, window closes and step records. The agent
keeps a bounded history per (pid, device, stream, kernel) and runs two online
checks whenever a process closes a window:

* temporal (ARGUS L3, single process): W1 of the new window against the group's
  recent history, flagged against the group's own score history (Tukey fence),
  slowdowns only;
* cross-process (ARGUS L3 analogue on one host): processes running the same
  kernel are compared through pooled recent mixtures; a process whose median W1
  to its peers exceeds the peers' IQR fence is flagged as a straggler.

It serves Prometheus text at ``/metrics`` and JSON at ``/status``, appends
anomalies to ``<dir>/agent-anomalies.jsonl`` and writes ``agent-summary.json``
on shutdown. Standard library only; the message rate is KB/s per process.

    trainxray agent --socket @trainxray --http 127.0.0.1:9464 --dir /var/lib/trainxray
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import signal
import statistics
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from trainxray.windows import _quantile, _typical_ns, wasserstein1

HISTORY_WINDOWS = 30
MIN_HISTORY = 3
MIN_COUNT = 20
MIN_RELATIVE_W1 = 0.05
TOP_KERNEL_SERIES = 50


def _socket_path(address: str) -> str:
    return "\0" + address[1:] if address.startswith("@") else address


TRIGGER_MIN_INTERVAL_S = 30.0
TRIGGER_MAX_PER_PID = 3


class AgentState:
    def __init__(self, directory: Path | None = None):
        self.started = time.time()
        # Set by Agent: send {"kind":"trigger"} to a collector; returns success.
        self.send_trigger: Any = None
        self.auto_triggers: dict[int, int] = defaultdict(int)
        self.last_trigger: dict[int, float] = {}
        self.triggers_sent: list[dict[str, Any]] = []
        self.directory = directory
        self.processes: dict[int, dict[str, Any]] = {}
        self.messages: dict[str, int] = defaultdict(int)
        self.invalid_messages = 0
        # (pid, device, stream, name) -> deque[(window, clusters)]
        self.history: dict[tuple, deque] = defaultdict(
            lambda: deque(maxlen=HISTORY_WINDOWS)
        )
        self.scores: dict[tuple, deque] = defaultdict(
            lambda: deque(maxlen=HISTORY_WINDOWS)
        )
        self.pending: dict[int, dict[tuple, list]] = defaultdict(dict)
        self.anomalies: deque = deque(maxlen=500)
        self.anomaly_counts: dict[int, int] = defaultdict(int)
        self.cross_scores: dict[int, float] = {}
        self.cross_flags: dict[int, int] = defaultdict(int)
        self.steps: dict[int, dict[str, Any]] = {}
        self.step_totals: dict[int, int] = defaultdict(int)
        self.straggler_steps: dict[int, int] = defaultdict(int)
        self.windows_closed: dict[int, int] = defaultdict(int)
        self.last_excess_ns: dict[int, float] = defaultdict(float)
        self.kernel_gpu_ns: dict[tuple, float] = defaultdict(float)
        self.devices: dict[int, dict[str, Any]] = {}

    # -- message handling ---------------------------------------------------

    def handle(self, message: dict[str, Any]) -> None:
        kind = message.get("kind", "window")
        self.messages[kind] += 1
        pid = int(message.get("pid", 0))
        process = self.processes.setdefault(pid, {"pid": pid, "connected": True})
        if kind == "hello":
            process.update(
                {
                    k: message.get(k)
                    for k in ("host", "rank", "local_rank", "world_size", "source")
                }
            )
            process["connected"] = True
        elif kind == "bye":
            process["connected"] = False
        elif kind == "window":
            key = (pid, message["device"], message["stream"], message["name"])
            clusters = [
                {"count": c[0], "p50_ns": float(c[1]), "p99_ns": float(c[2])}
                for c in message["clusters"]
            ]
            self.pending[pid][key] = [int(message["window"]), clusters]
            self.kernel_gpu_ns[key] += sum(c["count"] * c["p50_ns"] for c in clusters)
        elif kind == "window_close":
            process.update(
                {
                    "window_ns": message.get("window_ns"),
                    "dropped_records": message.get("dropped_records"),
                    "late_events": message.get("late_events"),
                    "agent_dropped": message.get("agent_dropped"),
                }
            )
            self.close_window(pid, int(message["window"]))
        elif kind == "step":
            self.steps[pid] = message
            self.step_totals[pid] += 1
            if message.get("is_straggler"):
                self.straggler_steps[pid] += 1

    def close_window(self, pid: int, window: int) -> None:
        rows = self.pending.pop(pid, {})
        self.windows_closed[pid] += 1
        excess = 0.0
        for key, (index, clusters) in rows.items():
            history = self.history[key]
            count = sum(c["count"] for c in clusters)
            if len(history) >= MIN_HISTORY and count >= MIN_COUNT:
                pooled = [c for _, past in history for c in past]
                # Robust baseline: median of per-window typical durations, so one
                # unusual window in history cannot make normal windows look slow.
                baseline = statistics.median(_typical_ns(past) for _, past in history)
                score = wasserstein1(clusters, pooled) / max(baseline, 1.0)
                past_scores = self.scores[key]
                typical = _typical_ns(clusters)
                if len(past_scores) >= MIN_HISTORY:
                    ordered = sorted(past_scores)
                    q1, q3 = _quantile(ordered, 0.25), _quantile(ordered, 0.75)
                    fence = max(q3 + 1.5 * (q3 - q1), MIN_RELATIVE_W1)
                    if score > fence and typical > baseline * (1 + MIN_RELATIVE_W1):
                        excess += count * (typical - baseline)
                        self.record_anomaly(
                            {
                                "type": "temporal",
                                "pid": pid,
                                "window": index,
                                "device": key[1],
                                "stream": key[2],
                                "name": key[3],
                                "relative_w1": score,
                                "fence": fence,
                                "window_typical_ns": typical,
                                "history_typical_ns": baseline,
                                "excess_gpu_ns": count * (typical - baseline),
                            }
                        )
                past_scores.append(score)
            history.append((index, clusters))
        self.last_excess_ns[pid] = excess
        if excess > 0:
            self.maybe_trigger(pid, "anomaly")
        self.compare_processes()

    def maybe_trigger(self, pid: int, reason: str) -> bool:
        """Ask a collector to dump its raw-event ring (a Perfetto window) on an
        L1 anomaly; rate-limited per process so a persistent slowdown costs
        at most TRIGGER_MAX_PER_PID dumps."""
        now = time.monotonic()
        if self.send_trigger is None or self.auto_triggers[pid] >= TRIGGER_MAX_PER_PID:
            return False
        if now - self.last_trigger.get(pid, -1e9) < TRIGGER_MIN_INTERVAL_S:
            return False
        if not self.send_trigger(pid, reason):
            return False
        self.auto_triggers[pid] += 1
        self.last_trigger[pid] = now
        self.triggers_sent.append(
            {"pid": pid, "reason": reason, "timestamp": time.time()}
        )
        return True

    def compare_processes(self) -> None:
        """Cross-process: same kernel on several processes, recent pooled mixtures."""
        by_kernel: dict[tuple, dict[int, list]] = defaultdict(dict)
        for (pid, _device, _stream, name), history in self.history.items():
            recent = [
                c for _, clusters in list(history)[-MIN_HISTORY:] for c in clusters
            ]
            if recent:
                by_kernel[name].setdefault(pid, []).extend(recent)
        per_process: dict[int, list[float]] = defaultdict(list)
        for name, mixtures in by_kernel.items():
            pids = sorted(mixtures)
            if len(pids) < 3:
                continue
            for pid in pids:
                scale = max(_typical_ns(mixtures[pid]), 1.0)
                distances = [
                    wasserstein1(mixtures[pid], mixtures[other]) / scale
                    for other in pids
                    if other != pid
                ]
                slower = _typical_ns(mixtures[pid]) > statistics.median(
                    _typical_ns(mixtures[o]) for o in pids
                )
                per_process[pid].append(statistics.median(distances) if slower else 0.0)
        if not per_process:
            return
        scores = {pid: statistics.median(values) for pid, values in per_process.items()}
        self.cross_scores = scores
        if len(scores) < 3:
            return
        ordered = sorted(scores.values())
        q1, q3 = _quantile(ordered, 0.25), _quantile(ordered, 0.75)
        fence = max(q3 + 1.5 * (q3 - q1), MIN_RELATIVE_W1)
        for pid, score in scores.items():
            if score > fence:
                self.cross_flags[pid] += 1
                self.record_anomaly(
                    {
                        "type": "cross_process",
                        "pid": pid,
                        "score": score,
                        "fence": fence,
                    }
                )

    def record_anomaly(self, anomaly: dict[str, Any]) -> None:
        anomaly["timestamp"] = time.time()
        process = self.processes.get(anomaly["pid"], {})
        anomaly["rank"] = process.get("rank")
        anomaly["host"] = process.get("host")
        self.anomalies.append(anomaly)
        self.anomaly_counts[anomaly["pid"]] += 1
        if self.directory is not None:
            with (self.directory / "agent-anomalies.jsonl").open("a") as handle:
                handle.write(json.dumps(anomaly) + "\n")

    # -- exposition ---------------------------------------------------------

    def status(self) -> dict[str, Any]:
        return {
            "uptime_s": time.time() - self.started,
            "processes": list(self.processes.values()),
            "messages": dict(self.messages),
            "invalid_messages": self.invalid_messages,
            "windows_closed": dict(self.windows_closed),
            "kernel_groups": len(self.history),
            "cross_process_scores": self.cross_scores,
            "anomaly_counts": dict(self.anomaly_counts),
            "recent_anomalies": list(self.anomalies)[-50:],
            "steps": self.steps,
            "triggers_sent": self.triggers_sent[-50:],
        }

    def metrics(self) -> str:
        lines: list[str] = []

        def metric(
            name: str, kind: str, help_text: str, samples: list[tuple[dict, float]]
        ):
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} {kind}")
            for labels, value in samples:
                text = ",".join(
                    f'{k}="{str(v).replace(chr(92), chr(92) * 2).replace(chr(34), chr(92) + chr(34))}"'
                    for k, v in labels.items()
                )
                lines.append(
                    f"{name}{{{text}}} {value:.9g}" if text else f"{name} {value:.9g}"
                )

        def ident(pid: int) -> dict[str, Any]:
            process = self.processes.get(pid, {})
            return {
                "pid": pid,
                "rank": process.get("rank") or "",
                "host": process.get("host") or "",
            }

        metric("trainxray_agent_up", "gauge", "Agent is running.", [({}, 1)])
        metric(
            "trainxray_agent_processes",
            "gauge",
            "Connected collector processes.",
            [({}, sum(1 for p in self.processes.values() if p.get("connected")))],
        )
        metric(
            "trainxray_agent_messages_total",
            "counter",
            "Messages received by kind.",
            [({"kind": k}, v) for k, v in sorted(self.messages.items())],
        )
        metric(
            "trainxray_windows_closed_total",
            "counter",
            "Kernel summary windows closed per process.",
            [(ident(pid), v) for pid, v in self.windows_closed.items()],
        )
        metric(
            "trainxray_window_excess_gpu_seconds",
            "gauge",
            "Excess kernel time of slowed kernel groups in the last closed window.",
            [(ident(pid), v / 1e9) for pid, v in self.last_excess_ns.items()],
        )
        metric(
            "trainxray_kernel_anomalies_total",
            "counter",
            "Temporal and cross-process kernel anomalies.",
            [(ident(pid), v) for pid, v in self.anomaly_counts.items()],
        )
        metric(
            "trainxray_cross_process_score",
            "gauge",
            "Median relative W1 to peer processes on shared kernels (slower side only).",
            [(ident(pid), v) for pid, v in self.cross_scores.items()],
        )
        metric(
            "trainxray_collector_dropped_records",
            "gauge",
            "CUPTI records dropped by the collector.",
            [
                (ident(pid), float(p.get("dropped_records") or 0))
                for pid, p in self.processes.items()
                if "dropped_records" in p
            ],
        )
        metric(
            "trainxray_step_duration_seconds",
            "gauge",
            "Duration of the last completed training step.",
            [
                (ident(pid), m["duration_ms"] / 1e3)
                for pid, m in self.steps.items()
                if "duration_ms" in m
            ],
        )
        metric(
            "trainxray_steps_total",
            "counter",
            "Completed training steps.",
            [(ident(pid), v) for pid, v in self.step_totals.items()],
        )
        metric(
            "trainxray_straggler_steps_total",
            "counter",
            "Steps flagged as stragglers by the in-process MAD detector.",
            [(ident(pid), v) for pid, v in self.straggler_steps.items()],
        )
        for key, name, help_text in (
            ("sm_clock_mhz", "trainxray_gpu_sm_clock_mhz", "SM clock (NVML)."),
            ("power_w", "trainxray_gpu_power_watts", "Board power (NVML)."),
            ("temp_c", "trainxray_gpu_temperature_celsius", "GPU temperature (NVML)."),
            (
                "util_gpu",
                "trainxray_gpu_utilization_percent",
                "GPU utilization (NVML).",
            ),
            (
                "mem_used_mb",
                "trainxray_gpu_memory_used_mb",
                "Device memory used (NVML).",
            ),
        ):
            metric(
                name,
                "gauge",
                help_text,
                [
                    ({"device": d}, float(row[key]))
                    for d, row in sorted(self.devices.items())
                    if row.get(key) is not None
                ],
            )
        from trainxray.device_metrics import THROTTLE_REASONS

        metric(
            "trainxray_gpu_clock_event_reason",
            "gauge",
            "1 when NVML reports this clock-event (throttle) reason now.",
            [
                (
                    {"device": d, "reason": reason},
                    float(reason in (row.get("clock_reasons") or [])),
                )
                for d, row in sorted(self.devices.items())
                for reason in THROTTLE_REASONS.values()
            ],
        )
        top = sorted(self.kernel_gpu_ns.items(), key=lambda kv: kv[1], reverse=True)
        samples = []
        for (pid, device, stream, name), _ in top[:TOP_KERNEL_SERIES]:
            history = self.history.get((pid, device, stream, name))
            if history:
                _, clusters = history[-1]
                labels = {
                    **ident(pid),
                    "device": device,
                    "stream": stream,
                    "kernel": name[:120],
                }
                samples.append((labels, _typical_ns(clusters) / 1e9))
        metric(
            "trainxray_kernel_typical_seconds",
            "gauge",
            f"Typical duration (count-weighted cluster median) in the last window, top {TOP_KERNEL_SERIES} kernels by GPU time.",
            samples,
        )
        return "\n".join(lines) + "\n"


class Agent:
    def __init__(
        self,
        socket: str,
        http: str | None,
        directory: Path | None,
        nvml_period_s: float = 1.0,
    ):
        self.nvml_period_s = nvml_period_s
        self.socket = socket
        self.http = http
        self.directory = directory
        self.state = AgentState(directory)
        self.state.send_trigger = self._send_trigger
        self.writers: dict[int, asyncio.StreamWriter] = {}
        self.servers: list[asyncio.AbstractServer] = []

    def _send_trigger(self, pid: int, reason: str) -> bool:
        writer = self.writers.get(pid)
        if writer is None or writer.is_closing():
            return False
        message = {"kind": "trigger", "reason": reason}
        writer.write((json.dumps(message, separators=(",", ":")) + "\n").encode())
        return True

    def _trigger_request(self, message: dict[str, Any]) -> dict[str, Any]:
        reason = str(message.get("reason") or "manual")
        targets = (
            [int(message["pid"])]
            if message.get("pid") is not None
            else sorted(self.writers)
        )
        sent = [pid for pid in targets if self._send_trigger(pid, reason)]
        for pid in sent:
            self.state.triggers_sent.append(
                {"pid": pid, "reason": reason, "timestamp": time.time()}
            )
        return {
            "kind": "trigger_ack",
            "sent_to": sent,
            "connected": sorted(self.writers),
        }

    async def _client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        pid = None
        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                try:
                    message = json.loads(line)
                    if not isinstance(message, dict):
                        raise ValueError
                    if message.get("kind") == "trigger_request":
                        writer.write(
                            (json.dumps(self._trigger_request(message)) + "\n").encode()
                        )
                        await writer.drain()
                        continue
                    self.state.handle(message)
                    if message.get("kind") == "hello":
                        pid = int(message["pid"])
                        self.writers[pid] = writer
                except (ValueError, KeyError, TypeError):
                    self.state.invalid_messages += 1
        finally:
            if pid is not None and self.writers.get(pid) is writer:
                del self.writers[pid]
            writer.close()

    async def _http(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            request = await reader.readline()
            while (await reader.readline()) not in (b"\r\n", b"\n", b""):
                pass
            path = request.split()[1].decode() if len(request.split()) > 1 else "/"
            if path.startswith("/metrics"):
                body, kind, code = (
                    self.state.metrics().encode(),
                    "text/plain; version=0.0.4",
                    "200 OK",
                )
            elif path.startswith("/status"):
                body, kind, code = (
                    json.dumps(self.state.status(), default=str).encode(),
                    "application/json",
                    "200 OK",
                )
            else:
                body, kind, code = (
                    b"trainxray agent: /metrics /status\n",
                    "text/plain",
                    "404 Not Found",
                )
            writer.write(
                f"HTTP/1.1 {code}\r\nContent-Type: {kind}\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                + body
            )
            await writer.drain()
        except (IndexError, UnicodeError, ConnectionError):
            pass
        finally:
            writer.close()

    async def _poll_devices(self) -> None:
        from trainxray.device_metrics import Nvml

        try:
            nvml = Nvml()
        except (OSError, RuntimeError, AttributeError):
            return
        while True:
            for index in range(len(nvml.handles)):
                try:
                    self.state.devices[index] = nvml.sample(index)
                except Exception:
                    pass
            await asyncio.sleep(self.nvml_period_s)

    async def start(self) -> None:
        if self.nvml_period_s > 0:
            self.nvml_task = asyncio.get_running_loop().create_task(
                self._poll_devices()
            )
        self.servers.append(
            await asyncio.start_unix_server(
                self._client, path=_socket_path(self.socket)
            )
        )
        if self.http:
            host, _, port = self.http.rpartition(":")
            server = await asyncio.start_server(
                self._http, host or "127.0.0.1", int(port)
            )
            self.http_port = server.sockets[0].getsockname()[1]
            self.servers.append(server)

    def write_summary(self) -> None:
        if self.directory is not None:
            (self.directory / "agent-summary.json").write_text(
                json.dumps(self.state.status(), indent=2, default=str) + "\n"
            )

    async def run(self, ready_file: Path | None = None) -> None:
        await self.start()
        if ready_file is not None:
            ready_file.write_text(
                json.dumps(
                    {
                        "http_port": getattr(self, "http_port", None),
                        "socket": self.socket,
                    }
                )
            )
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop.set)
        await stop.wait()
        for server in self.servers:
            server.close()
        self.write_summary()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="trainxray agent", description=__doc__.splitlines()[0]
    )
    parser.add_argument(
        "--socket",
        default="@trainxray-agent",
        help="Unix socket path, or @name for an abstract socket",
    )
    parser.add_argument(
        "--http", default=None, help="host:port for /metrics and /status (port 0 = any)"
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=None,
        help="Where to write anomalies and the shutdown summary",
    )
    parser.add_argument(
        "--nvml-period",
        type=float,
        default=1.0,
        help="NVML poll period in s (0 disables)",
    )
    parser.add_argument("--ready-file", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.dir is not None:
        args.dir.mkdir(parents=True, exist_ok=True)
    asyncio.run(
        Agent(args.socket, args.http, args.dir, args.nvml_period).run(args.ready_file)
    )
    return 0


def trigger_main(argv: list[str] | None = None) -> int:
    """`trainxray trigger`: ask the agent to dump a Perfetto window from collectors."""
    import socket as socketlib

    parser = argparse.ArgumentParser(
        prog="trainxray trigger",
        description="Ask running collectors (via the agent) to dump their recent raw-event ring",
    )
    parser.add_argument("--socket", default="@trainxray-agent")
    parser.add_argument(
        "--pid", type=int, default=None, help="Only this process (default: all)"
    )
    parser.add_argument("--reason", default="manual")
    args = parser.parse_args(argv)
    request = {"kind": "trigger_request", "reason": args.reason}
    if args.pid is not None:
        request["pid"] = args.pid
    with socketlib.socket(socketlib.AF_UNIX, socketlib.SOCK_STREAM) as sock:
        sock.settimeout(5)
        try:
            sock.connect(_socket_path(args.socket))
        except OSError as error:
            print(
                f"trainxray trigger: cannot reach agent at {args.socket}: {error}",
                file=sys.stderr,
            )
            return 2
        sock.sendall((json.dumps(request) + "\n").encode())
        reply = sock.makefile("r").readline()
    ack = json.loads(reply) if reply else {}
    print(json.dumps(ack))
    return 0 if ack.get("sent_to") else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["Agent", "AgentState", "main", "math"]
