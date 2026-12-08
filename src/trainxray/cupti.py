"""Build, run and export continuous external CUPTI captures.

Examples:
    trainxray capture -- python train.py
    trainxray export trainxray_runs/CAPTURE
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import sysconfig
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from trainxray.tracking import ProfileMetricsOptions

SOURCE = Path(__file__).with_name("cupti_native") / "collector.cpp"
PYSTACK_SOURCE = SOURCE.with_name("pystack.hpp")
TORCHSEQ_SOURCE = SOURCE.with_name("torchseq.cpp")


def _default_cache_dir() -> Path:
    explicit = os.environ.get("TRAINXRAY_CACHE_DIR")
    if explicit:
        return Path(explicit).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "trainxray"


def _build_dir() -> Path:
    return _default_cache_dir() / "cupti-build"


def discover_sdk(requested: Path | None = None) -> tuple[Path, Path]:
    """Find matching CUPTI/CUDA headers and library without importing CUDA."""
    purelib = Path(sysconfig.get_paths()["purelib"])
    candidates = (
        [requested]
        if requested
        else [
            *(
                Path(os.environ[key])
                for key in ("CUPTI_ROOT", "CUDA_HOME", "CUDA_PATH")
                if os.environ.get(key)
            ),
            purelib / "nvidia" / "cu13",
            purelib / "nvidia" / "cuda_cupti",
            Path("/usr/local/cuda/extras/CUPTI"),
            Path("/usr/local/cuda"),
        ]
    )
    for candidate in candidates:
        assert candidate is not None
        include = candidate / "include"
        if not (include / "cupti.h").is_file() or not (include / "cuda.h").is_file():
            continue
        libraries = sorted(
            path
            for directory in (candidate / "lib", candidate / "lib64")
            for path in directory.glob("libcupti.so*")
            if path.is_file()
        )
        if libraries:
            return include.resolve(), libraries[-1].resolve()
    raise RuntimeError(
        "CUDA 13 CUPTI SDK not found. Use --sdk ROOT containing include/cupti.h, "
        "include/cuda.h and lib/libcupti.so.* (or lib64). No packages were installed."
    )


LAUNCHERS = {"torchrun", "deepspeed", "accelerate"}
LAUNCHER_MODULES = {
    "torch.distributed.run",
    "torch.distributed.launch",
    "deepspeed.launcher.runner",
}


def detect_launcher(command: list[str]) -> str | None:
    """Name of a multi-process launcher at the head of ``command``, if any."""
    if not command:
        return None
    head = Path(command[0]).name
    if head in LAUNCHERS:
        return head
    if head.startswith("python"):
        for index, arg in enumerate(command[1:-1], start=1):
            if arg == "-m" and command[index + 1] in LAUNCHER_MODULES:
                return command[index + 1]
    return None


def _start_agent(
    output: Path, http: str | None
) -> tuple[subprocess.Popen, dict[str, Any]]:
    """Start a capture-scoped agent on an abstract socket and wait until it listens."""
    address = f"@trainxray-{os.getpid()}-{os.urandom(4).hex()}"
    ready = output / "agent-ready.json"
    command = [
        sys.executable,
        "-m",
        "trainxray",
        "agent",
        "--socket",
        address,
        "--dir",
        str(output),
        "--ready-file",
        str(ready),
    ]
    if http:
        command += ["--http", http]
    process = subprocess.Popen(command, start_new_session=True)
    deadline = time.monotonic() + 15
    while not ready.exists():
        if process.poll() is not None or time.monotonic() > deadline:
            process.kill()
            raise RuntimeError("trainxray agent failed to start")
        time.sleep(0.05)
    info = {"socket": address, "managed": True, **json.loads(ready.read_text())}
    if info.get("http_port"):
        host = (http or "").rpartition(":")[0] or "127.0.0.1"
        info["metrics_url"] = f"http://{host}:{info['http_port']}/metrics"
        print(f"trainxray agent metrics: {info['metrics_url']}", flush=True)
    return process, info


def _stop_agent(process: subprocess.Popen) -> None:
    """Let the agent drain final windows (collectors send on exit), then stop it."""
    if process.poll() is None:
        time.sleep(0.3)
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def build_torchseq() -> tuple[Path | None, str]:
    """Build the optional libtorch helper for eager backward -> forward joins.

    Compiled against the PyTorch installed in this interpreter and linked to its
    libtorch_cpu/libc10. Returns (library, "") or (None, reason); failure only
    disables the backward join, never the capture.
    """
    import importlib.util

    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.origin:
        return None, "PyTorch is not installed in the capturing interpreter"
    root = Path(spec.origin).parent
    include, libdir = root / "include", root / "lib"
    version_file = root / "version.py"
    if not (include / "torch" / "csrc" / "autograd" / "function.h").is_file():
        return None, "PyTorch C++ headers are not installed"
    compiler = shutil.which("g++")
    if compiler is None:
        return None, "g++ is required to build the torchseq helper"
    version = ""
    for line in version_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("__version__"):
            version = line.split("=", 1)[1].strip().strip("'\"")
    digest = hashlib.sha256(
        TORCHSEQ_SOURCE.read_bytes() + str(root).encode() + version.encode()
    ).hexdigest()[:16]
    build_dir = _build_dir()
    build_dir.mkdir(parents=True, exist_ok=True)
    destination = build_dir / f"libtrainxray_torchseq-{digest}.so"
    failure = build_dir / f"libtrainxray_torchseq-{digest}.failed"
    if destination.exists():
        return destination.resolve(), ""
    if failure.exists():
        return None, failure.read_text(encoding="utf-8")
    import torch  # only on a cache miss: the C++ ABI flag is not in version.py

    abi = int(torch.compiled_with_cxx11_abi())
    temporary = destination.with_suffix(f".{os.getpid()}.tmp.so")
    try:
        completed = subprocess.run(
            [
                compiler,
                "-std=c++20",
                "-O2",
                "-shared",
                "-fPIC",
                f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
                f'-DTRAINXRAY_TORCH_VERSION="{version}"',
                str(TORCHSEQ_SOURCE),
                "-I",
                str(include),
                "-I",
                str(include / "torch" / "csrc" / "api" / "include"),
                "-L",
                str(libdir),
                "-ltorch_cpu",
                "-lc10",
                f"-Wl,-rpath,{libdir}",
                "-o",
                str(temporary),
            ],
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            reason = "torchseq helper build failed: " + completed.stderr[-500:]
            failure.write_text(reason, encoding="utf-8")
            return None, reason
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination.resolve(), ""


def build_collector(sdk: Path | None = None) -> Path:
    include, library = discover_sdk(sdk)
    compiler = shutil.which("g++")
    if compiler is None:
        raise RuntimeError("g++ is required to build the CUPTI injection library.")
    python_include = Path(sysconfig.get_paths()["include"])
    python_flags = (
        ["-DTRAINXRAY_PYSTACK", "-I", str(python_include)]
        if (python_include / "Python.h").is_file()
        else []
    )
    digest = hashlib.sha256(
        SOURCE.read_bytes()
        + PYSTACK_SOURCE.read_bytes()
        + " ".join(python_flags).encode()
        + sys.version.encode()
        + (include / "cupti_version.h").read_bytes()
        + str(library).encode()
        + str(library.stat().st_mtime_ns).encode()
    ).hexdigest()[:16]
    build_dir = _build_dir()
    build_dir.mkdir(parents=True, exist_ok=True)
    destination = build_dir / f"libtrainxray_cupti-{digest}.so"
    if not destination.exists():
        temporary = destination.with_suffix(f".{os.getpid()}.tmp.so")
        try:
            subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-O2",
                    "-shared",
                    "-fPIC",
                    "-pthread",
                    str(SOURCE),
                    *python_flags,
                    "-I",
                    str(include),
                    str(library),
                    f"-Wl,-rpath,{library.parent}",
                    "-ldl",
                    "-o",
                    str(temporary),
                ],
                check=True,
            )
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination.resolve()


def capture(
    command: list[str],
    output: Path,
    *,
    sdk: Path | None = None,
    buffer_mb: int = 2,
    buffers: int = 8,
    flush_ms: int = 1000,
    layers: bool = False,
    cpu_rate: float = 10,
    operators: bool = False,
    provenance: bool = False,
    metrics: ProfileMetricsOptions | None = None,
    mode: Literal["full", "flight"] = "full",
    ring_events: int = 100_000,
    max_dumps: int = 5,
    baseline_step: int = 10,
    live_flush_s: float = 10.0,
    launch_stacks: bool = False,
    launch_sample: int = 1,
    window_ms: int = 10_000,
    agent: str | None = None,
    agent_http: str | None = None,
    auto_steps: bool = False,
    static_provenance: bool = True,
    device_metrics: bool = True,
    device_period_ms: int = 100,
    memory: bool = False,
    graph_trace: bool = False,
    cpu_backend: str = "auto",
    nccl: bool = False,
) -> int:
    """Run one process with environment-only injection and validate its capture."""
    if operators and provenance:
        raise ValueError(
            "--operators (eager) and --provenance (compiled) are separate diagnostic modes."
        )
    layers = layers or operators or provenance
    if not 0 < cpu_rate <= 100:
        raise ValueError("cpu-rate must be greater than 0 and at most 100 Hz.")
    if not command:
        raise ValueError("A workload command is required after --.")
    if not 2 <= buffers <= 64:
        raise ValueError("buffers must be between 2 and 64.")
    if not 1 <= buffer_mb <= 64 or buffers * buffer_mb > 512:
        raise ValueError("buffer-mb must be 1..64, with buffers * buffer-mb <= 512.")
    if not 20 <= flush_ms <= 60000:
        raise ValueError("flush-ms must be between 20 and 60000.")
    if mode not in ("full", "flight"):
        raise ValueError(f"mode must be 'full' or 'flight', got {mode!r}.")
    if not 1000 <= ring_events <= 2_000_000:
        raise ValueError("ring-events must be between 1000 and 2000000.")
    if not 0 <= max_dumps <= 100:
        raise ValueError("max-dumps must be between 0 and 100.")
    if not 0 <= window_ms <= 3_600_000:
        raise ValueError("window-ms must be between 0 (disabled) and 3600000.")
    if not 1 <= launch_sample <= 1_000_000:
        raise ValueError("launch-sample must be between 1 and 1000000.")
    if agent is not None and mode != "flight":
        raise ValueError(
            "--agent streams online window summaries; it requires --flight."
        )
    if launch_stacks and mode == "flight":
        raise ValueError(
            "--launch-stacks needs full kernel records; it is not yet supported with --flight."
        )
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Capture output already exists: {output}")
    if os.environ.get("CUDA_INJECTION64_PATH"):
        raise ValueError("Unset CUDA_INJECTION64_PATH before starting a new collector.")
    foreign = os.environ.get("CUDA_INJECTION64_PATH")
    if foreign and "trainxray" not in Path(foreign).name:
        raise RuntimeError(
            f"Another CUDA injection is active (CUDA_INJECTION64_PATH={foreign}, e.g. Nsight "
            "Systems). CUPTI allows one subscriber per process; run trainxray outside it."
        )
    library = build_collector(sdk)
    torchseq, torchseq_reason = build_torchseq() if launch_stacks else (None, "")
    output.mkdir(parents=True, exist_ok=False)
    env = {
        **os.environ,
        "CUDA_INJECTION64_PATH": str(library),
        "TRAINXRAY_DIR": str(output),
        "TRAINXRAY_BUFFER_MB": str(buffer_mb),
        "TRAINXRAY_POOL_BUFFERS": str(buffers),
        "TRAINXRAY_FLUSH_MS": str(flush_ms),
        "TRAINXRAY_LAYERS": "1" if layers else "0",
        "TRAINXRAY_OPERATORS": "1" if operators else "0",
        "TRAINXRAY_PROVENANCE": "1" if provenance else "0",
        "TRAINXRAY_MODE": mode,
        "TRAINXRAY_LAUNCH_STACKS": "1" if launch_stacks else "0",
        "TRAINXRAY_LAUNCH_SAMPLE": str(launch_sample),
    }
    if torchseq is not None:
        env["TRAINXRAY_TORCHSEQ_LIB"] = str(torchseq)
    launcher = detect_launcher(command)
    if launcher:
        env["TRAINXRAY_LAUNCHER"] = "1"
    if auto_steps:
        env["TRAINXRAY_AUTO_STEPS"] = "1"
        env["TRAINXRAY_MARKERS"] = "1"
    if static_provenance:
        env["TRAINXRAY_STATIC_PROVENANCE"] = "1"
    if memory:
        env["TRAINXRAY_MEMORY"] = "1"
    nccl_plugin: dict[str, Any] = {"enabled": nccl}
    if nccl:
        from trainxray.nccl import build_nccl_profiler

        if env.get("NCCL_PROFILER_PLUGIN"):
            nccl_plugin["skipped"] = (
                "NCCL_PROFILER_PLUGIN already set: " + env["NCCL_PROFILER_PLUGIN"]
            )
            print(
                f"trainxray: not loading the NCCL profiler plugin; {nccl_plugin['skipped']}",
                file=sys.stderr,
            )
        else:
            plugin, reason = build_nccl_profiler()
            if plugin is None:
                nccl_plugin["skipped"] = reason
                print(
                    f"trainxray: NCCL profiler plugin unavailable: {reason}",
                    file=sys.stderr,
                )
            else:
                env["NCCL_PROFILER_PLUGIN"] = str(plugin)
                nccl_plugin["library"] = str(plugin)
    if graph_trace:
        if launch_stacks or provenance:
            raise ValueError(
                "--graph-trace records graphs, not kernel nodes; it cannot be combined "
                "with --launch-stacks or --provenance."
            )
        env["TRAINXRAY_GRAPH_TRACE"] = "1"
    # Always guard against torch.profiler taking over CUPTI (RFC X3).
    env["TRAINXRAY_GUARD_PROFILER"] = "1"
    # sitecustomize: step detection, provenance, profiler guard
    package_root = Path(__file__).resolve().parent
    env["PYTHONPATH"] = os.pathsep.join(
        part
        for part in (
            str(package_root / "_autoinject"),
            str(package_root.parent),  # keep trainxray importable in the target
            env.get("PYTHONPATH", ""),
        )
        if part
    )
    agent_process = None
    agent_info: dict[str, Any] = {}
    if agent == "auto":
        agent_process, agent_info = _start_agent(output, agent_http)
        env["TRAINXRAY_AGENT_SOCKET"] = agent_info["socket"]
        print(
            f"trainxray agent socket: {agent_info['socket']} "
            f"(trainxray trigger --socket {agent_info['socket']})",
            file=sys.stderr,
            flush=True,
        )
    elif agent is not None:
        env["TRAINXRAY_AGENT_SOCKET"] = agent
        agent_info = {"socket": agent, "managed": False}
    if mode == "flight":
        env["TRAINXRAY_RING_EVENTS"] = str(ring_events)
        env["TRAINXRAY_MAX_DUMPS"] = str(max_dumps)
        env["TRAINXRAY_BASELINE_STEP"] = str(baseline_step)
        env["TRAINXRAY_WINDOW_MS"] = str(window_ms)
    # The shim execs in place; children inherit the target PID and skip injection.
    shim = (
        "import os,sys,ctypes; "
        + (
            "libc=ctypes.CDLL(None,use_errno=True); "
            "result=libc.prctl(0x59616d61,os.getppid(),0,0,0); "
            "assert result==0, 'Cannot grant scoped CPU sampling permission'; "
            if layers
            else ""
        )
        + "os.environ['TRAINXRAY_TARGET_PID']=str(os.getpid()); "
        "os.execvpe(sys.argv[1],sys.argv[1:],os.environ)"
    )
    manifest: dict[str, Any] = {
        "command": command,
        "library": str(library),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "buffer_mb": buffer_mb,
        "buffers": buffers,
        "flush_ms": flush_ms,
        "mode": mode,
        "layers": layers,
        "operators": operators,
        "provenance": provenance,
        "launch_stacks": launch_stacks,
        "launch_sample": launch_sample if launch_stacks else None,
        "torchseq_build_issue": torchseq_reason or None,
        "agent": agent_info or None,
        "auto_steps": auto_steps,
        "static_provenance": static_provenance,
        "memory": memory,
        "graph_trace": graph_trace,
        "cpu_backend": None,
        "nccl_plugin": nccl_plugin,
        "device_metrics_period_ms": device_period_ms if device_metrics else None,
        "launcher": launcher,
        "provenance_schema_version": 2 if provenance else None,
        "execution_mode": "eager diagnostic" if operators else "workload default",
        "cpu_rate_hz": cpu_rate if layers else None,
        "returncode": None,
        "target_pid": None,
    }
    manifest_path = output / "capture.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    started = time.perf_counter()
    process: subprocess.Popen[bytes] | None = None
    sampler = None
    device_sampler = None
    if device_metrics:
        from trainxray.device_metrics import DeviceSampler, probe_hardware_profiling

        manifest["hardware_profiling"] = probe_hardware_profiling()
        device_sampler = DeviceSampler(output, device_period_ms / 1000).start()
        if device_sampler.error:
            manifest["device_metrics_error"] = device_sampler.error
    live_publisher = None
    cancelled: int | None = None
    cancel_started = 0.0

    def forward(signum, _frame):
        nonlocal cancelled, cancel_started
        if cancelled is None:
            cancelled, cancel_started = signum, time.monotonic()
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signum)
            except ProcessLookupError:
                pass

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    for sig in previous:
        signal.signal(sig, forward)
    try:
        process = subprocess.Popen(
            [sys.executable, "-c", shim, *command],
            env=env,
            start_new_session=True,
        )
        if layers and mode != "flight":
            from trainxray.cpu import CpuSampler
            from trainxray.cpu_backend import select_cpu_backend

            manifest["cpu_backend"] = select_cpu_backend(cpu_backend)

            sampler = CpuSampler(process.pid, output, rate=cpu_rate).start()
        manifest["target_pid"] = process.pid
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        if mode == "flight" and metrics is not None and metrics.backend != "none":
            try:
                from trainxray.tracking import LiveProfilePublisher

                live_publisher = LiveProfilePublisher(
                    output,
                    metrics,
                    run_name=metrics.name or output.name,
                    config={
                        "source": "cupti",
                        "mode": "flight",
                        "capture_dir": str(output),
                        "command": command,
                        "metrics_tags": list(metrics.tags),
                    },
                )
            except Exception as exc:
                print(
                    f"Warning: failed to start live metrics publisher ({metrics.backend}): {exc}",
                    file=sys.stderr,
                )
        next_live_flush = time.monotonic() + live_flush_s
        if cancelled is not None:
            forward(cancelled, None)
        while True:
            try:
                returncode = process.wait(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                if live_publisher is not None and time.monotonic() >= next_live_flush:
                    try:
                        live_publisher.poll()
                    except Exception as exc:
                        print(
                            f"Warning: live metrics poll failed: {exc}",
                            file=sys.stderr,
                        )
                    next_live_flush = time.monotonic() + live_flush_s
                if cancelled is not None and time.monotonic() - cancel_started >= 5:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        returncode = (
            128 + cancelled
            if cancelled is not None
            else (returncode if returncode >= 0 else 128 - returncode)
        )
    finally:
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        if cancelled is not None and process is not None:
            # A group can outlive its leader; cancellation covers descendants too.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if sampler is not None:
            sampler.stop()
        if device_sampler is not None:
            device_sampler.stop()
        if live_publisher is not None:
            try:
                live_publisher.close()
            except Exception as exc:
                print(
                    f"Warning: live metrics close failed: {exc}",
                    file=sys.stderr,
                )
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if agent_process is not None:
        _stop_agent(agent_process)
    manifest["returncode"] = returncode
    manifest["workload_wall_seconds"] = time.perf_counter() - started
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    from trainxray.cupti_report import export_capture

    summary = export_capture(output)
    summary["workload_returncode"] = returncode
    summary["valid_complete"] = bool(summary["valid_complete"] and returncode == 0)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"CUPTI capture: {output}", flush=True)
    if not summary["valid_complete"]:
        print(
            "Capture is incomplete/invalid; inspect summary.json health_issues.",
            file=sys.stderr,
        )
    if not summary.get("analysis_complete", True):
        print(
            "Requested detailed analysis is incomplete; inspect attribution/compiler_provenance health_issues.",
            file=sys.stderr,
        )
    if metrics is not None and metrics.backend != "none":
        try:
            from trainxray.tracking import publish_cupti_capture

            run_id = publish_cupti_capture(output, metrics)
            print(
                f"Metrics published ({metrics.backend}): project={metrics.project} run_id={run_id}",
                flush=True,
            )
        except Exception as exc:
            print(
                f"Warning: failed to publish CUPTI metrics ({metrics.backend}): {exc}",
                file=sys.stderr,
            )
    return returncode or (
        3
        if not summary["valid_complete"]
        else 4
        if not summary.get("analysis_complete", True)
        else 0
    )


def main() -> None:
    from trainxray.tracking import (
        add_metrics_cli_args,
        options_from_args,
        publish_profile_dir,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    diagnose_parser = actions.add_parser(
        "diagnose",
        help="Cross-rank diagnosis (L1-L4) over one or more capture directories (one per host)",
    )
    diagnose_parser.add_argument("directories", nargs="+", type=Path)
    diagnose_parser.add_argument(
        "--json", type=Path, default=None, help="Write the full result here"
    )
    diagnose_parser.add_argument(
        "--html", type=Path, default=None, help="Write a rank x step heatmap here"
    )
    trigger_parser = actions.add_parser(
        "trigger",
        help="Ask running flight-mode collectors (via the agent) to dump a Perfetto window",
    )
    trigger_parser.add_argument("--socket", default="@trainxray-agent")
    trigger_parser.add_argument("--pid", type=int, default=None)
    trigger_parser.add_argument("--reason", default="manual")
    agent_parser = actions.add_parser(
        "agent",
        help="Run a resident per-host agent (Prometheus /metrics, live detection)",
    )
    agent_parser.add_argument("--socket", default="@trainxray-agent")
    agent_parser.add_argument("--http", default=None)
    agent_parser.add_argument("--dir", type=Path, default=None)
    agent_parser.add_argument(
        "--ready-file", type=Path, default=None, help=argparse.SUPPRESS
    )
    build = actions.add_parser("build", help="Build the native injection library")
    build.add_argument("--sdk", type=Path)
    run = actions.add_parser(
        "capture", help="Run a workload with external CUPTI injection"
    )
    run.add_argument("--sdk", type=Path)
    run.add_argument("--output", type=Path)
    run.add_argument("--buffer-mb", type=int, default=2)
    run.add_argument("--buffers", type=int, default=8)
    run.add_argument("--flush-ms", type=int, default=1000)
    run.add_argument(
        "--layers",
        action="store_true",
        help="Collect aligned steps, phases and external CPU stacks",
    )
    run.add_argument(
        "--cpu-rate",
        type=float,
        default=10,
        help="External CPU stack samples per second (default: 10)",
    )
    run.add_argument(
        "--operators",
        action="store_true",
        help="Deep eager ATen/module diagnostics; disables train torch.compile and implies --layers",
    )
    run.add_argument(
        "--provenance",
        action="store_true",
        help="Compiled FX/Inductor source provenance; diagnostic recompilation, implies --layers",
    )
    run.add_argument(
        "--flight",
        action="store_const",
        const="flight",
        dest="mode",
        default="full",
        help="Use bounded online aggregation + anomaly-triggered flight recorder",
    )
    run.add_argument(
        "--launch-stacks",
        action="store_true",
        help="Record the launching Python stack of every kernel (CPU code line -> GPU time profile)",
    )
    run.add_argument(
        "--launch-sample",
        type=int,
        default=1,
        help="With --launch-stacks, walk the stack on every Nth top-level launch (default: 1)",
    )
    run.add_argument(
        "--window-ms",
        type=int,
        default=10_000,
        help="With --flight, GPU-time window for online kernel cluster summaries (0 disables)",
    )
    run.add_argument(
        "--auto-steps",
        action="store_true",
        help="Detect training steps and phases with no code changes (optimizer, "
        "autograd and module hooks injected via sitecustomize)",
    )
    run.add_argument(
        "--no-static-provenance",
        dest="static_provenance",
        action="store_false",
        help="Do not embed module/source origins in Inductor-generated code "
        "(compile-cache compatible; on by default, compile-time cost only)",
    )
    run.add_argument(
        "--no-device-metrics",
        dest="device_metrics",
        action="store_false",
        help="Do not poll NVML (clocks, power, temperature, utilization, throttle reasons)",
    )
    run.add_argument("--device-period-ms", type=int, default=100)
    run.add_argument(
        "--nccl",
        action="store_true",
        help="Load trainxray's NCCL profiler plugin: per-collective algorithm/protocol/bytes, "
        "enqueue-to-completion latency and cross-rank arrival order (who everyone waited for)",
    )
    run.add_argument(
        "--cpu-backend",
        choices=["auto", "pysample", "ebpf"],
        default="auto",
        help="CPU stack backend for --layers: ebpf (OpenTelemetry eBPF profiler; needs "
        "CAP_BPF+CAP_PERFMON) or pysample; auto picks ebpf only when every requirement holds",
    )
    run.add_argument(
        "--graph-trace",
        action="store_true",
        help="Record one span per CUDA Graph launch instead of per kernel node "
        "(cheaper for graph-replay workloads; kernels inside graphs are not itemized)",
    )
    run.add_argument(
        "--memory",
        action="store_true",
        help="Record CUDA caching-allocator history; snapshot at exit and on OOM (peak, "
        "fragmentation, allocation sites at the peak)",
    )
    run.add_argument(
        "--agent",
        default=None,
        metavar="auto|SOCKET",
        help="With --flight, stream online summaries to a trainxray agent: 'auto' starts "
        "one for this capture, otherwise a socket path or @abstract-name",
    )
    run.add_argument(
        "--agent-http",
        default=None,
        metavar="HOST:PORT",
        help="With --agent auto, serve /metrics and /status here (port 0 = any free port)",
    )
    run.add_argument("--ring-events", type=int, default=100_000)
    run.add_argument("--max-dumps", type=int, default=5)
    run.add_argument("--baseline-step", type=int, default=10)
    add_metrics_cli_args(run, default_backend="trackio")
    run.add_argument("command", nargs=argparse.REMAINDER)
    export = actions.add_parser("export", help="Re-export an existing raw capture")
    export.add_argument("capture_dir", type=Path)
    publish = actions.add_parser(
        "publish",
        help="Publish existing CUPTI capture or benchmark directories to Trackio/W&B",
    )
    publish.add_argument("directories", nargs="+", type=Path)
    add_metrics_cli_args(publish, default_backend="trackio")
    serve = actions.add_parser(
        "serve",
        help="Serve a capture directory locally for the flamegraph UI and 1-click Perfetto",
    )
    serve.add_argument("capture_dir", type=Path)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=0)
    serve.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    try:
        if args.action == "diagnose":
            from trainxray.distributed import (
                diagnose_directories,
                render_text,
                write_heatmap_html,
            )

            result = diagnose_directories([d.resolve() for d in args.directories])
            print(render_text(result))
            if args.html and result.get("present"):
                write_heatmap_html(result, args.html)
            if args.json:
                args.json.write_text(json.dumps(result, indent=2, default=list) + "\n")
            raise SystemExit(0 if result.get("present") else 1)
        if args.action == "trigger":
            from trainxray.agent import trigger_main

            forwarded = ["--socket", args.socket, "--reason", args.reason]
            if args.pid is not None:
                forwarded += ["--pid", str(args.pid)]
            raise SystemExit(trigger_main(forwarded))
        if args.action == "agent":
            from trainxray.agent import main as agent_main

            forwarded = ["--socket", args.socket]
            for flag, value in (
                ("--http", args.http),
                ("--dir", args.dir),
                ("--ready-file", args.ready_file),
            ):
                if value is not None:
                    forwarded += [flag, str(value)]
            raise SystemExit(agent_main(forwarded))
        if args.action == "build":
            print(build_collector(args.sdk))
        elif args.action == "capture":
            command = args.command[1:] if args.command[:1] == ["--"] else args.command
            output = args.output or Path.cwd() / "trainxray_runs" / datetime.now(
                timezone.utc
            ).strftime("%Y%m%dT%H%M%S%fZ")
            raise SystemExit(
                capture(
                    command,
                    output,
                    sdk=args.sdk,
                    buffer_mb=args.buffer_mb,
                    buffers=args.buffers,
                    flush_ms=args.flush_ms,
                    layers=args.layers,
                    cpu_rate=args.cpu_rate,
                    operators=args.operators,
                    provenance=args.provenance,
                    metrics=options_from_args(args),
                    mode=args.mode,
                    ring_events=args.ring_events,
                    max_dumps=args.max_dumps,
                    baseline_step=args.baseline_step,
                    launch_stacks=args.launch_stacks,
                    launch_sample=args.launch_sample,
                    window_ms=args.window_ms,
                    agent=args.agent,
                    agent_http=args.agent_http,
                    auto_steps=args.auto_steps,
                    static_provenance=args.static_provenance,
                    device_metrics=args.device_metrics,
                    device_period_ms=args.device_period_ms,
                    memory=args.memory,
                    graph_trace=args.graph_trace,
                    cpu_backend=args.cpu_backend,
                    nccl=args.nccl,
                )
            )
        elif args.action == "publish":
            options = options_from_args(args)
            if options.backend == "none":
                print("Metrics backend is 'none'; nothing to publish.", flush=True)
                return
            for directory in args.directories:
                run_id = publish_profile_dir(directory, options)
                print(
                    f"Published {directory} ({options.backend}): "
                    f"project={options.project} run_id={run_id}",
                    flush=True,
                )
        elif args.action == "serve":
            import functools
            import http.server
            import webbrowser

            directory = args.capture_dir.resolve()
            if not directory.is_dir():
                raise RuntimeError(f"Capture directory not found: {directory}")
            if (
                not (directory / "timeline.html").exists()
                and (directory / "trace.json").exists()
            ):
                from trainxray.perfetto_export import write_perfetto_trace
                from trainxray.timeline import write_timeline

                if not (directory / "trace.pftrace.gz").exists():
                    write_perfetto_trace(directory)
                write_timeline(directory)
            handler = functools.partial(
                http.server.SimpleHTTPRequestHandler, directory=str(directory)
            )
            server = http.server.ThreadingHTTPServer((args.host, args.port), handler)
            host, port = server.server_address[:2]
            url = f"http://{host}:{port}/timeline.html"
            print(f"Serving {directory} at {url}", flush=True)
            print("Press Ctrl+C to stop.", flush=True)
            if not args.no_browser:
                webbrowser.open(url)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
        else:
            from trainxray.cupti_report import export_capture

            summary = export_capture(args.capture_dir)
            print(args.capture_dir / "summary.json")
            raise SystemExit(
                3
                if not summary["valid_complete"]
                else 4
                if not summary.get("analysis_complete", True)
                else 0
            )
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"trainxray: {exc}\n")


if __name__ == "__main__":
    main()
