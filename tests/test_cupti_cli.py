"""External capture CLI must reject unsafe/inconsistent runs explicitly."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from trainxray.trace_format import expand_operator_references

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    cli_args = list(args)
    if cli_args and cli_args[0] == "capture" and "--metrics-backend" not in cli_args:
        cli_args = ["capture", "--metrics-backend", "none", *cli_args[1:]]
    return subprocess.run(
        [sys.executable, "-m", "trainxray.cupti", *cli_args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )


def test_capture_rejects_existing_output_before_launching_workload(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    marker = tmp_path / "launched"
    result = run_cli(
        "capture",
        "--output",
        str(output),
        "--",
        sys.executable,
        "-c",
        f"from pathlib import Path; Path({str(marker)!r}).touch()",
    )
    assert result.returncode != 0
    assert "already exists" in result.stderr
    assert not marker.exists()


def test_capture_rejects_unbounded_buffer_configuration(tmp_path):
    output = tmp_path / "capture"
    result = run_cli(
        "capture",
        "--output",
        str(output),
        "--buffers",
        "1000000",
        "--",
        sys.executable,
        "-c",
        "pass",
    )
    assert result.returncode != 0
    assert "buffers" in result.stderr.lower()
    assert not output.exists()


@pytest.fixture
def native_sdk():
    from trainxray.cupti import discover_sdk

    if shutil.which("g++") is None:
        pytest.skip("g++ unavailable")
    try:
        return discover_sdk()
    except RuntimeError as exc:
        pytest.skip(str(exc))


def test_capture_preserves_workload_failure_and_marks_trace_invalid(
    tmp_path, native_sdk
):
    output = tmp_path / "failed"
    result = run_cli(
        "capture",
        "--output",
        str(output),
        "--",
        sys.executable,
        "-c",
        "raise SystemExit(7)",
    )
    assert result.returncode == 7, result.stdout + result.stderr
    manifest = json.loads((output / "capture.json").read_text())
    assert manifest["returncode"] == 7
    summary = json.loads((output / "summary.json").read_text())
    assert not summary["valid_complete"]


def test_capture_does_not_silently_accept_a_cpu_only_run(tmp_path, native_sdk):
    output = tmp_path / "cpu-only"
    result = run_cli(
        "capture",
        "--output",
        str(output),
        "--",
        sys.executable,
        "-c",
        "print('cpu only')",
    )
    assert result.returncode == 3, result.stdout + result.stderr
    summary = json.loads((output / "summary.json").read_text())
    assert summary["gpu_activity_present"] is False
    assert summary["valid_complete"] is False


def test_gpu_capture_writes_live_records_and_validates_complete_trace(
    tmp_path, native_sdk
):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    output = tmp_path / "gpu-live"
    code = """import time
import torch
x = torch.ones(128, 128, device='cuda')
y = x @ x
torch.cuda.synchronize()
time.sleep(1.5)
x.add_(1)
torch.cuda.synchronize()
"""
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "trainxray.cupti",
            "capture",
            "--metrics-backend",
            "none",
            "--flush-ms",
            "100",
            "--output",
            str(output),
            "--",
            sys.executable,
            "-c",
            code,
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    live = False
    try:
        deadline = time.monotonic() + 45
        while process.poll() is None and time.monotonic() < deadline:
            for path in output.glob("status-*.json"):
                status = json.loads(path.read_text())
                if (
                    status.get("records_written", 0) > 0
                    and status.get("finished") is False
                ):
                    live = True
            if live:
                break
            time.sleep(0.05)
        stdout, stderr = process.communicate(timeout=45)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    assert process.returncode == 0, stdout + stderr
    assert live, "collector must flush before target process exit"
    summary = json.loads((output / "summary.json").read_text())
    assert summary["valid_complete"] is True, summary
    assert summary["gpu_activity_present"] is True
    trace = json.loads((output / "trace.json").read_text())
    assert any(e.get("cat") == "kernel" for e in trace["traceEvents"])


def test_capture_forwards_sigterm_and_reaps_its_workload(tmp_path, native_sdk):
    import signal

    output = tmp_path / "cancelled"
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "trainxray.cupti",
            "capture",
            "--metrics-backend",
            "none",
            "--output",
            str(output),
            "--",
            sys.executable,
            "-c",
            "import time; time.sleep(30)",
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    target_pid = None
    try:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            manifest_path = output / "capture.json"
            if manifest_path.exists():
                try:
                    target_pid = json.loads(manifest_path.read_text()).get("target_pid")
                except json.JSONDecodeError:
                    pass
                if target_pid:
                    break
            time.sleep(0.02)
        assert target_pid is not None
        process.terminate()
        stdout, stderr = process.communicate(timeout=15)
        assert process.returncode == 143, stdout + stderr
        with pytest.raises(ProcessLookupError):
            os.kill(target_pid, 0)
        assert json.loads((output / "capture.json").read_text())["returncode"] == 143
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if target_pid:
            try:
                os.killpg(target_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_aligned_capture_has_real_cpu_gpu_phase_boundaries(tmp_path, native_sdk):
    from trainxray.cpu import discover_py_spy

    try:
        discover_py_spy()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    output = tmp_path / "aligned"
    result = run_cli(
        "capture",
        "--layers",
        "--output",
        str(output),
        "--",
        sys.executable,
        "-c",
        "import time,torch; from trainxray.semantics import TrainingTimeline; "
        "torch.cuda.init(); "
        'exec(\'with TrainingTimeline("cuda:0") as t:\\n '
        't.begin_step(0)\\n t.phase("forward")\\n '
        'x=torch.ones(1024,device="cuda")\\n time.sleep(.4)\\n '
        't.phase("optimizer")\\n x.add_(1)\\n t.end_step()\'); '
        "torch.cuda.synchronize()",
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads((output / "summary.json").read_text())
    assert summary["valid_complete"]
    assert summary["layers"]["health_issues"] == []
    trace = json.loads((output / "trace.json").read_text())["traceEvents"]
    expand_operator_references(trace)
    categories = {event.get("cat") for event in trace}
    assert {
        "step",
        "gpu_step",
        "phase",
        "gpu_phase",
        "kernel",
        "cpu_stack",
    } <= categories
    assert (output / "timeline.html").is_file()


def test_detailed_modes_are_mutually_exclusive(tmp_path):
    result = run_cli(
        "capture",
        "--operators",
        "--provenance",
        "--output",
        str(tmp_path / "bad"),
        "--",
        sys.executable,
        "-c",
        "pass",
    )
    assert result.returncode != 0
    assert "separate diagnostic modes" in result.stderr
    assert not (tmp_path / "bad").exists()


def test_real_eager_operator_capture_records_backward_module_and_kernel_identity(
    tmp_path, native_sdk
):
    output = tmp_path / "operators"
    source = """
import torch
from trainxray.operators import OperatorCapture
model=torch.nn.Sequential(torch.nn.Linear(16,16),torch.nn.ReLU()).cuda()
x=torch.ones(4,16,device="cuda",requires_grad=True)
with OperatorCapture(model,"cuda:0") as capture:
    model(x).sum().backward()
    capture.step()
torch.cuda.synchronize()
"""
    result = run_cli(
        "capture",
        "--operators",
        "--output",
        str(output),
        "--",
        sys.executable,
        "-c",
        source,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads((output / "summary.json").read_text())
    assert summary["attribution"]["complete"]
    assert summary["analysis_complete"]
    assert summary["attribution"]["matched_kernel_count"] > 0
    trace = json.loads((output / "trace.json").read_text())["traceEvents"]
    expand_operator_references(trace)
    kernels = [
        event
        for event in trace
        if event.get("cat") == "kernel" and event["args"].get("operator")
    ]
    assert any(
        event["args"]["operator"].get("autograd_node")
        and event["args"]["operator"]["module_path"] == "0"
        for event in kernels
    )
    assert all(
        len(event["args"]["grid"]) == 3 and len(event["args"]["block"]) == 3
        for event in kernels
    )
    assert all(
        event["args"]["confidence"] == "exact" and event["args"]["raw_name"]
        for event in kernels
    )


def test_compiled_graph_replay_retains_generated_gemm_source(tmp_path, native_sdk):
    output = tmp_path / "compiled-graph"
    source = """
import torch
from trainxray.compiler import compile_with_provenance
model=torch.nn.Sequential(torch.nn.Linear(16,32),torch.nn.ReLU(),torch.nn.Linear(32,8)).cuda().eval()
x=torch.ones(4,16,device="cuda")
compiled=compile_with_provenance(model,"reduce-overhead")
with torch.no_grad():
    for index in range(5):
        torch.compiler.cudagraph_mark_step_begin()
        result=compiled(x)
        del result
torch.cuda.synchronize()
"""
    result = run_cli(
        "capture",
        "--provenance",
        "--output",
        str(output),
        "--",
        sys.executable,
        "-c",
        source,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads((output / "summary.json").read_text())
    assert summary["valid_complete"] and summary["analysis_complete"]
    coverage = summary["attribution"]["coverage"]
    assert coverage["graph_node_source_kernel_count"] > 0
    events = json.loads((output / "trace.json").read_text())["traceEvents"]
    expand_operator_references(events)
    replay = [
        event
        for event in events
        if event.get("cat") == "kernel"
        and event["args"].get("confidence") == "graph_node_source"
    ]
    assert replay
    assert any(
        event["args"]["operator"].get("execution") == "compiled fused launch"
        for event in replay
    )
    assert all(
        event["args"]["operator"]["generated_source"]["filename"].endswith(".py")
        for event in replay
    )
    assert all(event["args"]["operator"]["captured_in_cuda_graph"] for event in replay)
    assert all(event["args"]["graph_node_id"] > 0 for event in replay)


def test_compiled_backward_preserves_creating_module_with_graph_replay(
    tmp_path, native_sdk
):
    output = tmp_path / "compiled-backward"
    source = """
import torch
from trainxray.compiler import compile_with_provenance
class Loss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model=torch.nn.Sequential(torch.nn.Linear(16,32),torch.nn.ReLU(),torch.nn.Linear(32,8))
    def forward(self,x):
        return self.model(x).sum()
model=Loss().cuda()
x=torch.ones(4,16,device="cuda")
compiled=compile_with_provenance(model,"reduce-overhead")
from trainxray.semantics import TrainingTimeline
optimizer=torch.optim.SGD(model.parameters(),lr=.01)
with TrainingTimeline("cuda:0") as timeline:
    for index in range(4):
        timeline.begin_step(index)
        timeline.phase("forward_loss")
        torch.compiler.cudagraph_mark_step_begin()
        loss=compiled(x)
        timeline.phase("backward")
        loss.backward()
        timeline.phase("optimizer")
        optimizer.step()
        model.zero_grad(set_to_none=True)
        timeline.end_step()
        del loss
torch.cuda.synchronize()
"""
    result = run_cli(
        "capture",
        "--provenance",
        "--output",
        str(output),
        "--",
        sys.executable,
        "-c",
        source,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads((output / "summary.json").read_text())
    assert summary["analysis_complete"]
    trace = json.loads((output / "trace.json").read_text())["traceEvents"]
    expand_operator_references(trace)
    backward = [
        event
        for event in trace
        if event.get("cat") == "kernel"
        and any(
            "backward" in identity
            for identity in event["args"].get("operator", {}).get("aot_id", [])
        )
        and event["args"]["operator"]["name"] == "aten::mm"
    ]
    assert backward
    assert {event["args"]["operator"]["module_path"] for event in backward} == {
        "0",
        "2",
    }
    assert all(
        event["args"]["operator"]["source_status"] == "authoritative_codegen_origin"
        for event in backward
    )
    assert any(
        event["args"].get("confidence") == "graph_node_source" for event in backward
    )
    host = [
        event
        for event in trace
        if event.get("cat") == "kernel"
        and event["args"].get("operator", {}).get("execution") == "eager host phase"
    ]
    assert any(event["args"]["operator"]["phase"] == "optimizer" for event in host)
    assert all(event["args"]["confidence"] == "exact" for event in host)
