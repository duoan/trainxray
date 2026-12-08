import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from trainxray import semantics  # noqa: E402
from trainxray.autosteps import AutoSteps  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class Recorder:
    def __init__(self):
        self.events = []
        self.active = self.step_record = None
        self.step_phases = {}

    def begin_step(self, step):
        self.events.append(("begin", step))

    def phase(self, name):
        self.events.append(("phase", name))

    def end_step(self):
        self.events.append(("end",))

    def __exit__(self, *exc):
        self.events.append(("exit",))


@pytest.fixture
def auto(monkeypatch):
    monkeypatch.setattr(semantics, "_manual_timelines", 0)
    steps = AutoSteps(torch)
    steps.timeline = Recorder()
    steps._arm = lambda: None  # drive hooks by hand
    steps._disarm = lambda: None
    return steps


def test_step_sequence_with_accumulation(auto):
    opt = object()
    for _ in range(2):
        for _ in range(2):  # two micro-batches
            auto._on_forward(None, ())
            auto._on_backward_begin()
            auto._on_backward_end()
        auto._on_optimizer_pre(opt, (), {})
        auto._on_optimizer_post(opt, (), {})
    phases = [
        e[1] if e[0] != "end" else "|" for e in auto.timeline.events if e[0] != "begin"
    ]
    assert phases == [
        "forward",
        "backward",
        "gradient_processing",
        "forward",
        "backward",
        "gradient_processing",
        "optimizer",
        "|",
        "data",
        "forward",
        "backward",
        "gradient_processing",
        "forward",
        "backward",
        "gradient_processing",
        "optimizer",
        "|",
        "data",
    ]
    assert auto.counts["steps"] == 2 and auto.step == 2
    auto.close()  # trailing data-only step is dropped, then the timeline closes
    assert auto.timeline.step_record is None and auto.timeline.events[-1] == ("exit",)


def test_second_optimizer_does_not_split_step(auto):
    gen, disc = object(), object()
    auto._on_forward(None, ())
    auto._on_backward_begin()
    auto._on_backward_end()
    for opt in (gen, disc):
        auto._on_optimizer_pre(opt, (), {})
        auto._on_optimizer_post(opt, (), {})
    assert auto.counts["steps"] == 1 and auto.leader == id(gen)


def test_nested_backward_counts_once(auto):
    auto._on_forward(None, ())
    auto._on_backward_begin()
    auto._on_backward_begin()  # e.g. gradient penalty inside backward
    auto._on_backward_end()
    auto._on_backward_end()
    assert auto.counts["backwards"] == 1
    assert [
        e for e in auto.timeline.events if e == ("phase", "gradient_processing")
    ] == [("phase", "gradient_processing")]


def test_no_grad_forward_is_ignored(auto):
    with torch.no_grad():
        auto._on_forward(None, ())
    assert auto.counts["forwards"] == 0 and not auto.in_step


def test_manual_timeline_disables_auto(auto, monkeypatch):
    monkeypatch.setattr(semantics, "_manual_timelines", 1)
    auto._on_forward(None, ())
    assert auto.disabled and not auto.timeline.events


SCRIPT = r"""
import os, json, sys
import torch
del os.environ["TRAINXRAY_AUTO_STEPS"]  # hooks are installed; keep the timeline a no-op
from trainxray import autosteps
model = torch.nn.Linear(8, 8)
opt = torch.optim.SGD(model.parameters(), lr=0.1)
manual = len(sys.argv) > 1
if manual:
    from trainxray.semantics import TrainingTimeline
    TrainingTimeline(torch.device("cpu"))
for _ in range(5):
    model(torch.randn(4, 8)).sum().backward()
    opt.step()
print(json.dumps({"installed": autosteps._installed is not None,
                  "counts": autosteps._installed.counts if autosteps._installed else None,
                  "disabled": autosteps._installed.disabled if autosteps._installed else None}))
"""


def run_injected(tmp_path, *args):
    shadow = tmp_path / "shadow"
    shadow.mkdir()
    (shadow / "sitecustomize.py").write_text(
        "import os\nos.environ['SHADOW_RAN'] = '1'\n"
    )
    script = tmp_path / "train.py"
    script.write_text(SCRIPT + "print(os.environ.get('SHADOW_RAN'))\n")
    env = {
        **os.environ,
        "TRAINXRAY_AUTO_STEPS": "1",
        "PYTHONPATH": os.pathsep.join(
            [str(ROOT / "src/trainxray/_autoinject"), str(ROOT / "src"), str(shadow)]
        ),
    }
    out = subprocess.run(
        [sys.executable, str(script), *args],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    return json.loads(out[0]), out[1]


def test_injection_installs_after_torch_import_and_chains_sitecustomize(tmp_path):
    result, shadow_ran = run_injected(tmp_path)
    assert result["installed"] and not result["disabled"]
    assert result["counts"]["optimizer_steps"] == 5 and result["counts"]["steps"] == 5
    assert result["counts"]["forwards"] == 5 and result["counts"]["backwards"] == 5
    assert shadow_ran == "1"


def test_injection_defers_to_manual_timeline(tmp_path):
    result, _ = run_injected(tmp_path, "manual")
    assert result["disabled"] and result["counts"]["steps"] == 0


@pytest.mark.slow
def test_gpu_auto_steps_detect_stall_without_code_changes(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    output = tmp_path / "auto"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "trainxray",
            "capture",
            "--flight",
            "--auto-steps",
            "--metrics-backend",
            "none",
            "--output",
            str(output),
            "--",
            sys.executable,
            str(ROOT / "examples" / "plain_train.py"),
            "--steps",
            "60",
            "--accumulate",
            "2",
            "--stall-step",
            "40",
            "--eval-every",
            "10",
        ],
        cwd=ROOT,
        check=True,
    )
    rows = [
        json.loads(line)
        for line in next(output.glob("steps-*.jsonl")).read_text().splitlines()
    ]
    assert [r["step"] for r in rows] == list(range(60))
    assert all(r["source"] == "auto" for r in rows)
    stalled = rows[40]
    assert stalled["is_straggler"]
    assert max(stalled["phases"], key=stalled["phases"].get) == "data"
    assert stalled["phases"]["data"] > 70


GUARD_SCRIPT = r"""
import torch
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
    torch.ones(4).sum()
print(sorted(a.name for a in p.profiler.kineto_activities))
"""


def test_profiler_guard_strips_cuda_activity(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable: Kineto would not request CUDA activity")
    script = tmp_path / "prof.py"
    script.write_text(GUARD_SCRIPT)
    env = {
        **os.environ,
        "TRAINXRAY_GUARD_PROFILER": "1",
        "TRAINXRAY_DIR": str(tmp_path),
        "PYTHONPATH": os.pathsep.join(
            [str(ROOT / "src/trainxray/_autoinject"), str(ROOT / "src")]
        ),
    }
    result = subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines()[-1] == "['CPU']"  # only CUDA was removed
    assert "CUDA activity disabled" in result.stderr
    (conflicts,) = list(tmp_path.glob("conflicts-*.jsonl"))
    assert (
        json.loads(conflicts.read_text().splitlines()[0])["kind"]
        == "kineto_cuda_disabled"
    )
