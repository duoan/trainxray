# trainxray

Full-stack training X-ray for PyTorch & CUDA: external CUPTI capture, bounded ring-buffer flight recorder, aligned CPU/GPU flamegraphs, compiled FX/Inductor provenance, and Perfetto export.

## Installation

Install with `uv` directly from GitHub:

```bash
uv add "git+https://github.com/duoan/trainxray.git"
```

Or with optional integrations:

```bash
uv add "trainxray[all] @ git+https://github.com/duoan/trainxray.git"
```

## Quick Start

### 1. Capture a training workload

```bash
# Low-overhead layered capture (steps/phases + CUDA activities + Python stacks)
trainxray capture --layers --cpu-rate 10 -- python train.py

# Bounded ring-buffer flight recorder with straggler-triggered dumps
trainxray capture --layers --flight -- python train.py

# Deep eager ATen/module attribution (disables torch.compile)
trainxray capture --operators -- python train.py

# Compiled FX/Inductor source provenance
trainxray capture --provenance -- python train.py
```

The CLI can also be invoked via `python -m trainxray` or `python -m trainxray.cupti`.

### 2. Inspect in the offline Flamegraph Workbench or Perfetto

Open the generated `timeline.html` directly in a browser, or serve a capture locally for 1-click handoff to `ui.perfetto.dev`:

```bash
trainxray serve trainxray_runs/<capture-dir>
```

Each export writes:
- `timeline.html`: standalone **GPU & CPU Flamegraph Workbench** (GPU Model → Kernel, CPU Python Stacks with GPU idle-gap filter, Host & CUDA API, Step A → B diff, and Timeline views).
- `trace.pftrace.gz`: compact native Perfetto binary protobuf with explicit track ordering, CPU→GPU launch flow arrows, GPU concurrency counters, and native `PerfSample` CPU callstacks.
- `trace.json`: Chrome/Perfetto JSON trace.
- `summary.json`: capture health, GPU busy/gap unions, synchronization wait/overlap, per-kernel p50/p99, and operator/module/compiler attribution.

### 3. Re-export or publish metrics

```bash
trainxray export trainxray_runs/<capture-dir>
trainxray publish --metrics-backend trackio trainxray_runs/<capture-dir>
```

## Training Loop Integration

`trainxray` hooks into a PyTorch training loop with zero CUDA overhead when capture is disabled:

```python
import os
from trainxray import TrainingTimeline, OperatorCapture, compile_with_provenance

timeline = TrainingTimeline(device)
operator_capture = OperatorCapture()

if os.environ.get("TRAINXRAY_PROVENANCE") == "1":
    model_loss = compile_with_provenance(model_loss, mode="reduce-overhead")

for step in range(num_steps):
    with timeline.step(step):
        with operator_capture.step(step):
            with timeline.phase("forward_loss"):
                loss = model_loss(batch)
            with timeline.phase("backward"):
                loss.backward()
            with timeline.phase("optimizer_step"):
                optimizer.step()
```

For standard `torch.profiler` traces, `trainxray.pytorch.training_profiler` wraps `torch.profiler.profile` with shape/memory/stack toggles and operator table export.

## Documentation

- [docs/CUPTI.md](docs/CUPTI.md): Native CUPTI collector architecture, flight recorder mode, clock calibration, health checks, and overhead numbers.
- [docs/ANALYSIS.md](docs/ANALYSIS.md): Deep `--operators` and `--provenance` attribution modes, evidence model, and limits.
