# trainxray

Full-stack training X-ray for PyTorch & CUDA: external CUPTI capture, bounded ring-buffer flight recorder, aligned CPU/GPU flamegraphs, compiled FX/Inductor provenance, and Perfetto export.

## Installation

Install with `uv` directly from GitHub:

```bash
uv add "git+https://github.com/duoan/trainxray.git"
```

Or with optional integrations (`torch`, `trackio`, `wandb`):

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

# Python code line -> GPU kernel time profile (eager and torch.compile/CUDA Graphs)
trainxray capture --launch-stacks -- python train.py
```

`--launch-stacks` records the launching thread's Python stack inside the CUPTI launch callback (in-process, no root, no GIL). CUDA Graph kernels inherit the stack from graph capture, so the steady-state cost of a replayed step is close to zero. It writes `gpu_launch.folded` (flamegraph.pl / speedscope), `gpu_launch.pb.gz` (pprof; works with Pyroscope, Parca and `go tool pprof`), and `summary.json["launch_stacks"]`, which reports coverage per join source and the top user lines / Inductor call sites. Eager backward kernels are joined to the forward line that created their autograd node (`[backward] file:line`) through a small helper built against the installed PyTorch. Measured overhead is indistinguishable from plain CUPTI capture (RTX 5070 Ti: compiled +0.83%, eager +1.19%; see `benchmarks/overhead.py`). Current limitation: CPython 3.10 only.

The CLI can also be invoked via `python -m trainxray` or `python -m trainxray.cupti`. When running inside a `uv` project, wrap the outer CLI (`uv run trainxray capture ... -- python train.py`) rather than placing `uv run` after `--`, because `CUDA_INJECTION64_PATH` injects into the immediate target PID and skips launcher children.

### 2. Inspect in the offline Flamegraph Workbench or Perfetto

Open the generated `timeline.html` directly in a browser, or serve a capture locally for 1-click handoff to `ui.perfetto.dev`:

```bash
trainxray serve trainxray_runs/<capture-dir>
```

Each export writes:
- `timeline.html`: standalone **GPU & CPU Flamegraph Workbench** (GPU Model → Kernel, CPU Python Stacks with GPU idle-gap filter, Host & CUDA API, Step A → B diff, Split, and Timeline views).
- `trace.pftrace.gz`: compact native Perfetto binary protobuf with explicit track ordering, CPU→GPU launch flow arrows, GPU concurrency counters, and native `PerfSample` CPU callstacks.
- `trace.json`: Chrome/Perfetto JSON trace.
- `summary.json`: capture health, GPU busy/gap unions, synchronization wait/overlap, per-kernel p50/p99 + KDE drift, and operator/module/compiler attribution.

### 3. Re-export or publish metrics

```bash
trainxray export trainxray_runs/<capture-dir>
trainxray publish --metrics-backend trackio trainxray_runs/<capture-dir>
```

## Training Loop Integration

`trainxray` hooks into a PyTorch training loop with zero CUDA overhead when capture is disabled:

```python
import os
import torch
from trainxray import OperatorCapture, TrainingTimeline, compile_with_provenance

is_operators = os.environ.get("TRAINXRAY_OPERATORS") == "1"
is_provenance = os.environ.get("TRAINXRAY_PROVENANCE") == "1"

if is_provenance:
    train_step_mod = compile_with_provenance(loss_module, mode="reduce-overhead")
elif not is_operators:
    train_step_mod = torch.compile(loss_module, mode="reduce-overhead")
else:
    train_step_mod = loss_module

with (
    TrainingTimeline(device) as timeline,
    OperatorCapture(loss_module, device) as operator_capture,
):
    for step in range(num_steps):
        timeline.begin_step(step)
        timeline.phase("data_to_device")
        x, y = cpu_x.to(device, non_blocking=True), cpu_y.to(device, non_blocking=True)

        timeline.phase("forward_loss")
        if not is_operators:
            torch.compiler.cudagraph_mark_step_begin()
        loss = train_step_mod(x, y)

        timeline.phase("backward")
        loss.backward()

        timeline.phase("gradient_processing")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        timeline.phase("optimizer")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        operator_capture.step()
        timeline.end_step()

torch.cuda.synchronize(device)
```

For standard `torch.profiler` traces, `trainxray.pytorch.training_profiler` wraps `torch.profiler.profile` with shape/memory/stack toggles and operator table export.

## Demo Model & Example (`examples/train_transformer.py`)

[examples/train_transformer.py](examples/train_transformer.py) is a self-contained, zero-download PyTorch decoder-only Transformer (`MiniGPT`: `RMSNorm`, causal `F.scaled_dot_product_attention`, `SwiGLUMLP`, and fused `AdamW`, wrapped in `CausalLMLoss`) using deterministic synthetic token batches. See [examples/README.md](examples/README.md) for all flags.

```bash
# Run standalone (zero profiling overhead)
uv run python examples/train_transformer.py --steps 10

# 1. Layered capture (compiled reduce-overhead + GPU markers + 20 Hz py-spy stacks)
uv run trainxray capture --layers --cpu-rate 20 --metrics-backend none \
  --output trainxray_runs/demo-layers -- python examples/train_transformer.py --steps 20

# 2. Deep eager module & ATen operator attribution
uv run trainxray capture --operators --cpu-rate 20 --metrics-backend none \
  --output trainxray_runs/demo-operators -- python examples/train_transformer.py --steps 8

# 3. Compiled FX/Inductor & CUDA graph provenance
uv run trainxray capture --provenance --cpu-rate 20 --metrics-backend none \
  --output trainxray_runs/demo-provenance -- python examples/train_transformer.py --steps 8

# 4. Bounded flight recorder with straggler-triggered dumps (80 ms stall on step 60)
uv run trainxray capture --layers --flight --baseline-step 8 --metrics-backend none \
  --output trainxray_runs/demo-flight -- python examples/train_transformer.py --steps 65 --inject-stall-step 60 --stall-ms 80 --log-every 100
```

## Tracing Results & Workbench Showcase

All results and screenshots below were captured from [examples/train_transformer.py](examples/train_transformer.py) (`MiniGPT`, `23,599,616` parameters, `6` layers, `d_model=512`, `8` heads, `vocab_size=4096`, batch `16 x 256`, `bfloat16` AMP, fused `AdamW`) on a single **NVIDIA GeForce RTX 5070 Ti** (driver `595.99.02`, CUDA/CUPTI `13.0`, PyTorch `2.14.1+cu130`).

### Workbench Views

**1. Dual Flamegraph Workbench (`--operators`, steady-state Steps 1–7)** — GPU Model → Kernel hierarchy (`100.00%` source coverage across `4,810` kernels) paired with sampled CPU Python stacks and the interactive Frame Inspector (`Backward -> model -> blocks -> 3 -> attn`, `qkv_proj` / `out_proj` breakdown, direct CUPTI correlation):

![GPU and CPU Flamegraph Workbench](docs/images/flamegraph-workbench.png)

**2. Aligned CPU/GPU Timeline (`--layers`, Step 5 zoom)** — Synchronized CPU submission vs. GPU stream step/phase lanes, `cudaStreamSynchronize` (`28.1 ms`) triggered by host `.item()` logging, `GPU 0 · stream 7` CUDA kernels, and `py-spy` stack samples:

![Aligned CPU and GPU Timeline View](docs/images/timeline-view.png)

**3. Split View with Compiled Provenance (`--provenance`, Step 3)** — Compiled GPU Model → Kernel flamegraph (`99.78%` source coverage across `12,927` kernels), Host Dispatch & CUDA API flamegraph, synchronized timeline, and `Graph capture source` inspector for CUDA Graph-replayed `blocks.1.attn.qkv_proj` (`aten::mm`):

![Split Flamegraph and Timeline View with Compiled Provenance](docs/images/split-view.png)

### Capture Modes & Artifact Sizes

Every run completed with `valid_complete: true`, `analysis_complete: true`, `0` dropped CUPTI records, `0` buffer starvation, and `0` parse errors:

| Mode | Workload | Wall Time | Captured Events | GPU Kernels | GPU Busy Union / Span | `trace.json` | `trace.pftrace.gz` | `timeline.html` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `--layers` (`--cpu-rate 20`) | 20 steps, compiled (`reduce-overhead`) | `3.98 s` | `35,522` | `5,576` | `189.30 ms` / `1,812.06 ms` (`10.45%`) | `14.11 MB` | `522.09 KB` | `1.38 MB` |
| `--operators` (`--cpu-rate 20`) | 8 steps, eager diagnostic | `2.52 s` | `94,115` | `4,810` | `97.98 ms` / `1,344.38 ms` (`7.29%`) | `71.10 MB` | `1.61 MB` | `4.20 MB` |
| `--provenance` (`--cpu-rate 20`) | 8 steps, compiled (`reduce-overhead`) | `8.93 s` | `279,603` | `12,927` | `528.65 ms` / `6,977.91 ms` (`7.58%`) | `177.08 MB` | `3.11 MB` (~57× smaller) | `7.92 MB` |
| `--layers --flight` | 65 steps, compiled + stall on step 60 | `4.01 s` | `106,302` (seen) | `6,120` (online) | `607.23 ms` / `2,162.19 ms` (`28.08%`) | `31.27 MB` | `1.13 MB` | `2.48 MB` |

> Whole-span busy percentage above includes initial `torch.compile` / startup idle gaps; inside steady-state Steps 1–19 of `--layers`, GPU busy union is `176.2 ms` over `220.40 ms` (`80.0%` active stream span). GPU busy union measures non-empty device activity intervals, not SM occupancy or hardware utilization.

### Step & Phase Timeline Metrics (`--layers`)

- **Step 0 compilation outlier vs. steady state**: Step 0 took `812.51 ms` CPU (`812.43 ms` GPU span, `9.45 ms` GPU busy) during initial Inductor + CUDA Graph capture. Across steady-state Steps 1–19, CPU step submission median was **`2.45 ms`** (`1.97–47.14 ms`, with spikes on `--log-every 5` `.item()` sync steps), while GPU step execution median was **`9.44 ms`** (`9.26 ms` GPU busy union, `272` kernels/step).
- **Clock alignment & CPU sampling**: `5` CUPTI/realtime clock anchors (`180 ns` max bracket uncertainty, `71 ns` offset range). `py-spy` (`20 Hz`) ran `80` attempts with `69` successful dumps (`135` Python thread stack samples) and `11` startup/teardown errors.
- **Synchronization & internal gaps**: `713` synchronization intervals totaled `279.38 ms` wait, of which **`274.31 ms`** overlapped useful GPU work (`5.08 ms` unoverlapped). Across `5,802` internal GPU gaps totaling `1,622.76 ms` (max `771.42 ms` during compilation), steady-state Steps 1–19 had `5,321` gaps totaling `44.19 ms` (median `0.1 µs`, max `19.28 ms`).

Steady-state per-phase breakdown (Steps 1–19 medians in `demo-layers`):

| Phase | CPU Submission (median) | GPU Stream Span (median) | GPU Busy Union (median) | GPU Kernels / Step |
| --- | --- | --- | --- | --- |
| `data_to_device` | `0.166 ms` | `0.009 ms` | `0.003 ms` | `0` |
| `forward_loss` | `0.380 ms` | `2.613 ms` | `2.591 ms` | `92` |
| `backward` | `0.996 ms` | `5.590 ms` | `5.472 ms` | `168` |
| `gradient_processing` | `0.330 ms` | `0.331 ms` | `0.325 ms` | `10` |
| `optimizer` | `0.190 ms` | `0.869 ms` | `0.865 ms` | `2` |
| `logging_eval_checkpoint` (`n=4`) | `32.744 ms` | `0.068 ms` | `0.001 ms` | `0` |

### Top GPU Kernel Hotspots & Temporal Drift (`--layers`)

| Kernel (`describe_kernel` / raw family) | Count | Summed GPU | p50 | p99 | Wasserstein Drift |
| --- | --- | --- | --- | --- | --- |
| `BF16 GEMM (ReLU-named variant)` (`cutlass_80_tensorop_bf16...`, tile variant 1) | `589` | `38.100 ms` | `0.0677 ms` | `0.1924 ms` | `0.0029` |
| `BF16 GEMM (ReLU-named variant)` (`cutlass_80_tensorop_bf16...`, tile variant 2) | `589` | `37.760 ms` | `0.0669 ms` | `0.1848 ms` | `0.0032` |
| `BF16 GEMM (ReLU-named variant)` (`cutlass_80_tensorop_bf16...`, tile variant 3) | `475` | `35.305 ms` | `0.0688 ms` | `0.1913 ms` | `0.0218` |
| `multi_tensor_apply_kernel<FusedAdamMathFunctor...>` (fused `AdamW`) | `20` | `17.279 ms` | `0.8640 ms` | `0.8675 ms` | `0.0017` |
| `pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel` | `114` | `7.536 ms` | `0.0661 ms` | `0.0669 ms` | `0.0024` |
| `Triton fused Multiply` (`triton_poi_fused__unsafe_view_mul_silu_silu_backward_view_6`) | `114` | `5.208 ms` | `0.0456 ms` | `0.0475 ms` | `0.0056` |
| `multi_tensor_apply_kernel<BinaryOpScalarTensorFunctor...>` (grad norm scaling) | `20` | `4.237 ms` | `0.2118 ms` | `0.2163 ms` | `0.0055` |
| `BF16 GEMM (ReLU-named variant)` (`cutlass_80_tensorop_bf16...`, tile variant 4) | `114` | `3.130 ms` | `0.0274 ms` | `0.0280 ms` | `0.0055` |
| `pytorch_flash::flash_fwd_kernel` | `114` | `2.896 ms` | `0.0252 ms` | `0.0269 ms` | `0.0031` |
| `Triton fused Add + Multiply` (`triton_per_fused...rsqrt_8`, RMSNorm) | `209` | `2.829 ms` | `0.0138 ms` | `0.0172 ms` | `0.0113` |

*(Note: `cutlass_80_tensorop_bf16_s16816gemm_relu_bf16...` is a vendor CUTLASS kernel name serving plain `aten::mm` projections in `MiniGPT`, not an activation in the model.)*

### Deep Module & Operator Attribution (`--operators`)

`OperatorCapture` recorded `8,824` eager ATen operator calls (`4,570` launching GPU kernels) across `8` steps:
- **Kernel attribution coverage**: **`100.00%`** (`4,810 / 4,810` kernels) matched via direct CUPTI external correlation; **`89.81%`** (`4,320 / 4,810` kernels) carried exact forward/backward `nn.Module` ownership (`490` optimizer/gradient-clipping kernels outside model modules).

Top attributed operator groups (ranked by attributed GPU interval-union duration):

| Operator | Module Path (`Type`) | Calls | Kernels | GPU Busy Union | Logical Tensor Footprint | Est. GEMM TFLOP/s |
| --- | --- | --- | --- | --- | --- | --- |
| `aten::_fused_adamw_` | — (optimizer) | `8` | `8` | `6.935 ms` | `3,020.8 MB` | — |
| `aten::mm` | `model.lm_head` (`Linear`) | `24` | `24` | `4.621 ms` | `1,006.6 MB` | `89.22` |
| `aten::add` | — (grad / residual) | `256` | `256` | `2.489 ms` | `6,241.1 MB` | — |
| `aten::_to_copy` | `<root>` (`CausalLMLoss`) | `16` | `16` | `1.980 ms` | `1,610.6 MB` | — |
| `aten::mm` | `model.blocks.4.attn.qkv_proj` (`Linear`) | `24` | `24` | `1.764 ms` | `440.4 MB` | `87.64` |
| `aten::mm` | `model.blocks.1.attn.qkv_proj` (`Linear`) | `24` | `24` | `1.763 ms` | `440.4 MB` | `87.70` |
| `aten::mm` | `model.blocks.5.attn.qkv_proj` (`Linear`) | `24` | `24` | `1.762 ms` | `440.4 MB` | `87.74` |
| `aten::_foreach_mul_` | — (grad clipping) | `8` | `8` | `1.762 ms` | `755.2 MB` | — |

*(Logical tensor bytes are input/output tensor size estimates, not measured DRAM bandwidth; dense GEMM TFLOP/s is derived from attributed GPU interval unions.)*

### Compiled FX/Inductor & CUDA Graph Provenance (`--provenance`)

- **Coverage**: **`99.78%`** (`12,898 / 12,927` GPU kernels) have recorded operation/source lineage (`11,099` direct runtime correlations + `1,799` CUDA Graph replay nodes via `graph_node_source`; `29` remain explicitly unassigned).
- **Compiler artifacts**: `299` captured FX graph nodes, `30` unique Inductor origin symbols, and `4,724` symbol-matched kernels across compiled forward and backward graphs.
- **Example fused Inductor Triton kernels** mapped back to FX/ATen ops & modules:
  - `inductor::triton_per_fused_embedding_dense_backward_sum_view_17` (`1,256` kernels, `56.398 ms` GPU union, `graph_node_source: true`)
  - `inductor::triton_poi_fused__unsafe_view_mul_silu_silu_backward_view_6` (`672` kernels, `34.829 ms`, SwiGLU backward)
  - `inductor::triton_poi_fused__unsafe_view_mul_silu_7` (`672` kernels, `33.009 ms`, SwiGLU forward)
  - `inductor::triton_poi_fused__to_copy_t_9` (`lm_head`, `632` kernels, `26.385 ms`)
  - `inductor::triton_poi_fused__to_copy_t_3` (`blocks.0.attn.qkv_proj`, `632` kernels, `24.197 ms`)

### Flight Recorder & Straggler Detection (`--layers --flight`)

With `--baseline-step 8` and a simulated `80 ms` CPU data-loading stall injected at step `60` across a `65`-step run:
- **Online step statistics**: `65` steps tracked online with median **`9.302 ms`** (`MAD = 0.023 ms`).
- **Triggered ring-buffer dumps (`dumps_written: 2`)**:
  1. `dump_index: 0` (`reason: "baseline"`, `step: 8`, `1,077` events)
  2. `dump_index: 1` (`reason: "straggler"`, `step: 60`, `85,142` events) — Step `60` spiked to **`86.191 ms`**, with phase breakdown isolating **`data_to_device: 80.818 ms`** (`forward_loss: 0.722 ms`, `backward: 3.777 ms`, `gradient_processing: 0.459 ms`, `optimizer: 0.270 ms`).

### Always-on windowed kernel summaries (`--flight --window-ms`)

In flight mode the native collector clusters every `(device, stream, kernel)` group in each GPU-time window online, using ARGUS-style log-KDE valley clustering. It writes only `(count, p50, p99)` per mode to `windows-PID.jsonl`, never the raw kernels. At export, each window is compared with the group's pooled mixture using Wasserstein-1 on rebuilt log-normal mixtures. Only slowdowns are flagged, and windows are ranked by excess GPU time. The same algorithm runs offline over full captures (`summary.json["kernel_windows"]`); tests check that the native and Python clustering agree exactly.

Fail-slow demo: 16 SMs are pinned by a co-located spin kernel during steps 120–140.

```bash
uv run trainxray capture --flight --window-ms 250 --metrics-backend none --output trainxray_runs/demo-windows -- \
  python examples/train_transformer.py --no-compile --steps 220 --log-every 1000 --gpu-contention-steps 120:140
```

128,739 kernel events become 1,014 cluster records (206 KB) over 13 windows. The top-ranked window (15.9 ms of excess kernel time across 5 kernel groups) is one of the two windows that contain the contention. A window's summary size depends on the number of kernel groups, not on the window length. So at the default `--window-ms 10000` the compression ratio grows roughly linearly beyond the ~130× seen with 250 ms windows. This is a single-rank temporal check; ARGUS's cross-rank comparison is roadmap P3.

### Zero-code steps and phases (`--auto-steps`)

You don't need to add any `TrainingTimeline` calls. `--auto-steps` puts a `sitecustomize` on the target's `PYTHONPATH`. Once `import torch` finishes, it installs three global hooks:
- optimizer step pre/post hooks: the first optimizer to step leads, and its post hook closes the step;
- a wrapper around `torch.autograd.backward`;
- a one-shot module forward pre-hook for the first grad-enabled top-level forward. It is removed when it fires, so compiled regions never see it.

Each step is split into `data`, `forward`, `backward`, `gradient_processing` and `optimizer`. Gradient accumulation is handled, a second optimizer (GAN-style) doesn't split the step, and `no_grad` eval forwards are ignored. Steps go through the same pipeline as manual instrumentation: GPU markers, straggler detection, flight dumps and agent streaming. A script that builds its own `TrainingTimeline` turns auto mode off, and any `sitecustomize` it shadows still runs.

```bash
uv run trainxray capture --flight --auto-steps -- python examples/plain_train.py --accumulate 2 --stall-step 40
```

`examples/plain_train.py` has no trainxray code. All 60 steps are found, and the injected 80 ms stall at step 40 lands in `data` (80.9 ms) and is flagged as a straggler. On the compiled Transformer example, run with `--no-timeline`, the median steady-state step is 9.360 ms auto vs 9.291 ms manual (0.7% apart), with 0 recompiles. Overhead is within noise of plain flight mode (`benchmarks/results/rtx5070ti-auto-steps.json`): compiled +0.81% vs +0.87%, eager +1.19% vs +1.19%. Phase durations are host-side spans, so time spent blocked on a full CUDA launch queue lands in whichever phase hits it. Use GPU markers or kernel layers for device-side phase cost.

### CPU backend selection (`--cpu-backend auto|pysample|ebpf`)

For native frames (libtorch, libcudart, NCCL) and off-CPU time, trainxray integrates the OpenTelemetry eBPF profiler rather than building its own. `auto` selects eBPF only when `CAP_BPF`+`CAP_PERFMON` (or root), a permissive `perf_event_paranoid` and the profiler binary are all present. Otherwise it uses the Python sampler and records each missing requirement in `summary.json["cpu_backend"]`. An explicit `--cpu-backend ebpf` fails rather than falling back. Running the eBPF profiler itself is not wired yet: it couldn't be validated on the development host (`perf_event_paranoid=4`, no capabilities), so today `auto` always resolves to `pysample`, and says why.

### CUDA Graph trace mode (`--graph-trace`)

For workloads that replay CUDA Graphs (`torch.compile` with cudagraph trees, `mode="reduce-overhead"`), `--graph-trace` enables CUPTI's graph-level activity. Each graph launch becomes one `cudaGraph#<id>` span instead of one record per kernel node, and stats, kernel windows and flamegraphs work on those spans unchanged. On the compiled Transformer, 15,163 in-graph kernel records become 118 graph spans and total records halve. Overhead (`benchmarks/results/rtx5070ti-graph-trace.json`, n=5) drops from **+0.89% to +0.11%**, and end-to-end time from 9.0 s to 5.3 s. The trade-off is that kernels inside graphs aren't itemized, so it can't be combined with `--launch-stacks` or `--provenance`. Use it as the always-on mode, and switch to per-kernel records when you need to look inside a graph.

### Memory: peak, fragmentation, allocation sites, OOM snapshot (`--memory`)

`--memory` turns on PyTorch's caching-allocator history in the target with no code changes (Python stacks, bounded ring). It writes a snapshot at exit and, through the allocator's OOM observer, at the moment of an out-of-memory error, before the exception unwinds. `summary.json["memory"]` reconstructs:
- the allocated-bytes timeline, walking backwards from the final segment state so a truncated ring still gives absolute levels;
- the peak, reserved minus allocated at the peak (fragmentation), and the live allocations at the peak by user source line;
- each OOM's requested size and call site.

The snapshots are PyTorch's own format, so they also open in `pytorch.org/memory_viz`.

Example: a script that grows 1 GiB tensors until OOM. The OOM snapshot shows a peak of 14,528 MB, 14,336 MB of it from `oom.py:4 (grow)`, and the failed 1,024 MB request at the same line. Cost (`benchmarks/results/rtx5070ti-memory.json`, n=5): step time unchanged (compiled +0.88% vs +0.87% for CUPTI alone, eager +1.21% vs +1.22%), plus 6–29 MB RSS for the history ring.

### `torch.profiler` under capture (CUPTI single-subscriber guard)

CUPTI allows one activity-buffer owner per process. If a script starts `torch.profiler` with CUDA activity during a capture, Kineto re-registers the CUPTI callbacks. Measured without the guard: trainxray lost **every** kernel record of the run (0 of 101), and Kineto also got 0 GPU events. The injected guard removes the CUDA activity from profiler sessions (CPU profiling continues), warns once, and records the call site in `summary.json["conflicts"]`. Set `TRAINXRAY_ALLOW_KINETO_CUDA=1` to let `torch.profiler` take over instead; the capture is then flagged. `capture` refuses to start inside another CUDA injection such as Nsight Systems.

### Device layer: NVML metrics and profiling-permission probe (default)

GPU performance counters are often off-limits. On this host the driver sets `RmProfilingAdminOnly=1`, and in production DCGM may already hold them. NVML needs no such privileges, so `capture` polls every device from the *parent* process at 100 ms (`--device-period-ms`, `--no-device-metrics`). It records utilization, SM and memory clocks, power, temperature, memory used, and **clock-event (throttle) reasons**, writing them to `device-metrics.jsonl`. Perfetto gets per-device counter tracks plus a slowdown-reason track. A non-destructive probe states what hardware profiling would work here and why not (`summary.json["device"]["hardware_profiling"]`).

Detector findings carry a `device_condition` for their time span (flagged kernel windows and distributed episodes). It says whether the device was throttled, which reasons, clocks and power. It records the device's state, not the cause. With the same 900-step eager run:

| scenario | top flagged window | device condition |
| --- | --- | --- |
| co-located GEMM burn for 3 s | +185.7 ms excess kernel time | `sw_power_cap` 100% of the window, 300 W |
| 16 SMs pinned by spin kernels | +49.5 ms | no slowdown reason, 271 W: contention, not the device |

`trainxray agent --nvml-period 1` exports the same values as Prometheus gauges (`trainxray_gpu_sm_clock_mhz`, `trainxray_gpu_power_watts`, `trainxray_gpu_clock_event_reason{reason=...}`, …). CUPTI PC sampling and PM sampling need counter access. They are not implemented yet, because this host can't run or validate them. The probe reports the exact blocker (`NVreg_RestrictProfilingToAdminUsers=0` or `CAP_SYS_ADMIN`; pause DCGM profiling).

### Compile-cache-compatible module provenance (default)

Every capture wraps Inductor's kernel-metadata hook through the injected `sitecustomize`. Each kernel launch in the generated wrapper gets one more comment line: the origin nodes' module paths and classes, user source frames, ATen ops, and forward/backward flag, as compact JSON. Because this lives inside the generated code, **it is stored in Inductor's FX graph cache**. A later process that hits the cache loads the same code, comments included, so caches stay on and nothing recompiles. The comment doesn't change any cache key. Generated modules loaded by the process are listed in `compiled-modules-PID.jsonl` and parsed as text, never imported. Inductor-named triton kernels resolve by CUPTI name. Extern kernels (cuBLAS, cuDNN, flash attention) resolve through their launch site in the generated module, so they need `--launch-stacks`. `summary.json["static_provenance"]` holds GPU time by module (forward/backward) and by user source line. Kernels fused across modules go to the lowest common module.

Compiled Transformer example, fresh Inductor cache, `--launch-stacks`:

| run | wall | compiled-code GPU time attributed | outside compiled regions |
| --- | --- | --- | --- |
| cold (compiles) | 16.3 s | 99.98% | 48 ms (eager `optimizer.step`, `clip_grad_norm_`; attributed by launch stacks) |
| warm (cache hit) | 6.9 s | 99.96% | 48 ms |

Disable it with `--no-static-provenance`. Code compiled *before* trainxray was installed has no origin comments until it is next recompiled. Those kernels show up as unattributed, and the report counts modules with and without origins. The older `compile_with_provenance` remains as a heavier diagnostic mode: caches off, FX dumps, operator capture.

### Multi-rank diagnosis (`torchrun`, `trainxray diagnose`)

`trainxray capture -- torchrun ...` recognizes the launcher (`torchrun`, `python -m torch.distributed.run`, `deepspeed`, `accelerate`). It instruments only the rank processes: those that have `RANK` set and descend from the launcher. A rank's own helper processes (Inductor compile workers, DataLoader workers) are excluded, because their ancestor rank has already claimed capture. Each collector records its torchrun identity, and trace processes are labelled and ordered by rank.

With two or more ranks, `summary.json["distributed"]` and `distributed.html` (a rank × step heatmap) hold a four-level diagnosis modelled on ARGUS:
- **L1**: slow-step episodes, classified as transient spike vs persistent level shift (change point).
- **L2**: in synchronous training every rank's step slows, so L2 splits each rank's excess into GPU compute time inside its GPU step bounds, NCCL kernel time (waiting ranks spin there), and host input time. A robust z-score across ranks then names the culprit and the waiting ranks; the compute CV classifies balance.
- **L3**: kernels only some ranks run, and kernels shared by all ranks compared across ranks with W1.
- **L4**: GPU bubble fraction, communication/compute overlap, and a critical-rank estimate.

Real 4-rank DDP runs (`examples/ddp_train.py`, gloo, all 4 ranks sharing one GPU, no trainxray code, `--auto-steps`). Faults were injected at steps 30–35 on one rank:

| injected fault | diagnosis |
| --- | --- |
| rank 1: 50 ms GPU spin before forward | `rank 1 compute slow; others wait on it`: +50.2 ms/step; waiting [0, 2, 3]; L3: only rank 1 ran `spin_kernel` (300.9 ms) |
| rank 1: 50 ms input stall | `rank 1 input slow; others wait on it`: +50.6 ms; compute balanced |
| all ranks: 50 ms in the all-reduce hook | `synchronized slowdown with no rank-local cause`: no culprit |
| rank 1: +20 ms compute from step 30 on | `persistent` episode from step 30 (L1 change point 19.5 → 37.3 ms), culprit rank 1 |

Parallel coordinates come from a zero-code hook on `DeviceMesh` (FSDP2, TP, HSDP all build on it). Each rank records its named coordinates when a mesh is created, and culprits are reported as, for example, `culprit rank 2 (dp=1, tp=0): compute +38.1 ms/step` (`examples/ddp_train.py --mesh 2x2`). GPU step spans run from one step-start marker to the next, so side-stream work (NCCL, copies) that ends after a step's end marker is still counted.

Separate host directories (one capture per host) merge with `trainxray diagnose host-a/ host-b/ --html report.html`. Synthetic tests cover the NCCL case (waiting ranks show communication-kernel excess). Real NCCL needs one GPU per rank, which this single-GPU machine can't run. `--nccl` loads trainxray's NCCL profiler plugin (see below).

### NCCL profiler plugin (`--nccl`)

`--nccl` builds a small NCCL profiler plugin (ABI v5, NCCL ≥ 2.26; only Apache-2.0 headers from NVIDIA/nccl v2.30.7 are vendored, and nothing links to NCCL) and loads it with `NCCL_PROFILER_PLUGIN`. An `NCCL_PROFILER_PLUGIN` you set yourself is left alone, and the summary records that.

For every collective and point-to-point op, NCCL reports its own view to the plugin: function, element count and datatype, algorithm, protocol, channels and sequence number. The plugin adds host start, enqueue and completion times plus the GPU timer span from the kernel channels.

`summary.json["nccl"]` aggregates these per function, algorithm and protocol: median and p95 latency, bytes and bus bandwidth. Collectives with the same communicator and sequence number are the same operation on every rank, so their start times show who arrived last. `trainxray diagnose` prints that as, for example, `rank 2 arrives last most often (everyone waits on it)`.

How it's built and what's been checked:

- **Lifetime model:** it follows NCCL's reference plugin. A collective's `stopEvent` only means "enqueued", and channel children start later. Ops therefore live in a fixed per-communicator slot ring that is never freed before finalize. An AddressSanitizer/UBSan replay of that call order is part of the test suite.
- **Cost:** 0.74 µs of host time per collective with 8 channels, including the JSONL write.
- **Validated on real NCCL 2.30.7:**
  - the plugin loads;
  - send/recv ops are recorded end to end through `trainxray capture --nccl`.
- **Not yet validated on hardware:**
  - collectives and kernel-channel timing: this machine has one GPU, and NCCL short-circuits single-rank collectives and refuses two ranks on one GPU;
  - arrival order: only covered by synthetic tests.

### Resident agent with live detection and Prometheus (`--agent`)

`trainxray agent` is a per-host daemon. Flight-mode collectors stream each closed window's clusters to it over a Unix socket, and the instrumented training loop streams its step records the same way. The collector's link never blocks: it is non-blocking with a bounded 4 MB outbox, and whole messages are dropped and counted when the agent is slow or absent. The local `windows-PID.jsonl` stays the source of truth. The agent runs detection as soon as each window closes:

- **temporal**: each kernel group is compared with its own recent history. The baseline is the median of recent windows' typical durations, slowdowns only, and the fence comes from the group's own score history.
- **cross-process**: kernels shared by ≥3 processes are compared across processes, and a process whose distance to its peers exceeds the fence is flagged as a straggler.

It serves Prometheus `/metrics` (window excess GPU time, anomalies, per-kernel typical duration, step duration, straggler steps, collector drops) and JSON `/status`.

```bash
# capture-scoped agent (summary lands in summary.json["agent"])
uv run trainxray capture --flight --agent auto --agent-http 127.0.0.1:9464 -- python train.py
# or one long-running agent per host, shared by every rank
trainxray agent --socket @trainxray-agent --http 0.0.0.0:9464 --dir /var/lib/trainxray &
torchrun --nproc-per-node 8 -m trainxray capture --flight --agent @trainxray-agent -- python train.py
```

In the contention demo above, all 7 live anomalies fall in the contended window, with 0 dropped messages. The agent's cost is within noise (`benchmarks/results/rtx5070ti-agent.json`, n=5): compiled +0.87% vs +0.85% without it, eager +1.22% vs +1.21%. The cross-process check is unit-tested but not yet validated on a multi-GPU host. On a single shared GPU, contention slows every process alike, so it is not a meaningful test there.

**Triggered Perfetto windows.** The agent link is two-way:

- **On an anomaly:** when the agent flags one in a process's window, it asks that collector to dump its raw-event ring (`triggers-PID.jsonl` reason `agent:anomaly`). The dump becomes a Perfetto window in the capture's trace. This is rate-limited to one dump per 30 s and at most 3 per process, and `TRAINXRAY_MAX_DUMPS` still caps the total.
- **On demand:** `trainxray trigger --socket <agent>` dumps immediately, for every collector or just `--pid`. `capture --agent auto` prints the socket address to use.

In the contention demo, the anomaly-triggered dump (100k events, 2.2 s) fully covers both flagged windows and contains all 480 injected spin kernels. Overhead is unchanged (`benchmarks/results/rtx5070ti-agent-trigger.json`, n=5, compiled): flight +0.82%, flight with the agent +0.83%.

<details>
<summary>Sample <code>summary.json</code> excerpt (<code>demo-provenance</code>)</summary>

```json
{
  "mode": "full",
  "valid_complete": true,
  "analysis_complete": true,
  "event_count": 279603,
  "gpu_devices": [
    {
      "pid": 347634,
      "device": 0,
      "busy_ms": 528.653,
      "activity_span_ms": 6977.910
    }
  ],
  "attribution": {
    "complete": false,
    "coverage": {
      "kernel_count": 12927,
      "matched_kernel_count": 12898,
      "direct_exact_kernel_count": 11099,
      "graph_node_source_kernel_count": 1799,
      "unmatched_kernel_count": 29,
      "any_source_kernel_fraction": 0.9977566334029551
    }
  },
  "compiler_provenance": {
    "complete": true,
    "origin_symbol_count": 30,
    "symbol_matched_kernel_count": 4724
  }
}
```

</details>

## Overhead budgets and CI

Every overhead number in this README comes from `benchmarks/overhead.py`: independent processes, alternating configs, n=5, with means and 95% CIs. Results are committed under `benchmarks/results/`. `benchmarks/gate.py` checks a result against `benchmarks/budgets.json`, the RFC acceptance bounds on mean overhead (compiled ≤1.0%, eager ≤1.5%, RSS ≤40 MB, graph-trace ≤0.5%). A config fails only when the regression is statistically significant (its lower 95% bound is over budget) and warns when just the mean is.

The single exception is `flight-manual-steps`: hand-written `TrainingTimeline` markers in compiled mode measure +1.15% ± 0.07. It gets its own 1.3% budget because it's opt-in instrumentation; zero-code `--auto-steps` measures +0.89%.

`.github/workflows/ci.yml` runs two jobs:

- **Hosted CPU job:** lint, unit tests, the NCCL plugin ASan replay, and the gate over the committed results.
- **Optional self-hosted `gpu` job:** the GPU integration suite plus a fresh benchmark gated against the budgets. It's enabled with the repository variable `TRAINXRAY_GPU_RUNNER=true`.

## Documentation

- [docs/CUPTI.md](docs/CUPTI.md): Native CUPTI collector architecture, flight recorder mode, clock calibration, health checks, and overhead numbers.
- [docs/ANALYSIS.md](docs/ANALYSIS.md): Deep `--operators` and `--provenance` attribution modes, evidence model, and limits.
