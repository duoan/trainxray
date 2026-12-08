# Continuous external CUPTI capture

This backend follows the decoupled collection idea in [ARGUS section 4.3 and
appendix A](https://arxiv.org/html/2606.20374v2#S4.SS3): environment injection,
preallocated buffers, minimal callback handoff, background processing, and explicit
loss accounting. With `--layers`, it also collects external Python stacks, framework phase
boundaries and GPU event markers, with local iteration/phase ranking and bounded
kernel density diagnostics. It does not reproduce the ARGUS cluster platform,
cross-rank detector, streaming database or production compression claims.

## Capture a training workload

```bash
trainxray capture -- python train.py
```

The workload runs unmodified under `CUDA_INJECTION64_PATH` (or with optional
lightweight `TrainingTimeline` semantic hooks).

Capture any other single-process CUDA workload by replacing the command after `--`.
Do not run PyTorch profiler, Nsight, or another CUPTI collector in the same target
process simultaneously: they can interfere with CUPTI callbacks/activity collection.

The native library is built automatically with the existing `g++` and CUPTI/CUDA
headers/library. The tested SDK is the installed CUDA 13.0 package at
`.venv/lib/python3.10/site-packages/nvidia/cu13`; compiler binaries are not needed
from a system-wide CUDA Toolkit. Build discovery is limited to matching roots
containing `include/cupti.h`, `include/cuda.h`, and `lib/libcupti.so.*` or `lib64`.

```bash
trainxray build
trainxray capture --sdk /path/to/sdk --output trainxray_runs/my-capture -- COMMAND
trainxray export trainxray_runs/my-capture
trainxray publish trainxray_runs/my-capture
```

By default, `capture` and `publish` send a lightweight summary (config with local
artifact paths, GPU/sync scalars, per-step series, top kernel/operator tables, and
health/straggler alerts) to the `trainxray` Trackio project. Use
`--metrics-backend wandb` for W&B or `--metrics-backend none` to disable.

In `--flight` mode, the native collector aggregates GPU/kernel/gap statistics
online in memory, keeps a bounded event ring buffer (`--ring-events`, default
100,000), dumps raw traces only on baseline or MAD-detected straggler steps
(`--max-dumps`, default 5), and streams live step/GPU metrics to Trackio.

Output directories must be new. Builds are content-addressed under
`$TRAINXRAY_CACHE_DIR/cupti-build/` (default `~/.cache/trainxray/cupti-build/`)
and are reused when source/SDK inputs match.

## What is collected

- Kernel start/end timestamps and names, including CUDA Graph replay activities.
- H2D/D2H/device memory copies and memsets, with stream, context, and correlation IDs.
- CUDA **Driver API** intervals and synchronization activity. Runtime API tracing,
  Python stacks and semantic GPU timestamps are opt-in with `--layers`; tensor shapes and allocation stacks are not collected.

The library is injected with `CUDA_INJECTION64_PATH` into the selected workload
PID. Compiler/helper children skip collection. This is external **launching**,
not an attach-to-running-PID daemon: the native library and its two background
threads live inside the target process. External capture adds no training-loop hooks.
For a multi-process launcher such as torchrun, wrap each actual GPU rank separately;
wrapping only its CPU launcher will produce no GPU capture and is rejected.

## Resource and lifetime behavior

The collector's own activity-buffer pool defaults to 8 x 2 MiB. Callbacks use
fixed-capacity rings and only hand off preallocated buffers. A background writer
parses/serializes records; a separate control thread flushes CUPTI every 1000 ms.
No CUDA device/stream synchronization is added by the collector. These buffers
are not a bound on CUPTI's internal memory or the full process footprint.

```bash
trainxray capture --buffer-mb 4 --buffers 16 --flush-ms 1000 -- COMMAND
```

Raw JSONL grows with workload length. Raw retention does not rotate or delete files; plan disk space for long runs. Bounded kernel distributions are computed during offline export, while the raw data is retained. Parsing/export runs
outside the training hot path, but still consumes CPU resources. The completed
trace and summary are exported after the command exits; raw records and status
are flushed while it is running. Manually exporting a live/incomplete capture
retains an incomplete status and exits nonzero.

SIGINT/SIGTERM to the wrapper are forwarded to the workload's process group, with
bounded escalation. A normal exit flushes and drains pending records. Crashes or
SIGKILL may leave truncated/incomplete data; SIGKILL of the wrapper itself cannot
run cleanup handlers. There is no promise of full capture on abrupt termination.

## Outputs and interpretation

A fresh directory under `trainxray_runs/` contains:

- `capture.json`: command, target PID, library version hash, configuration and exit code.
- `events-PID.jsonl`: continuously written raw activities, timestamps in nanoseconds.
- `status-PID.json`: atomically updated initialization/completion, record counts,
  dropped records, buffer starvation, parsing errors and native errors.
- `trace.json`: Chrome/Perfetto JSON with separate CPU threads and GPU context/stream
  lanes, normalized onto a shared time origin. Open with Perfetto or magic-trace.
- `summary.json`: native health, per-PID/device activity unions and internal gaps,
  per-PID/device/stream/kernel count/p50/p99, and synchronization wait/GPU overlap.

`valid_complete` requires healthy finished native data, GPU activity, and successful
workload exit. Data loss, starvation, malformed records, missing status, or workload
failure remains visible even when the capture is re-exported. The wrapper preserves
workload failure exit codes; a successful workload with invalid capture exits 3.

GPU busy duration is the union of actual activities, not the sum across streams.
It is **not** hardware utilization, occupancy, or SM efficiency. Gap statistics
exclude the capture edges and include startup/JIT gaps when those lie between
observed activities. Inspect the steady-state region separately. Synchronization
intervals can overlap useful GPU work; their duration is not GPU idle time.
Native synchronization and driver intervals can describe overlapping events and
must not be summed indiscriminately. Kernel density summaries use a bounded log-duration Gaussian KDE; they are not an exact reproduction of the paper's online clustering/compression algorithm.

## Local validation and overhead

Validated on RTX 5070 Ti (SM120), NVIDIA driver 595.99.02, CUDA/CUPTI 13.0,
PyTorch 2.14.1+cu130. The d8 real-data 40-step smoke captured 42,516 activities,
including 21,454 kernel records, with zero reported drops/starvation/parse errors.
Artifacts: `results/profiling/cupti/d8-external/`.

Three alternating independent-process A/B pairs, d8 batch 8, sequence 1024, mixed
precision compiled training, 30 warmup steps and three 30-step measured blocks per
process, gave a median paired slowdown of **0.49%** (range **0.35%–0.66%**).
Initialization, compilation and offline export were excluded from step timing;
CPU batch preparation, H2D, loss/backward, clipping, AdamW and scheduler were included.
Both baseline and traced runs had PyTorch profiler disabled. Results and the exact
workload source: `results/benchmarks/cupti-overhead/`.

This is a short single-GPU/shape estimate, not a general overhead guarantee. The
backend uses software activity tracing. HES enable experiments on the installed
SDK/driver returned NOT_INITIALIZED/UNKNOWN, so no hardware-tracing mode is claimed.

## Aligned layered timeline

```bash
trainxray capture --layers --cpu-rate 10 -- python train.py
```

Open `timeline.html` directly in a browser. It embeds all data, needs no server or
CDN, and supports step selection, phase/kernel drilldown, CPU stack inspection,
time zoom/pan/search, and category filters. The same clock-aligned data is in
`trace.json` for other trace viewers.

Additional raw files:

- `markers-PID.jsonl`: paired realtime/CUPTI clock anchors, external correlations,
  and actual device-side CUDA event timestamps.
- `semantics-PID.jsonl`: CPU step and phase boundaries, source thread and marker IDs.
- `cpu-PID.jsonl`: external Python stack samples, OS/Python thread identifiers,
  exact collection brackets, midpoint and uncertainty.
- `cpu-status-PID.json`: sampling attempts, successful stacks and explicit failures.

L1/L2 diagnosis uses local temporal median/MAD ranking of step and phase durations;
compilation/evaluation remain visible and can produce expected outliers. GPU phase
rows include device activity coverage and kernel counts over their time interval.
L3 uses at most128 quantile observations and64 density points per kernel group,
plus a normalized Wasserstein comparison of the first/second temporal halves.
These descriptive statistics do not establish root cause or cross-rank stragglers.
L4/L5 inspection exposes aligned device/API timelines and sampled Python stacks.

CUDA events are inserted only at semantic boundaries and retained until query-ready;
no per-boundary device synchronization is added. CUDA runtime API activities are
also enabled in layered mode for detail inspection. A GPU phase span is elapsed
stream time including any gaps, not summed kernel compute time. CPU ranges describe
host submission and can finish before GPU execution finishes.

Clock anchors bracket `cuptiGetTimestamp()` with realtime reads. Export maps CPU
wall timestamps with the nearest anchor and subtracts one CUPTI origin before
converting to microseconds. Reported calibration bracket width is measurement
uncertainty, not a bound on inter-anchor drift; anchor distance and observed offset
variation are available separately. CPU stacks are instantaneous sampled evidence,
not exact CPU execution spans. The subprocess collection bracket includes sampler
startup and is intentionally preserved as timing uncertainty. Native C/C++ stacks
and exhaustive operator/module instrumentation are not collected by this sampler.

Nonblocking py-spy may miss samples during Python initialization, interpreter
teardown or changing stack state. Missing py-spy/permissions or other sample errors
remain visible; `layers.complete` is separate from native `valid_complete`. Native
capture success does not imply complete CPU sampling. Sampling defaults to10Hz
and does not promise detection of shorter host stalls. Install py-spy explicitly
if neither PATH nor the existing uv cache contains it. Arbitrary CUDA commands
need to use `TrainingTimeline` to supply semantic phases; otherwise the missing
semantic layer is reported.

### Full-layer overhead measurement

The final runtime-API + GPU-marker + external10Hz CPU-stack configuration was
measured in three alternating independent-process pairs using real DCLM data,
d8, batch8, sequence1024, BF16 compiled loss,30 warmup steps and3x30 measured
steps. Median paired slowdown was **0.56%** (range **0.52%–0.97%**); CUPTI-only
median was **0.51%**. Initialization/compilation and offline export are excluded.
The benchmark mirrors the training phase boundaries; it does not time evaluation,
checkpoint I/O or the HTML viewer. This is a short single-GPU estimate rather than
a general overhead guarantee. Exact workload, runner, per-block timings and final
collector hashes: `results/benchmarks/aligned-overhead-final/`.
