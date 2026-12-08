# Examples

`train_transformer.py` is a self-contained PyTorch decoder-only Transformer (`MiniGPT`: `RMSNorm`, causal `F.scaled_dot_product_attention`, `SwiGLUMLP`, `AdamW`) using synthetic token batches so it runs with zero dataset downloads.

## Run standalone (zero profiling overhead)

```bash
uv run python examples/train_transformer.py --steps 10
```

## Capture modes with `trainxray`

> **Note:** Invoke `python` directly after `--` (not `uv run python`), because `CUDA_INJECTION64_PATH` targets the immediate launched process.

### 1. Low-overhead layered capture (steps, GPU markers, CUDA APIs, CPU stacks)

```bash
uv run trainxray capture --layers --cpu-rate 20 --metrics-backend none \
  --output trainxray_runs/demo-layers -- python examples/train_transformer.py --steps 20
```

### 2. Deep eager module & ATen operator attribution

```bash
uv run trainxray capture --operators --cpu-rate 20 --metrics-backend none \
  --output trainxray_runs/demo-operators -- python examples/train_transformer.py --steps 8
```

### 3. Compiled FX/Inductor & CUDA graph provenance

```bash
uv run trainxray capture --provenance --cpu-rate 20 --metrics-backend none \
  --output trainxray_runs/demo-provenance -- python examples/train_transformer.py --steps 8
```

### 4. Bounded flight recorder with straggler-triggered dumps

```bash
uv run trainxray capture --layers --flight --baseline-step 8 --metrics-backend none \
  --output trainxray_runs/demo-flight -- python examples/train_transformer.py --steps 65 --inject-stall-step 60 --stall-ms 80 --log-every 100
```

## Inspect captures

Open `trainxray_runs/demo-layers/timeline.html` directly in your browser, or serve locally for 1-click Perfetto handoff:

```bash
uv run trainxray serve trainxray_runs/demo-layers
```
