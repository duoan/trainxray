"""PyTorch profiler capture for the real training loop."""

from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, schedule


def training_profiler(
    run_dir: Path,
    device: str,
    *,
    wait: int = 1,
    warmup: int = 1,
    active: int = 3,
    detailed: bool = False,
    with_stack: bool = False,
) -> profile:
    """Capture one bounded window, writing a trace and operator tables.

    Shapes, memory events, and stacks are off by default. Enable detailed for
    shapes/memory, or with_stack for source stacks; these increase overhead.

    Counts are optimizer steps in this invocation, including all micro-batches,
    evaluation and checkpoint submission. A run ending before its active window
    begins has no trace. A partially completed active window is exported on exit.
    Stopping exactly after wait + warmup can export an empty trace; execute at
    least one additional training step to capture model operations.
    """
    output = (
        run_dir / "profiler" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    output.mkdir(parents=True, exist_ok=False)
    cuda = torch.device(device).type == "cuda"
    activities = [ProfilerActivity.CPU]
    if cuda:
        activities.append(ProfilerActivity.CUDA)

    def export(profiler: profile) -> None:
        prefix = output / f"step-{profiler.step_num}"
        profiler.export_chrome_trace(str(prefix.with_suffix(".trace.json")))
        averages = profiler.key_averages(group_by_input_shape=detailed)
        tables = "CPU operators (self time)\n" + averages.table(
            sort_by="self_cpu_time_total",
            row_limit=50,
        )
        if cuda:
            tables += "\nCUDA operators (self time)\n" + averages.table(
                sort_by="self_device_time_total",
                row_limit=50,
            )
        prefix.with_suffix(".operators.txt").write_text(tables)
        print(f"PyTorch profile: {output}")

    return profile(
        activities=activities,
        schedule=schedule(wait=wait, warmup=warmup, active=active, repeat=1),
        on_trace_ready=export,
        record_shapes=detailed,
        profile_memory=detailed,
        with_stack=with_stack,
    )
