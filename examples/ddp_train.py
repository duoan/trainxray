"""DDP training loop with fault injection, and no trainxray code (use --auto-steps).

    uv run trainxray capture --auto-steps -- torchrun --nproc-per-node 4 \\
        examples/ddp_train.py --slow-rank 1 --slow-steps 30:36 --slow-kind compute

Backend: NCCL when every rank has its own GPU, otherwise gloo (ranks may share
one GPU; gradients are all-reduced through host memory). Fault kinds on
--slow-rank during --slow-steps:
  compute  a GPU spin kernel of --slow-ms before the forward (slow device)
  data     a host sleep of --slow-ms before the batch (slow input pipeline)
  comm     every rank sleeps --slow-ms inside the DDP all-reduce hook
           (slow network: nobody is individually at fault)
"""

import argparse
import os
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook
from torch.nn.parallel import DistributedDataParallel


def spin_cycles_per_ms(device: torch.device) -> float:
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    torch.cuda._sleep(1_000_000)  # warm up
    start.record()
    torch.cuda._sleep(20_000_000)
    end.record()
    end.synchronize()
    return 20_000_000 / start.elapsed_time(end)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--slow-rank", type=int, default=-1)
    parser.add_argument("--slow-steps", default="30:36")
    parser.add_argument(
        "--slow-kind", choices=["compute", "data", "comm"], default="compute"
    )
    parser.add_argument("--slow-ms", type=float, default=50.0)
    parser.add_argument(
        "--mesh",
        default=None,
        help="Also build a named DeviceMesh, e.g. 2x2 -> (dp, tp), to show coordinates",
    )
    args = parser.parse_args()

    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    own_gpu = torch.cuda.device_count() >= world
    device = torch.device("cuda", local_rank % torch.cuda.device_count())
    torch.cuda.set_device(device)
    dist.init_process_group("nccl" if own_gpu else "gloo")
    if args.mesh:
        from torch.distributed.device_mesh import init_device_mesh

        shape = tuple(int(n) for n in args.mesh.split("x"))
        init_device_mesh("cuda", shape, mesh_dim_names=("dp", "tp", "pp")[: len(shape)])
    first, _, last = args.slow_steps.partition(":")
    slow_steps = range(int(first), int(last))

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(512, 2048),
        nn.GELU(),
        nn.Linear(2048, 2048),
        nn.GELU(),
        nn.Linear(2048, 512),
    ).to(device)
    ddp = DistributedDataParallel(model, device_ids=[device], bucket_cap_mb=64)
    state = {"step": -1}
    if args.slow_kind == "comm":

        def slow_allreduce(_state, bucket):
            if state["step"] in slow_steps:
                time.sleep(args.slow_ms / 1000)
            return allreduce_hook(None, bucket)

        ddp.register_comm_hook(None, slow_allreduce)
    optimizer = torch.optim.AdamW(ddp.parameters(), lr=1e-4)
    cycles_per_ms = spin_cycles_per_ms(device)
    faulty = rank == args.slow_rank
    for step in range(args.steps):
        state["step"] = step
        if faulty and step in slow_steps and args.slow_kind == "data":
            time.sleep(args.slow_ms / 1000)
        batch = torch.randn(256, 512, device=device)
        if faulty and step in slow_steps and args.slow_kind == "compute":
            torch.cuda._sleep(int(args.slow_ms * cycles_per_ms))
        loss = ddp(batch).square().mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dist.barrier()
    if rank == 0:
        print(f"done {args.steps} steps world={world} backend={dist.get_backend()}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
