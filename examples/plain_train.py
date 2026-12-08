"""A training loop with no trainxray code at all, for `capture --auto-steps`.

uv run trainxray capture --flight --auto-steps -- python examples/plain_train.py
"""

import argparse
import time

import torch
from torch import nn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--stall-step", type=int, default=-1)
    parser.add_argument("--stall-ms", type=float, default=80.0)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--eval-every", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(1024, 4096),
        nn.GELU(),
        nn.Linear(4096, 4096),
        nn.GELU(),
        nn.Linear(4096, 1024),
    ).to(device)
    trained = torch.compile(model) if args.compile else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for step in range(args.steps):
        if step == args.stall_step:
            time.sleep(args.stall_ms / 1000)  # simulated slow input pipeline
        for _ in range(args.accumulate):
            batch = torch.randn(512, 1024, device=device)
            loss = trained(batch).square().mean() / args.accumulate
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if args.eval_every and step % args.eval_every == 0:
            with torch.no_grad():
                trained(torch.randn(512, 1024, device=device))
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"done {args.steps} steps loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
