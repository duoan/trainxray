"""Self-contained PyTorch Transformer training demo with opt-in trainxray hooks.

Trains a deterministic decoder-only Transformer language model (MiniGPT) on
synthetic token batches with RMSNorm, RoPE-free causal SDPA, and SwiGLU MLP.
When launched standalone, trainxray hooks add zero CUDA overhead. When launched
under ``trainxray capture``, it automatically adapts to ``--layers``,
``--flight``, ``--operators`` (eager attribution), and ``--provenance``
(compiled FX/Inductor + CUDA graph provenance).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# Allow running directly via `python examples/train_transformer.py` without editable install.
_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from trainxray import (  # noqa: E402
    OperatorCapture,
    TrainingTimeline,
    compile_with_provenance,
)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True)
        x_norm = x * torch.rsqrt(norm + self.eps).to(dtype=x.dtype)
        return x_norm * self.weight


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention using PyTorch scaled_dot_product_attention."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.out_proj(attn_out)


class SwiGLUMLP(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, d_model: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        hidden = hidden_dim or ((8 * d_model) // 3 + 63) // 64 * 64
        self.gate_proj = nn.Linear(d_model, hidden, bias=False)
        self.up_proj = nn.Linear(d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """Pre-norm decoder Transformer block."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.mlp_norm = RMSNorm(d_model)
        self.mlp = SwiGLUMLP(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.mlp(self.mlp_norm(x))
        return x


class MiniGPT(nn.Module):
    """Compact decoder-only Transformer language model for profiling demos."""

    def __init__(
        self,
        vocab_size: int = 4096,
        d_model: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        max_seq_len: int = 1024,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads) for _ in range(n_layers)]
        )
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        return self.lm_head(x)


class CausalLMLoss(nn.Module):
    """Model + cross-entropy wrapper for clean module/compiler provenance."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = self.model(input_ids)
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))


def make_synthetic_batch(
    generator: torch.Generator,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    pin_memory: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate deterministic structured-plus-noise token sequences on CPU."""
    tokens = torch.randint(
        0,
        vocab_size,
        (batch_size, seq_len + 1),
        generator=generator,
        dtype=torch.long,
    )
    # Mix a periodic pattern so loss decreases visibly over a short run.
    period = torch.arange(seq_len + 1, dtype=torch.long) % min(32, vocab_size)
    mask = torch.rand((batch_size, seq_len + 1), generator=generator) < 0.35
    tokens = torch.where(mask, period.unsqueeze(0), tokens)
    x = tokens[:, :-1].contiguous()
    y = tokens[:, 1:].contiguous()
    if pin_memory:
        x = x.pin_memory()
        y = y.pin_memory()
    return x, y


def cosine_lr(step: int, total_steps: int, base_lr: float) -> float:
    warmup = max(1, total_steps // 10)
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MiniGPT PyTorch training demo with trainxray instrumentation."
    )
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument(
        "--dtype",
        choices=("float32", "bfloat16", "float16"),
        default="bfloat16",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use torch.compile on CUDA (automatically disabled under --operators).",
    )
    parser.add_argument("--compile-mode", default="reduce-overhead")
    parser.add_argument(
        "--inject-stall-step",
        type=int,
        default=-1,
        help="Optional step index to sleep on the CPU to demonstrate straggler detection.",
    )
    parser.add_argument("--stall-ms", type=float, default=60.0)
    parser.add_argument(
        "--no-timeline",
        action="store_true",
        help="Skip manual TrainingTimeline calls (to compare with capture --auto-steps)",
    )
    parser.add_argument(
        "--gpu-contention-steps",
        default=None,
        metavar="START:END",
        help="During steps [START, END), pin 16 SMs with single-block spin kernels on "
        "side streams, slowing concurrent training kernels like a co-located tenant "
        "(fail-slow demo for windowed kernel detection).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--timing-json",
        type=Path,
        default=None,
        help="Write steady-state ms/step (after --warmup-steps) and peak RSS to this file.",
    )
    parser.add_argument("--warmup-steps", type=int, default=5)
    return parser.parse_args()


class _NullTimeline:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def begin_step(self, _step):
        pass

    def phase(self, _name):
        pass

    def end_step(self):
        pass


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(
        args.device
        if args.device
        else ("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    amp_dtype = dtype_map[args.dtype]
    use_amp = device.type == "cuda" and amp_dtype != torch.float32

    is_operators = os.environ.get("TRAINXRAY_OPERATORS") == "1"
    is_provenance = os.environ.get("TRAINXRAY_PROVENANCE") == "1"
    use_compile = bool(args.compile and device.type == "cuda" and not is_operators)

    model = MiniGPT(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        max_seq_len=max(args.seq_len, 256),
    ).to(device)
    loss_module = CausalLMLoss(model).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        fused=(device.type == "cuda"),
    )

    if is_provenance and device.type == "cuda":
        train_step_mod = compile_with_provenance(loss_module, mode=args.compile_mode)
        exec_mode = f"provenance ({args.compile_mode})"
    elif use_compile:
        train_step_mod = torch.compile(loss_module, mode=args.compile_mode)
        exec_mode = f"compiled ({args.compile_mode})"
    else:
        train_step_mod = loss_module
        exec_mode = "eager diagnostic" if is_operators else "eager"

    print(
        f"MiniGPT demo | device={device} | params={param_count:,} | "
        f"batch={args.batch_size}x{args.seq_len} | dtype={args.dtype} | mode={exec_mode}",
        flush=True,
    )

    contention = None
    if args.gpu_contention_steps and device.type == "cuda":
        start_text, _, end_text = args.gpu_contention_steps.partition(":")
        contention_range = range(int(start_text), int(end_text))
        side_streams = [torch.cuda.Stream(device) for _ in range(16)]
        contention = (contention_range, side_streams)

    cpu_gen = torch.Generator(device="cpu").manual_seed(args.seed)
    pin_memory = device.type == "cuda"

    with (
        _NullTimeline() if args.no_timeline else TrainingTimeline(device) as timeline,
        OperatorCapture(loss_module, device) as operator_capture,
    ):
        window_t0 = None
        for step in range(args.steps):
            if args.timing_json is not None and step == args.warmup_steps:
                # Device sync only at the window edges, never inside it.
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                window_t0 = time.perf_counter()
            step_t0 = time.perf_counter()
            timeline.begin_step(step)

            if contention is not None and step in contention[0]:
                for side_stream in contention[1]:
                    with torch.cuda.stream(side_stream):
                        torch.cuda._sleep(40_000_000)  # ~one step of GPU cycles
            timeline.phase("data_to_device")
            if step == args.inject_stall_step and args.stall_ms > 0:
                time.sleep(args.stall_ms / 1000.0)
            cpu_x, cpu_y = make_synthetic_batch(
                cpu_gen, args.batch_size, args.seq_len, args.vocab_size, pin_memory
            )
            x = cpu_x.to(device, non_blocking=pin_memory)
            y = cpu_y.to(device, non_blocking=pin_memory)

            timeline.phase("forward_loss")
            if use_compile:
                torch.compiler.cudagraph_mark_step_begin()
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                loss = train_step_mod(x, y)

            timeline.phase("backward")
            loss.backward()

            timeline.phase("gradient_processing")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            timeline.phase("optimizer")
            lr = cosine_lr(step, args.steps, args.lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            operator_capture.step()

            if step % args.log_every == 0 or step == args.steps - 1:
                timeline.phase("logging_eval_checkpoint")
                loss_val = loss.detach().item()
                step_ms = (time.perf_counter() - step_t0) * 1000.0
                print(
                    f"step {step:02d}/{args.steps - 1:02d} | loss={loss_val:.4f} | "
                    f"lr={lr:.2e} | host_step={step_ms:.2f} ms",
                    flush=True,
                )

            del loss
            timeline.end_step()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if args.timing_json is not None:
        import resource

        measured = args.steps - args.warmup_steps
        elapsed = time.perf_counter() - window_t0 if window_t0 is not None else None
        args.timing_json.write_text(
            json.dumps(
                {
                    "measured_steps": measured,
                    "ms_per_step": elapsed * 1000.0 / measured if elapsed else None,
                    "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    / 1024.0,
                    "mode": exec_mode,
                }
            )
        )


if __name__ == "__main__":
    main()
