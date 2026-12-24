"""Quick GPU benchmark: how long each piece takes, simple vs fast kernels.

  python -m tinylm.bench
  python -m tinylm.bench --compile      (needs a working Triton, e.g. WSL2 or the triton-windows package)
"""
from __future__ import annotations

import argparse
import time

import torch

from .model import GPT, GPTConfig, RMSNorm, apply_rope, apply_rope_complex, rope_tables


def timeit(fn, warmup: int, iters: int, device: str) -> float:
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    for _ in range(warmup):
        fn()
    sync()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    sync()
    return (time.perf_counter() - t) / iters * 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--iters", type=int, default=30)
    a = ap.parse_args()
    dev, B, T = a.device, a.batch, 256
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    print(f"Device {torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu'}, batch {B} x {T}, {dt}\n")

    # 1. single pieces, forward and backward
    x = torch.randn(B, T, 256, device=dev, dtype=dt, requires_grad=True)
    q = torch.randn(B, 8, T, 32, device=dev, dtype=dt, requires_grad=True)
    cos, sin = (t.to(dev) for t in rope_tables(32, T, 10000.0))
    cis = torch.polar(torch.ones_like(cos), torch.atan2(sin, cos))
    slow_n, fast_n = RMSNorm(256).to(dev), RMSNorm(256, fast=True).to(dev)
    pieces = [("RMSNorm (B,T,256)", lambda: slow_n(x).sum().backward(), lambda: fast_n(x).sum().backward()),
              ("RoPE (B,8,T,32)", lambda: apply_rope(q, cos, sin).sum().backward(),
               lambda: apply_rope_complex(q, cis).sum().backward())]
    print(f"{'Piece':22s} {'simple ms':>10s} {'fast ms':>10s} {'speed-up':>9s}")
    for name, s, f in pieces:
        ts, tf = timeit(s, 5, a.iters, dev), timeit(f, 5, a.iters, dev)
        print(f"{name:22s} {ts:10.3f} {tf:10.3f} {ts / tf:8.2f}x")

    # 2. one full training step of the final model
    print(f"\n{'Final model, full step':22s} {'ms/step':>10s} {'k tok/s':>10s}")
    variants = [("simple kernels", "simple", False), ("fast kernels", "fast", False)]
    if a.compile:
        variants.append(("fast + torch.compile", "fast", True))
    for name, kernels, comp in variants:
        cfg = GPTConfig(vocab_size=4096, pos="rope", norm="rmsnorm", mlp="swiglu", qk_norm=True, attn="sdpa",
                        kernels=kernels)
        torch.manual_seed(0)
        m = GPT(cfg).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, fused=dev == "cuda")
        fwd = torch.compile(m) if comp else m
        idx = torch.randint(0, 4096, (B, T), device=dev)

        def step():
            with torch.autocast(device_type="cuda" if dev == "cuda" else "cpu", dtype=torch.bfloat16,
                                enabled=dev == "cuda"):
                _, loss = fwd(idx, idx)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        try:
            ms = timeit(step, 10, a.iters, dev)
            print(f"{name:22s} {ms:10.1f} {B * T / ms:10.1f}")
        except Exception as e:  # compile can fail where Triton is missing
            print(f"{name:22s} failed: {str(e).splitlines()[0][:80]}")


if __name__ == "__main__":
    main()
