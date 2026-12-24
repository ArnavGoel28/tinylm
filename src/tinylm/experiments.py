"""Named experiment sets. Each run changes one thing, and finished runs are skipped.

  python -m tinylm.experiments list
  python -m tinylm.experiments run quality
  python -m tinylm.experiments run speed --compile      (only where torch.compile works, such as WSL2)
  python -m tinylm.experiments run all                  (every set in order, unattended)
  python -m tinylm.experiments run phase4b              (wider learning-rate check and fast kernels)
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from .train import DEFAULTS, merge, train

RESULTS = Path("results/runs.csv")
COLUMNS = ["run", "set", "status", "seed", "git", "gpu", "torch", "params", "nonemb_params", "tokens", "steps",
           "wall_s", "tok_per_s", "peak_mem_mb", "train_loss", "val_loss", "bpb", "finished", "config"]

TOKENS = 40_000_000     # training tokens per run; keep it the same within a comparison
FINAL_LR = None         # None: use the best rate from the `lr` runs (1e-3 until they exist); or set a number
ORDER = ["seeds-baseline", "speed", "quality", "lr", "ablate", "seeds-final", "tokenizer", "scaling"]
ORDER_4B = ["lr-wide", "speed-final"]

# ----- configurations -----
S0 = {"precision": "fp32", "tf32": False, "fused_adam": False, "compile": False,
      "model": {"attn": "manual", "pos": "learned", "norm": "layernorm", "mlp": "gelu", "qk_norm": False}}
FAST = {"precision": "bf16", "tf32": True, "fused_adam": True, "model": {"attn": "sdpa"}}
Q0 = merge(S0, FAST)
Q1 = merge(Q0, {"model": {"pos": "rope"}})
Q2 = merge(Q1, {"model": {"norm": "rmsnorm"}})
Q3 = merge(Q2, {"model": {"mlp": "swiglu"}})
Q4 = merge(Q3, {"model": {"qk_norm": True}})
SIZES = {"small": {"n_layer": 4, "d_model": 128, "n_head": 4},
         "base": {"n_layer": 6, "d_model": 256, "n_head": 8},
         "large": {"n_layer": 8, "d_model": 384, "n_head": 8}}
REMOVE = {"rope": {"pos": "learned"}, "rmsnorm": {"norm": "layernorm"},
          "swiglu": {"mlp": "gelu"}, "qk_norm": {"qk_norm": False}}


def best_lr() -> float:
    """FINAL_LR if set, otherwise the learning rate of the `lr` run with the lowest bits per byte."""
    if FINAL_LR is not None:
        return FINAL_LR
    best = None
    if RESULTS.exists():
        with open(RESULTS, newline="") as f:
            for r in csv.DictReader(f):
                if r["set"] == "lr" and r["status"] == "ok" and r["bpb"]:
                    if best is None or float(r["bpb"]) < best[0]:
                        best = (float(r["bpb"]), json.loads(r["config"])["lr"])
    return best[1] if best else 1e-3


def sets(compile_ok: bool) -> dict[str, list[tuple[str, dict]]]:
    FINAL = merge(Q4, {"lr": best_lr()})
    speed = [("s0-baseline", S0),
             ("s1-tf32", merge(S0, {"tf32": True})),
             ("s2-bf16", merge(S0, {"tf32": True, "precision": "bf16"})),
             ("s3-sdpa", merge(S0, {"tf32": True, "precision": "bf16", "model": {"attn": "sdpa"}})),
             ("s4-fused-adamw", Q0)]
    if compile_ok:
        speed.append(("s5-compile", merge(Q0, {"compile": True})))
    speed_final = [("f0-simple-kernels", FINAL),
                   ("f1-fast-kernels", merge(FINAL, {"model": {"kernels": "fast"}}))]
    if compile_ok:
        speed_final.append(("f2-compile", merge(FINAL, {"model": {"kernels": "fast"}, "compile": True})))
    return {
        "lr-wide": [(f"lr-{lr:g}", merge(Q4, {"lr": lr})) for lr in (8e-3, 1.6e-2)],
        "speed-final": speed_final,
        "smoke": [("tiny-a", {"tokens": 200_000, "batch_size": 8, "n_evals": 2, "eval_tokens": 20_000,
                              "model": {"n_layer": 2, "d_model": 64, "n_head": 4, "block_size": 64}}),
                  ("tiny-b", {"tokens": 200_000, "batch_size": 8, "n_evals": 2, "eval_tokens": 20_000,
                              "model": {"n_layer": 2, "d_model": 64, "n_head": 4, "block_size": 64,
                                        "pos": "rope", "norm": "rmsnorm", "mlp": "swiglu", "qk_norm": True}})],
        "shakespeare": [("karpathy-char", merge(Q0, {
            "data": "data/shakespeare-char", "tokens": 5000 * 64 * 256, "batch_size": 64, "lr": 1e-3,
            "warmup_frac": 0.02, "eval_tokens": 200_000, "weight_decay": 0.1, "beta2": 0.99,
            "model": {"n_layer": 6, "n_head": 6, "d_model": 384, "block_size": 256, "dropout": 0.2}}))],
        "speed": speed,
        "quality": [("q0-gpt2-style", Q0), ("q1-rope", Q1), ("q2-rmsnorm", Q2), ("q3-swiglu", Q3),
                    ("q4-qk-norm", Q4)],
        "lr": [(f"lr-{lr:g}", merge(Q4, {"lr": lr})) for lr in (3e-4, 6e-4, 1e-3, 2e-3, 4e-3)],
        "ablate": [("final", FINAL)] + [(f"minus-{k}", merge(FINAL, {"model": v})) for k, v in REMOVE.items()],
        "seeds-baseline": [(f"q0-seed{s}", merge(Q0, {"seed": s})) for s in (1, 2, 3)],
        "seeds-final": [(f"final-seed{s}", merge(FINAL, {"seed": s})) for s in (1, 2, 3)],
        "tokenizer": [(f"vocab-{v}", merge(FINAL, {"data": f"data/tok{v}"})) for v in (1024, 4096, 8192)],
        "scaling": [(f"{name}-{t // 1_000_000}m", merge(FINAL, {"tokens": t, "model": m}))
                    for name, m in SIZES.items() for t in (10_000_000, 20_000_000, 40_000_000)],
    }


def finished_runs() -> set[str]:
    if not RESULTS.exists():
        return set()
    with open(RESULTS, newline="") as f:
        return {r["run"] for r in csv.DictReader(f) if r["status"] == "ok"}


def append_row(row: dict) -> None:
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    new = not RESULTS.exists()
    with open(RESULTS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def run_set(name: str, device: str, compile_ok: bool, tokens: int | None, dry: bool = False) -> None:
    if name in ("all", "phase4b"):
        for n in (ORDER if name == "all" else ORDER_4B):
            run_set(n, device, compile_ok, tokens, dry)
        return
    all_sets = sets(compile_ok)
    if name not in all_sets:
        raise SystemExit(f"Unknown set {name}. Choose from: {', '.join(all_sets)}")
    done = finished_runs()
    for run_name, over in all_sets[name]:
        full = f"{name}-{run_name}"
        if full in done:
            print(f"skip {full} (already finished)")
            continue
        cfg = merge(merge(merge(DEFAULTS, {"tokens": TOKENS}), over),
                    {"out": f"runs/{full}", "device": device})
        if tokens and name not in ("smoke", "shakespeare"):
            cfg["tokens"] = tokens
        if dry:
            print(full, json.dumps(cfg))
            continue
        if name in ("ablate", "seeds-final", "tokenizer", "scaling"):
            print(f"Final config uses learning rate {cfg['lr']:g}")
        print(f"\n=== {full} ===")
        t0 = time.time()
        s = train(cfg)
        row = {**s, "run": full, "set": name, "finished": time.strftime("%Y-%m-%d %H:%M"),
               "config": json.dumps({k: v for k, v in cfg.items() if k not in ("out", "device")})}
        append_row(row)
        print(f"{full}: {s['status']}, BPB {s.get('bpb', float('nan')):.4f}, "
              f"{s['tok_per_s'] / 1e3:.1f}k tok/s, {time.time() - t0:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run TinyLM experiment sets")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    r = sub.add_parser("run")
    r.add_argument("set")
    r.add_argument("--device", default="auto")
    r.add_argument("--compile", action="store_true", help="Include the torch.compile step")
    r.add_argument("--tokens", type=int, default=None, help="Override the token budget for this set")
    r.add_argument("--dry", action="store_true", help="Print configs without training")
    args = ap.parse_args()
    if args.cmd == "list":
        for k, v in sets(True).items():
            print(f"{k:15s} {len(v)} runs: {', '.join(n for n, _ in v)}")
    else:
        run_set(args.set, args.device, args.compile, args.tokens, args.dry)


if __name__ == "__main__":
    main()
