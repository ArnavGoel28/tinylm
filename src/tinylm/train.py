"""Training loop with every speed and precision option as a config switch.

Example:
  python -m tinylm.train --config configs/base.yaml --set model.pos=rope precision=bf16
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import platform
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import re

import yaml

from .data import Batches, load_meta, load_tokens
from .evaluate import bits_per_byte, eval_set, eval_set_bytes
from .model import GPT, GPTConfig

SCI = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+")

DEFAULTS: dict = {
    "data": "data/tok4096",
    "out": "runs/default",
    "seed": 1,
    "tokens": 40_000_000,
    "batch_size": 64,
    "grad_accum": 1,
    "lr": 1e-3,
    "min_lr_frac": 0.1,
    "warmup_frac": 0.02,
    "weight_decay": 0.1,
    "beta1": 0.9,
    "beta2": 0.95,
    "grad_clip": 1.0,
    "precision": "fp32",      # fp32 | bf16
    "tf32": False,
    "fused_adam": False,
    "compile": False,
    "eval_tokens": 524_288,
    "eval_bytes": None,       # if set, evaluate on the validation stories covering this many bytes (same text for any tokenizer)
    "train_bytes": None,      # if set, the training budget in bytes of text instead of tokens
    "eval_batch": 32,
    "n_evals": 8,
    "log_every": 25,
    "ckpt_minutes": 10,
    "device": "auto",
    "model": {},
}


# ---------- config ----------
NOT_RESULT_KEYS = {"out", "device", "log_every", "ckpt_minutes"}
KERNEL_VERSION = 2  # bump when the fast kernels' numerics change, so their runs are redone


def _canon(v):
    if isinstance(v, float) and v.is_integer():
        return int(v)                                  # 4e7 and 40000000 are the same budget
    if isinstance(v, str) and ("/" in v or "\\" in v):
        return v.replace("\\", "/").rstrip("/")         # data/tok4096/ and data\tok4096 are the same folder
    return v


def result_config(cfg: dict, kernel_version: int | None = None) -> dict:
    """The settings that can change a run's result, in one canonical form.

    Drops output paths, logging and unset options; fills in every model default, so writing a default
    explicitly or leaving it out gives the same hash. The device is excluded on purpose: the same settings
    on another machine count as the same experiment (speed figures then come from that machine).
    """
    def clean(d):
        return {k: clean(v) if isinstance(v, dict) else _canon(v) for k, v in sorted(d.items())
                if v is not None and k not in NOT_RESULT_KEYS}
    full = dict(cfg)
    model = {k: v for k, v in GPTConfig(**{"vocab_size": 2, **(cfg.get("model") or {})}).__dict__.items()
             if k != "vocab_size"}
    full["model"] = model
    out = clean(full)
    if out.get("model", {}).get("kernels") == "fast":
        out["kernel_version"] = KERNEL_VERSION if kernel_version is None else kernel_version
    return out


def config_hash(cfg: dict, kernel_version: int | None = None) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(result_config(cfg, kernel_version), sort_keys=True).encode()).hexdigest()[:12]


def merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = v
    return out


def parse_sets(items: list[str]) -> dict:
    """Turn ["model.pos=rope", "lr=3e-4"] into a nested dict."""
    out: dict = {}
    for item in items:
        key, _, raw = item.partition("=")
        val = yaml.safe_load(raw)
        if isinstance(val, str) and SCI.fullmatch(val):  # YAML 1.1 reads "3e-4" as text
            val = float(val)
        d = out
        *parents, last = key.split(".")
        for p in parents:
            d = d.setdefault(p, {})
        d[last] = val
    return out


def load_config(path: str | None, sets: list[str] | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        cfg = merge(cfg, yaml.safe_load(Path(path).read_text()) or {})
    return merge(cfg, parse_sets(sets or []))


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:
        return "unknown"


def lr_at(step: int, total: int, cfg: dict) -> float:
    warm = max(1, int(cfg["warmup_frac"] * total))
    if step < warm:
        return cfg["lr"] * (step + 1) / warm
    progress = min(1.0, (step - warm) / max(1, total - warm))
    low = cfg["lr"] * cfg["min_lr_frac"]
    return low + 0.5 * (cfg["lr"] - low) * (1 + math.cos(math.pi * progress))


def make_optimizer(model: GPT, cfg: dict, device: str):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (decay if p.dim() >= 2 and not name.startswith(("tok.", "pos.")) else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": cfg["weight_decay"]},
              {"params": no_decay, "weight_decay": 0.0}]
    fused = bool(cfg["fused_adam"]) and device.startswith("cuda")
    opt = torch.optim.AdamW(groups, lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]), eps=1e-8, fused=fused)
    desc = (f"decay: {len(decay)} tensors ({sum(p.numel() for p in decay):,}), "
            f"no decay: {len(no_decay)} tensors ({sum(p.numel() for p in no_decay):,}), fused={fused}")
    return opt, desc


def set_speed_flags(cfg: dict) -> None:
    """Set these at the start of every run, because the experiment runner reuses one process."""
    tf32 = bool(cfg["tf32"])
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.set_float32_matmul_precision("high" if tf32 else "highest")


def autocast_ctx(cfg: dict, device: str):
    if cfg["precision"] == "bf16":
        return torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16)
    if cfg["precision"] != "fp32":
        raise ValueError("precision must be fp32 or bf16")
    return nullcontext()


# ---------- training ----------
def train(cfg: dict, resume: bool = False, quiet: bool = False) -> dict:
    device = pick_device(cfg["device"])
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    set_speed_flags(cfg)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    meta = load_meta(cfg["data"])
    mcfg = GPTConfig(**merge(cfg["model"], {"vocab_size": meta["vocab_size"]}))
    model = GPT(mcfg).to(device)
    opt, opt_desc = make_optimizer(model, cfg, device)
    batches = Batches(cfg["data"], mcfg.block_size, cfg["batch_size"], cfg["seed"], device)
    nbytes = np.load(Path(cfg["data"]) / "token_bytes.npy")
    val_all = load_tokens(cfg["data"], "val")
    if cfg.get("eval_bytes"):
        val = eval_set_bytes(val_all, nbytes, cfg["eval_bytes"], meta.get("eot_id"))
    else:
        val = eval_set(val_all, cfg["eval_tokens"])
    if cfg.get("train_bytes"):
        if "train_bytes" not in meta:
            raise ValueError(f"{cfg['data']}/meta.json has no byte counts; run `python -m tinylm.data prepare` again")
        bytes_per_token = meta["train_bytes"] / meta["train_tokens"]
        cfg = merge(cfg, {"tokens": int(cfg["train_bytes"] / bytes_per_token)})

    per_step = cfg["batch_size"] * mcfg.block_size * cfg["grad_accum"]
    total_steps = max(1, math.ceil(cfg["tokens"] / per_step))
    eval_steps = {round(total_steps * (i + 1) / cfg["n_evals"]) for i in range(cfg["n_evals"])}
    step, elapsed = 0, 0.0
    ck = out / "ckpt.pt"
    if resume and ck.exists():
        saved = torch.load(ck, map_location="cpu", weights_only=False)
        saved_hash = saved.get("config_hash") or config_hash(saved["config"], kernel_version=1)
        if saved_hash != config_hash(cfg):
            if not quiet:
                print("Checkpoint is from a different configuration; starting this run from scratch")
            resume = False
        del saved
    if resume and ck.exists():
        state = torch.load(ck, map_location="cpu", weights_only=False)
        if state.get("done") and not (out / "summary.json").exists():
            if not quiet:
                print("Finished checkpoint without a summary; training this run again from scratch")
            resume = False
        elif state.get("done"):
            if not quiet:
                print("Run already finished; returning its saved summary")
            return json.loads((out / "summary.json").read_text())
    if resume and ck.exists():
        state = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        batches.set_state(state["sampler"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if device.startswith("cuda") and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([t.cpu() for t in state["cuda_rng"]])
        step, elapsed = state["step"], state["elapsed"]
        if not quiet:
            print(f"Resumed at step {step}")

    fwd = model
    if cfg["compile"]:
        fwd = torch.compile(model)
    ctx = autocast_ctx(cfg, device)
    sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)

    summary = {
        "status": "ok", "seed": cfg["seed"], "git": git_commit(), "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else platform.processor() or "cpu",
        "params": model.num_params(), "nonemb_params": model.num_nonembedding(),
        "tokens": total_steps * per_step, "steps": total_steps, "optimizer": opt_desc,
    }
    if not quiet:
        print(f"{summary['params']:,} parameters ({summary['nonemb_params']:,} without embeddings), "
              f"{total_steps} steps of {per_step:,} tokens on {device}")
        print(opt_desc)

    log_path, eval_path = out / "log.csv", out / "eval.csv"
    mode = "a" if (resume and step > 0) else "w"
    if mode == "a":
        for path in (log_path, eval_path):
            if path.exists():
                with open(path, newline="") as f:
                    kept = [r for i, r in enumerate(csv.reader(f)) if i == 0 or int(r[0]) <= step]
                with open(path, "w", newline="") as f:
                    csv.writer(f).writerows(kept)
    logf = open(log_path, mode, newline="")
    evalf = open(eval_path, mode, newline="")
    logw, evalw = csv.writer(logf), csv.writer(evalf)
    if mode == "w":
        logw.writerow(["step", "tokens", "loss", "lr", "grad_norm", "tok_per_s", "mem_mb", "elapsed_s"])
        evalw.writerow(["step", "tokens", "elapsed_s", "val_loss", "bpb"])

    rates: list[float] = []
    model.train()
    sync()
    t_mark, tok_mark, last_ckpt = time.perf_counter(), 0, time.perf_counter()
    loss_val = float("nan")
    try:
        while step < total_steps:
            lr = lr_at(step, total_steps, cfg)
            for g in opt.param_groups:
                g["lr"] = lr
            for _ in range(cfg["grad_accum"]):
                x, y = batches.next()
                with ctx:
                    _, loss = fwd(x, y)
                (loss / cfg["grad_accum"]).backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            tok_mark += per_step

            if step % cfg["log_every"] == 0 or step == total_steps or step in eval_steps:
                loss_val = float(loss.detach())
                sync()
                now = time.perf_counter()
                dt = now - t_mark
                elapsed += dt
                rate = tok_mark / dt if dt > 0 else 0.0
                if step > 0.1 * total_steps:
                    rates.append(rate)
                if not math.isfinite(loss_val):
                    summary.update(status="diverged", diverged_at=step)
                    break
                mem = torch.cuda.max_memory_allocated() / 2**20 if device.startswith("cuda") else 0.0
                logw.writerow([step, step * per_step, f"{loss_val:.4f}", f"{lr:.3e}", f"{float(gnorm):.3f}",
                               f"{rate:.0f}", f"{mem:.0f}", f"{elapsed:.1f}"])
                logf.flush()
                if not quiet:
                    print(f"step {step:5d}/{total_steps}  loss {loss_val:.4f}  lr {lr:.2e}  "
                          f"{rate / 1e3:.1f}k tok/s  {mem:.0f} MB", flush=True)
                if step in eval_steps:
                    r = bits_per_byte(model, val, nbytes, mcfg.block_size, cfg["eval_batch"], device, ctx)
                    evalw.writerow([step, step * per_step, f"{elapsed:.1f}", f"{r['loss']:.4f}", f"{r['bpb']:.4f}"])
                    evalf.flush()
                if time.perf_counter() - last_ckpt > cfg["ckpt_minutes"] * 60:
                    save_ckpt(ck, model, opt, batches, step, elapsed, cfg)
                    last_ckpt = time.perf_counter()
                sync()
                t_mark, tok_mark = time.perf_counter(), 0
    except torch.cuda.OutOfMemoryError:
        summary["status"] = "oom"
    except Exception as e:  # compile failures surface on the first forward pass
        if cfg["compile"] and step == 0:
            summary.update(status="compile_failed", error=str(e)[:300])
        else:
            raise
    finally:
        logf.close()
        evalf.close()

    if summary["status"] == "ok":
        final = bits_per_byte(model, val, nbytes, mcfg.block_size, cfg["eval_batch"], device, ctx)
        save_ckpt(ck, model, opt, batches, step, elapsed, cfg, done=True)
        summary.update(train_loss=loss_val, val_loss=final["loss"], bpb=final["bpb"])
    summary.update(
        wall_s=round(elapsed, 1),
        tok_per_s=round(float(np.median(rates)), 1) if rates else 0.0,
        peak_mem_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1) if device.startswith("cuda") else 0.0,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    del model, fwd, opt
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    if cfg["compile"]:
        torch._dynamo.reset()
    return summary


def save_ckpt(path: Path, model, opt, batches, step, elapsed, cfg, done=False) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sampler": batches.state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, "step": step, "elapsed": elapsed,
                "config": cfg, "config_hash": config_hash(cfg), "model_config": model.config_dict(),
                "done": done}, tmp)
    tmp.replace(path)


def load_model(run_dir: str | Path, device: str = "cpu") -> tuple[GPT, dict]:
    state = torch.load(Path(run_dir) / "ckpt.pt", map_location=device, weights_only=False)
    model = GPT(GPTConfig(**state["model_config"])).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, state["config"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Train one TinyLM model")
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="Overrides such as model.pos=rope lr=3e-4")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    print(json.dumps(train(cfg, resume=args.resume), indent=2))


if __name__ == "__main__":
    main()
