"""Generate text from a trained run.

  python -m tinylm.sample --run ablate-final --prompt "Once upon a time"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from .data import load_meta
from .tokenizer import load_any
from .train import load_model, pick_device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = pick_device(args.device)
    model, cfg = load_model(Path("runs") / args.run, device)
    meta = load_meta(cfg["data"])
    tok = load_any(meta["tokenizer"])
    ids = torch.tensor([tok.encode(args.prompt)], device=device)
    out = model.generate(ids, args.tokens, args.temperature, args.top_k, args.top_p, args.seed,
                         stop_id=meta["eot_id"])
    sys.stdout.reconfigure(errors="replace")  # a Windows pipe cannot print every character
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
