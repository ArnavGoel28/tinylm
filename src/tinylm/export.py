"""Export a trained run to ONNX for the browser demo, and check it matches PyTorch.

  python -m tinylm.export --run ablate-final
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from .data import load_meta
from .model import RMSNorm
from .train import load_model


class LogitsOnly(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, idx):
        return self.model(idx)[0]


def export(run: str, out: str = "web") -> dict:
    model, cfg = load_model(Path("runs") / run, "cpu")
    model.float().eval()
    model.cfg.attn = "manual"      # plain operations export most reliably
    model.cfg.kernels = "simple"   # complex-number RoPE has no ONNX equivalent; the maths is identical
    for m in model.modules():
        if isinstance(m, RMSNorm):
            m.fast = False
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "model.onnx"
    dummy = torch.randint(0, model.cfg.vocab_size, (1, 16))
    torch.onnx.export(LogitsOnly(model), (dummy,), str(path), input_names=["idx"], output_names=["logits"],
                      dynamic_axes={"idx": {1: "T"}, "logits": {1: "T"}}, opset_version=17, dynamo=False)
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path))
    test = torch.randint(0, model.cfg.vocab_size, (1, min(40, model.cfg.block_size)))
    ref = model(test)[0].detach().numpy()
    got = sess.run(None, {"idx": test.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    meta = load_meta(cfg["data"])
    shutil.copy(meta["tokenizer"], out / "tokenizer.json")
    info = {"run": run, "params": model.num_params(), "block_size": model.cfg.block_size, "vocab_size": model.cfg.vocab_size,
            "eot_id": meta["eot_id"], "max_abs_diff": diff, "size_mb": round(path.stat().st_size / 2**20, 2)}
    (out / "model.json").write_text(json.dumps(info, indent=2))
    if diff > 1e-3:
        raise SystemExit(f"ONNX output differs from PyTorch by {diff}")
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="web")
    print(json.dumps(export(**vars(ap.parse_args())), indent=2))


if __name__ == "__main__":
    main()
