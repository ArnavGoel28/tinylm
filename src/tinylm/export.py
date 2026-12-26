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


class LogitsAndAttention(torch.nn.Module):
    """Logits, plus how much the newest token attends to each token (last layer, mean of its heads)."""
    def __init__(self, model):
        super().__init__()
        self.model = model
        model.blocks[-1].attn.capture = True

    def forward(self, idx):
        logits = self.model(idx)[0]
        return logits, self.model.blocks[-1].attn.last_att[0, :, -1].mean(0)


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
    wrapped = LogitsAndAttention(model)
    torch.onnx.export(wrapped, (dummy,), str(path), input_names=["idx"], output_names=["logits", "att"],
                      dynamic_axes={"idx": {1: "T"}, "logits": {1: "T"}, "att": {0: "T"}}, opset_version=17, dynamo=False)
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path))
    test = torch.randint(0, model.cfg.vocab_size, (1, min(40, model.cfg.block_size)))
    got = sess.run(None, {"idx": test.numpy()})
    diff = max(float(np.abs(r.detach().numpy() - g).max()) for r, g in zip(wrapped(test), got))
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
