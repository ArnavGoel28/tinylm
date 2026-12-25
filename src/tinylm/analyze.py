"""Samples, a memorization check and attention maps for a trained run.

  python -m tinylm.analyze --run ablate-final --prompts "Once upon a time" "Lily wanted to"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from .data import load_meta, load_tokens  # noqa: E402
from .tokenizer import load_any  # noqa: E402
from .train import load_model, pick_device  # noqa: E402

N = 8
P = np.uint64(1_000_003)


def ngram_hashes(tokens: np.ndarray, n: int = N) -> np.ndarray:
    """Hash every n-gram of a token array into one uint64 (wrapping arithmetic)."""
    t = np.asarray(tokens, dtype=np.uint64)
    if len(t) < n:
        return np.empty(0, dtype=np.uint64)
    h = np.zeros(len(t) - n + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(n):
            h = h * P + t[k:len(t) - n + 1 + k] + np.uint64(1)
    return h


def overlap_with_train(query: np.ndarray, train: np.ndarray, chunk: int = 20_000_000) -> float:
    """Share of the query n-grams that also appear somewhere in the training tokens."""
    q = np.unique(query)
    if len(q) == 0:
        return float("nan")
    found = np.zeros(len(q), dtype=bool)
    for s in range(0, len(train), chunk):
        h = np.unique(ngram_hashes(np.asarray(train[s:s + chunk + N - 1])))
        found |= np.isin(q, h, assume_unique=True)
    hits = found[np.searchsorted(q, query)]
    return float(hits.mean())


def memorization(model, tok, data_dir: str, device: str, n_samples: int, length: int, eot) -> dict:
    train = load_tokens(data_dir, "train")
    val = np.asarray(load_tokens(data_dir, "val"))
    gens = []
    print(f"Generating {n_samples} samples for the memorization check", flush=True)
    for i in range(n_samples):
        start = torch.tensor([[eot if eot is not None else 0]], device=device)
        out = model.generate(start, length, temperature=0.8, top_k=50, seed=1000 + i, stop_id=eot)
        gens.append(out[0, 1:].cpu().numpy())
    print("Comparing 8-grams with the training data", flush=True)
    gen_h = np.concatenate([ngram_hashes(g) for g in gens])
    rng = np.random.default_rng(0)
    starts = rng.integers(0, len(val) - length, n_samples)
    val_h = np.concatenate([ngram_hashes(val[s:s + length]) for s in starts])
    return {"generated_8gram_overlap": overlap_with_train(gen_h, train),
            "heldout_8gram_overlap": overlap_with_train(val_h, train),
            "samples": n_samples,
            "note": "Compare the two: TinyStories is formulaic, so unseen human stories also share many 8-grams."}


def attention_maps(model, tok, prompt: str, device: str, out: Path) -> Path:
    ids = tok.encode(prompt)[: model.cfg.block_size]
    for b in model.blocks:
        b.attn.capture = True
    with torch.no_grad():
        model(torch.tensor([ids], device=device))
    maps = [b.attn.last_att[0].float().cpu().numpy() for b in model.blocks]  # each (H, T, T)
    for b in model.blocks:
        b.attn.capture, b.attn.last_att = False, None
    labels = [tok.decode([i]) for i in ids]
    L, H = len(maps), maps[0].shape[0]
    fig, axes = plt.subplots(L, H, figsize=(1.6 * H, 1.6 * L))
    axes = np.atleast_2d(axes)
    for l in range(L):
        for h in range(H):
            ax = axes[l, h]
            ax.imshow(maps[l][h], cmap="Greens", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if h == 0:
                ax.set_ylabel(f"layer {l}", fontsize=8)
            if l == 0:
                ax.set_title(f"head {h}", fontsize=8)
    fig.suptitle(f"Attention for: {prompt!r}", x=0.01, ha="left")
    png = out / "attention.png"
    fig.savefig(png, bbox_inches="tight", dpi=120)
    plt.close(fig)
    (out / "attention.json").write_text(json.dumps({"tokens": labels, "layers": [m.round(4).tolist() for m in maps]}))
    return png


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze a trained run")
    ap.add_argument("--run", required=True, help="Run name, as in results/runs.csv")
    ap.add_argument("--prompts", nargs="*", default=["Once upon a time", "Lily wanted to"])
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--length", type=int, default=200)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = pick_device(args.device)
    model, cfg = load_model(Path("runs") / args.run, device)
    meta = load_meta(cfg["data"])
    tok = load_any(meta["tokenizer"])
    out = Path("results") / "analysis" / args.run
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"# Samples from {args.run}\n"]
    for p in args.prompts:
        ids = torch.tensor([tok.encode(p)], device=device)
        for s in range(3):
            text = tok.decode(model.generate(ids, 150, seed=s, stop_id=meta["eot_id"])[0].tolist())
            lines.append(f"**Prompt:** {p} (seed {s})\n\n> {text.replace(chr(10), ' ')}\n")
    (out / "samples.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote samples", flush=True)
    mem = memorization(model, tok, cfg["data"], device, args.samples, args.length, meta["eot_id"])
    (out / "memorization.json").write_text(json.dumps(mem, indent=2))
    print("Wrote memorization check", flush=True)
    attention_maps(model, tok, args.prompts[0], device, out)
    print(json.dumps(mem, indent=2))
    print(f"Wrote samples, memorization and attention to {out}")


if __name__ == "__main__":
    main()
