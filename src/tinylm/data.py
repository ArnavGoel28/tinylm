"""Download and tokenize data, and sample training batches.

Each prepared dataset is a folder with:
  train.bin, val.bin   token ids as uint16
  token_bytes.npy      UTF-8 byte length of each token id (for bits per byte)
  meta.json            vocabulary size, end-of-text id, token and byte counts
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from .tokenizer import EOT, CharTokenizer, Tokenizer

RAW = Path("data/raw")
SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


# ---------- download ----------
def download_tinystories(max_mb: float) -> None:
    from datasets import load_dataset

    RAW.mkdir(parents=True, exist_ok=True)
    for split, limit in (("train", max_mb), ("validation", None)):
        out = RAW / ("train.txt" if split == "train" else "val.txt")
        ds = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
        written = 0
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            for row in ds:
                story = row["text"].replace(EOT, "").strip()
                if not story:
                    continue
                s = story + EOT
                f.write(s)
                written += len(s.encode("utf-8"))
                if limit and written >= limit * 1_000_000:
                    break
        print(f"{out}: {written / 1e6:.1f} MB")


def download_shakespeare() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / "shakespeare.txt"
    urllib.request.urlretrieve(SHAKESPEARE_URL, out)
    print(f"{out}: {out.stat().st_size / 1e6:.2f} MB")


# ---------- prepare ----------
_TOK: Tokenizer | None = None


def _init(path: str) -> None:
    global _TOK
    _TOK = Tokenizer.load(path)


def _encode_stories(stories: list[str]) -> np.ndarray:
    out: list[int] = []
    for s in stories:
        out.extend(_TOK.encode(s))
        out.append(_TOK.eot_id)
    return np.array(out, dtype=np.uint16)


def _stories(path: Path) -> list[str]:
    return [s for s in path.read_text(encoding="utf-8").split(EOT) if s.strip()]


def prepare_bpe(vocab: int, workers: int) -> Path:
    tok_path = Path(f"data/tokenizer-{vocab}.json")
    tok = Tokenizer.load(tok_path)
    out = Path(f"data/tok{vocab}")
    out.mkdir(parents=True, exist_ok=True)
    nbytes = np.array(tok.byte_lengths(), dtype=np.int64)
    meta = {"tokenizer": tok_path.as_posix(), "vocab_size": tok.vocab_size, "eot_id": tok.eot_id}
    for split in ("train", "val"):
        stories = _stories(RAW / f"{split}.txt")
        batches = [stories[i:i + 2000] for i in range(0, len(stories), 2000)]
        with Pool(workers, initializer=_init, initargs=(str(tok_path),)) as pool, open(out / f"{split}.bin", "wb") as f:
            n = b = 0
            for k, arr in enumerate(pool.imap(_encode_stories, batches)):
                arr.tofile(f)
                n += len(arr)
                b += int(nbytes[arr].sum())
                if k % 50 == 0:
                    print(f"  {split}: {k + 1}/{len(batches)} batches, {n / 1e6:.1f}M tokens", flush=True)
        meta[f"{split}_tokens"], meta[f"{split}_bytes"] = n, b
        print(f"{split}: {n:,} tokens, {b / n:.2f} bytes per token")
    np.save(out / "token_bytes.npy", nbytes)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return out


def prepare_shakespeare() -> Path:
    text = (RAW / "shakespeare.txt").read_text(encoding="utf-8")
    tok = CharTokenizer(sorted(set(text)))
    out = Path("data/shakespeare-char")
    out.mkdir(parents=True, exist_ok=True)
    tok.save(out / "tokenizer.json")
    ids = np.array(tok.encode(text), dtype=np.uint16)
    cut = int(0.9 * len(ids))
    nbytes = np.array(tok.byte_lengths(), dtype=np.int64)
    meta = {"tokenizer": (out / "tokenizer.json").as_posix(), "vocab_size": tok.vocab_size, "eot_id": None}
    for split, arr in (("train", ids[:cut]), ("val", ids[cut:])):
        arr.tofile(out / f"{split}.bin")
        meta[f"{split}_tokens"], meta[f"{split}_bytes"] = len(arr), int(nbytes[arr].sum())
    np.save(out / "token_bytes.npy", nbytes)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{out}: {tok.vocab_size} characters, {cut:,} train tokens")
    return out


# ---------- loading ----------
def load_meta(data_dir: str | Path) -> dict:
    meta = json.loads((Path(data_dir) / "meta.json").read_text())
    if isinstance(meta.get("tokenizer"), str):  # files written on Windows may use backslashes
        meta["tokenizer"] = meta["tokenizer"].replace("\\", "/")
    return meta


def load_tokens(data_dir: str | Path, split: str) -> np.ndarray:
    return np.memmap(Path(data_dir) / f"{split}.bin", dtype=np.uint16, mode="r")


class Batches:
    """Random training windows. The same seed always gives the same sequence of batches."""

    def __init__(self, data_dir: str | Path, block: int, batch: int, seed: int, device: str):
        self.data = load_tokens(data_dir, "train")
        if len(self.data) <= block + 1:
            raise ValueError("Training data is shorter than one block")
        self.block, self.batch, self.device = block, batch, device
        self.rng = np.random.default_rng(seed)

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        ix = self.rng.integers(0, len(self.data) - self.block - 1, self.batch)
        w = np.stack([self.data[i:i + self.block + 1] for i in ix]).astype(np.int64)
        x, y = torch.from_numpy(w[:, :-1]), torch.from_numpy(w[:, 1:])
        if self.device.startswith("cuda"):
            return x.pin_memory().to(self.device, non_blocking=True), y.pin_memory().to(self.device, non_blocking=True)
        return x.to(self.device), y.to(self.device)

    def state(self) -> dict:
        return self.rng.bit_generator.state

    def set_state(self, s: dict) -> None:
        self.rng.bit_generator.state = s


def main() -> None:
    ap = argparse.ArgumentParser(description="Download and prepare data")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--max-mb", type=float, default=400, help="MB of training stories to keep")
    sub.add_parser("shakespeare", help="Download and prepare Tiny Shakespeare (character level)")
    p = sub.add_parser("prepare")
    p.add_argument("--vocab", type=int, required=True)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    if args.cmd == "download":
        download_tinystories(args.max_mb)
    elif args.cmd == "shakespeare":
        download_shakespeare()
        prepare_shakespeare()
    else:
        prepare_bpe(args.vocab, args.workers)


if __name__ == "__main__":
    main()
