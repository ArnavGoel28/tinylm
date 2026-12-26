"""Byte-level BPE tokenizer, written from scratch.

Token ids 0-255 are raw bytes. Merge number i creates id 256 + i.
The end-of-text token gets the last id and is never produced from ordinary text.
"""
from __future__ import annotations

import argparse
import heapq
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import regex as re

# GPT-2's split pattern, changed so that combining marks (\p{M}) stay inside words.
PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+"""
EOT = "<|endoftext|>"


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i, n = [], 0, len(ids)
    a, b = pair
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class Tokenizer:
    def __init__(self, merges: list[tuple[int, int]], pattern: str = PATTERN):
        self.merges = [tuple(m) for m in merges]
        self.pattern = pattern
        self._pat = re.compile(pattern)
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            vocab.append(vocab[a] + vocab[b])
        self.vocab = vocab
        self.eot_id = len(vocab)
        self.vocab_size = len(vocab) + 1
        self._cache: dict[str, list[int]] = {}

    # ---------- training ----------
    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int, verbose: bool = False) -> "Tokenizer":
        """Learn merges until the vocabulary (bytes + merges + end-of-text) reaches vocab_size."""
        n_merges = vocab_size - 256 - 1
        if n_merges < 0:
            raise ValueError("vocab_size must be at least 257")
        pat = re.compile(PATTERN)
        counts: Counter[str] = Counter()
        for t in texts:
            counts.update(pat.findall(t.replace(EOT, "")))

        words = [list(c.encode("utf-8")) for c in counts]
        freqs = list(counts.values())
        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, w in enumerate(words):
            f = freqs[wi]
            for p in zip(w, w[1:]):
                pair_counts[p] += f
                where[p].add(wi)

        # Max-heap by count; ties go to the smallest pair, so training is deterministic.
        heap = [(-c, p[0], p[1]) for p, c in pair_counts.items()]
        heapq.heapify(heap)
        merges: list[tuple[int, int]] = []
        while len(merges) < n_merges and heap:
            negc, a, b = heapq.heappop(heap)
            pair = (a, b)
            if pair_counts.get(pair, 0) != -negc:
                continue  # stale entry
            if -negc < 2:
                break
            new_id = 256 + len(merges)
            merges.append(pair)
            changed: set[tuple[int, int]] = set()
            for wi in list(where.pop(pair, ())):
                w = words[wi]
                if len(w) < 2:
                    continue
                nw = _merge(w, pair, new_id)
                if nw == w:
                    continue
                f = freqs[wi]
                for p in zip(w, w[1:]):
                    pair_counts[p] -= f
                    changed.add(p)
                for p in zip(nw, nw[1:]):
                    pair_counts[p] += f
                    where[p].add(wi)
                    changed.add(p)
                words[wi] = nw
            pair_counts.pop(pair, None)
            for p in changed:
                c = pair_counts.get(p, 0)
                if c > 0:
                    heapq.heappush(heap, (-c, p[0], p[1]))
                else:
                    pair_counts.pop(p, None)
            if verbose and len(merges) % 500 == 0:
                print(f"  {len(merges)}/{n_merges} merges")
        return cls(merges)

    # ---------- encoding ----------
    def _encode_chunk(self, chunk: str) -> list[int]:
        hit = self._cache.get(chunk)
        if hit is not None:
            return hit
        ids = list(chunk.encode("utf-8"))
        ranks = self.ranks
        while len(ids) >= 2:
            best, best_rank = None, None
            for p in zip(ids, ids[1:]):
                r = ranks.get(p)
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = p, r
            if best is None:
                break
            ids = _merge(ids, best, 256 + best_rank)
        if len(self._cache) < 500_000:
            self._cache[chunk] = ids
        return ids

    def encode(self, text: str, allow_eot: bool = False) -> list[int]:
        """Encode text. The literal end-of-text string becomes the special token only if allow_eot is True."""
        parts = text.split(EOT) if allow_eot else [text]
        out: list[int] = []
        for i, part in enumerate(parts):
            if i:
                out.append(self.eot_id)
            for chunk in self._pat.findall(part):
                out.extend(self._encode_chunk(chunk))
        return out

    def token_bytes(self, i: int) -> bytes:
        return b"" if i == self.eot_id else self.vocab[i]

    def decode(self, ids: Iterable[int]) -> str:
        parts = [EOT.encode() if i == self.eot_id else self.vocab[i] for i in ids]
        return b"".join(parts).decode("utf-8", errors="replace")

    def byte_lengths(self) -> list[int]:
        """UTF-8 byte length of every token id; end-of-text counts as 0."""
        return [len(v) for v in self.vocab] + [0]

    # ---------- storage ----------
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = {"version": 1, "type": "bpe", "pattern": self.pattern,
                "merges": [list(m) for m in self.merges], "special": {EOT: self.eot_id}}
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Tokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") != 1 or data.get("type") != "bpe":
            raise ValueError(f"Unsupported tokenizer file: {path}")
        tok = cls([tuple(m) for m in data["merges"]], data["pattern"])
        if data["special"][EOT] != tok.eot_id:
            raise ValueError("End-of-text id does not match the merges")
        return tok


class CharTokenizer:
    """Character-level tokenizer for the Shakespeare check, as in Karpathy's video."""

    def __init__(self, chars: list[str]):
        self.chars = chars
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.vocab_size = len(chars)
        self.eot_id = None

    def encode(self, text: str, allow_eot: bool = False) -> list[int]:
        return [self.stoi[c] for c in text]

    def decode(self, ids: Iterable[int]) -> str:
        return "".join(self.chars[i] for i in ids)

    def byte_lengths(self) -> list[int]:
        return [len(c.encode("utf-8")) for c in self.chars]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"version": 1, "type": "char", "chars": self.chars}), encoding="utf-8")


def load_any(path: str | Path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return CharTokenizer(data["chars"]) if data.get("type") == "char" else Tokenizer.load(path)


def _read_sample(path: Path, mb: float) -> list[str]:
    with open(path, encoding="utf-8") as f:
        text = f.read(int(mb * 1_000_000))
    return text.split(EOT)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--vocab", type=int, required=True)
    t.add_argument("--text", default="data/raw/train.txt")
    t.add_argument("--sample-mb", type=float, default=20)
    t.add_argument("--out", default=None)
    e = sub.add_parser("show", help="Show how a tokenizer splits some text")
    e.add_argument("--tok", required=True)
    e.add_argument("text")
    args = ap.parse_args()
    if args.cmd == "train":
        import time
        t0 = time.time()
        tok = Tokenizer.train(_read_sample(Path(args.text), args.sample_mb), args.vocab, verbose=True)
        out = args.out or f"data/tokenizer-{args.vocab}.json"
        tok.save(out)
        print(f"Saved {out}: {tok.vocab_size} tokens in {time.time() - t0:.0f}s")
    else:
        tok = load_any(args.tok)
        ids = tok.encode(args.text)
        sys.stdout.reconfigure(errors="replace")  # a Windows pipe cannot print every character
        print(f"{len(ids)} tokens:", " | ".join(repr(tok.decode([i])) for i in ids))


if __name__ == "__main__":
    main()
