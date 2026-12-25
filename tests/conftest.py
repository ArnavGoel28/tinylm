import json

import numpy as np
import pytest


def make_dataset(root, vocab=300, n_train=60_000, n_val=6_000, seed=0):
    """A small fake dataset with a learnable pattern (each token often follows the previous one)."""
    rng = np.random.default_rng(seed)
    d = root / "data" / "tok4096"
    d.mkdir(parents=True, exist_ok=True)
    nbytes = np.ones(vocab, dtype=np.int64)
    nbytes[-1] = 0
    meta = {"vocab_size": vocab, "eot_id": vocab - 1, "tokenizer": "none"}
    for split, n in (("train", n_train), ("val", n_val)):
        t = np.cumsum(rng.integers(0, 3, n)) % (vocab - 1)
        t[rng.random(n) < 0.02] = vocab - 1
        t.astype(np.uint16).tofile(d / f"{split}.bin")
        meta[f"{split}_tokens"], meta[f"{split}_bytes"] = n, int(nbytes[t].sum())
    np.save(d / "token_bytes.npy", nbytes)
    (d / "meta.json").write_text(json.dumps(meta))
    return d


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return make_dataset(tmp_path)
