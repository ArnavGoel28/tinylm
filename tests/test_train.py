import csv
import json
import math

import numpy as np
import pytest
import torch

from tinylm.evaluate import bits_per_byte
from tinylm.train import DEFAULTS, lr_at, merge, parse_sets, train

TINY = {"tokens": 60_000, "batch_size": 8, "n_evals": 2, "eval_tokens": 3_000, "log_every": 5,
        "device": "cpu", "model": {"n_layer": 2, "d_model": 32, "n_head": 4, "block_size": 32}}


def cfg(**over):
    return merge(merge(DEFAULTS, TINY), over)


def test_parse_sets():
    assert parse_sets(["model.pos=rope", "lr=3e-4", "tf32=true"]) == {"model": {"pos": "rope"}, "lr": 3e-4, "tf32": True}


def test_schedule():
    c = merge(DEFAULTS, {"lr": 1e-3, "warmup_frac": 0.1, "min_lr_frac": 0.1})
    assert lr_at(0, 100, c) == pytest.approx(1e-4)
    assert lr_at(9, 100, c) == pytest.approx(1e-3)
    assert lr_at(100, 100, c) == pytest.approx(1e-4)


def test_train_learns_and_logs(dataset):
    s = train(cfg(out="runs/a"), quiet=True)
    assert s["status"] == "ok"
    assert s["bpb"] < math.log2(300)  # better than guessing uniformly
    rows = list(csv.DictReader(open("runs/a/log.csv")))
    assert set(rows[0]) == {"step", "tokens", "loss", "lr", "grad_norm", "tok_per_s", "mem_mb", "elapsed_s"}
    assert float(rows[-1]["loss"]) < float(rows[0]["loss"])
    assert len(list(csv.DictReader(open("runs/a/eval.csv")))) == 2
    assert "decay:" in s["optimizer"]


def test_token_budget_not_steps(dataset):
    a = train(cfg(out="runs/b1", batch_size=8), quiet=True)
    b = train(cfg(out="runs/b2", batch_size=4, grad_accum=2), quiet=True)
    c = train(cfg(out="runs/b3", batch_size=16), quiet=True)
    assert a["tokens"] == b["tokens"]
    assert abs(c["tokens"] - a["tokens"]) <= 16 * 32


def test_every_switch(dataset):
    for over in ({"precision": "bf16"}, {"tf32": True}, {"fused_adam": True}, {"model": {"attn": "sdpa"}}):
        assert train(cfg(out="runs/sw", tokens=10_000, **over), quiet=True)["status"] == "ok"


def test_same_seed_same_result(dataset):
    a = train(cfg(out="runs/s1"), quiet=True)
    b = train(cfg(out="runs/s2"), quiet=True)
    assert a["bpb"] == pytest.approx(b["bpb"], rel=1e-5)


def test_resume_continues(dataset, monkeypatch):
    full = train(cfg(out="runs/full"), quiet=True)
    import tinylm.train as T
    calls = {"n": 0}
    real = T.Batches.next

    def stop_midway(self):
        calls["n"] += 1
        if calls["n"] == 120:
            raise KeyboardInterrupt
        return real(self)

    monkeypatch.setattr(T.Batches, "next", stop_midway)
    c = cfg(out="runs/part", ckpt_minutes=0)
    with pytest.raises(KeyboardInterrupt):
        train(c, quiet=True)
    monkeypatch.setattr(T.Batches, "next", real)
    resumed = train(c, resume=True, quiet=True)
    assert resumed["status"] == "ok"
    assert resumed["bpb"] == pytest.approx(full["bpb"], rel=0.02)


class Uniform(torch.nn.Module):
    def __init__(self, v):
        super().__init__()
        self.v = v

    def forward(self, x, y=None, reduction="mean"):
        logits = torch.zeros(*x.shape, self.v)
        return logits, torch.nn.functional.cross_entropy(logits.view(-1, self.v), y.reshape(-1), reduction=reduction)


def test_bits_per_byte_hand_example():
    toks = np.array([0, 1, 2, 3, 4, 0, 1], dtype=np.int64)      # 6 predictions
    nbytes = np.array([1, 2, 3, 1, 1])                          # predicted tokens 1,2,3,4,0,1 -> 2+3+1+1+1+2 = 10 bytes
    r = bits_per_byte(Uniform(5), toks, nbytes, block=4, batch=2, device="cpu")
    assert r["tokens"] == 6 and r["bytes"] == 10
    assert r["loss"] == pytest.approx(math.log(5))
    assert r["bpb"] == pytest.approx(6 * math.log(5) / (math.log(2) * 10))
