import csv
import json
import math

import numpy as np
import pytest
import torch

from tinylm.evaluate import bits_per_byte, eval_set_bytes
from tinylm.train import DEFAULTS, lr_at, merge, parse_sets, train

TINY = {"tokens": 60_000, "batch_size": 8, "n_evals": 2, "eval_tokens": 3_000, "log_every": 5,
        "device": "cpu", "model": {"n_layer": 2, "d_model": 32, "n_head": 4, "block_size": 32}}


def cfg(**over):
    return merge(merge(DEFAULTS, TINY), over)


def test_parse_sets():
    assert parse_sets(["model.pos=rope", "lr=3e-4", "tf32=true"]) == {"model": {"pos": "rope"}, "lr": 3e-4, "tf32": True}
    assert parse_sets(["out=runs/inf", "data=nan", "x=1.5e+3"]) == {"out": "runs/inf", "data": "nan", "x": 1500.0}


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
    assert resumed["bpb"] == full["bpb"]                       # exact: same data order and random state
    steps = [int(r["step"]) for r in csv.DictReader(open("runs/part/log.csv"))]
    assert steps == sorted(set(steps))                         # no step logged twice after resuming
    assert [r["bpb"] for r in csv.DictReader(open("runs/part/eval.csv"))] == \
           [r["bpb"] for r in csv.DictReader(open("runs/full/eval.csv"))]


def test_resume_with_dropout_is_exact(dataset, monkeypatch):
    c0 = cfg(out="runs/dfull", model={**TINY["model"], "dropout": 0.2})
    full = train(c0, quiet=True)
    import tinylm.train as T
    calls = {"n": 0}
    real = T.Batches.next

    def stop_midway(self):
        calls["n"] += 1
        if calls["n"] == 90:
            raise KeyboardInterrupt
        return real(self)

    monkeypatch.setattr(T.Batches, "next", stop_midway)
    c = cfg(out="runs/dpart", ckpt_minutes=0, model={**TINY["model"], "dropout": 0.2})
    with pytest.raises(KeyboardInterrupt):
        train(c, quiet=True)
    monkeypatch.setattr(T.Batches, "next", real)
    assert train(c, resume=True, quiet=True)["bpb"] == full["bpb"]


def test_resume_of_finished_run_keeps_its_summary(dataset):
    c = cfg(out="runs/done")
    first = train(c, quiet=True)
    again = train(c, resume=True, quiet=True)
    assert again == first and again["tok_per_s"] > 0


def test_resume_with_changed_config_starts_fresh(dataset):
    train(cfg(out="runs/chg", ckpt_minutes=0), quiet=True)
    other = train(cfg(out="runs/chg", lr=3e-4), resume=True, quiet=True)
    fresh = train(cfg(out="runs/chg2", lr=3e-4), quiet=True)
    assert other["bpb"] == fresh["bpb"]


def test_byte_budget_and_byte_eval(dataset):
    s = train(cfg(out="runs/bytes", tokens=None, train_bytes=40_000, eval_bytes=2_000), quiet=True)
    meta = json.loads(open("data/tok4096/meta.json").read())
    want = int(40_000 / (meta["train_bytes"] / meta["train_tokens"]))   # bytes -> tokens at this tokenizer's rate
    assert s["status"] == "ok" and s["tokens"] == math.ceil(want / 256) * 256  # rounded up to whole steps


def test_config_hash_ignores_paths_and_logging():
    from tinylm.train import config_hash
    a = cfg(out="runs/x", log_every=5)
    assert config_hash(a) == config_hash(cfg(out="runs/y", log_every=50, device="cuda"))
    assert config_hash(a) != config_hash(cfg(lr=2e-3))
    fast = cfg(model={**TINY["model"], "kernels": "fast"})
    assert config_hash(fast) != config_hash(fast, kernel_version=1)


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


def test_eval_set_bytes_same_text_for_any_tokenizer():
    from tinylm.tokenizer import EOT, Tokenizer
    stories = ["Once upon a time there was a cat. " * 3, "Lily had a red ball and a blue kite. " * 2, "The end. " * 4] * 20
    toks = []
    for vocab in (300, 600):
        t = Tokenizer.train(stories, vocab)
        ids = []
        for s in stories:
            ids += t.encode(s) + [t.eot_id]
        sel = eval_set_bytes(np.array(ids), np.array(t.byte_lengths()), 500, t.eot_id)
        assert sel[-1] == t.eot_id and sel[0] == t.eot_id           # starts and ends on a story boundary
        toks.append(t.decode(sel[1:].tolist()))                     # the scored tokens: everything after the first
    assert toks[0] == toks[1]                                        # identical text, different tokens
