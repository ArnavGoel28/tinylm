import csv

from tinylm import experiments, report


def test_smoke_set_runs_once_and_reports(dataset):
    experiments.run_set("smoke", "cpu", False, None)
    rows = list(csv.DictReader(open("results/runs.csv")))
    assert [r["status"] for r in rows] == ["ok", "ok"]
    assert all(r[c] != "" for r in rows for c in ("git", "torch", "params", "bpb", "config"))
    experiments.run_set("smoke", "cpu", False, None)       # finished runs are skipped
    assert len(list(csv.DictReader(open("results/runs.csv")))) == 2
    report.main()
    assert "smoke-tiny-a" in open("results/RESULTS.md").read()


def test_all_sets_build():
    s = experiments.sets(True)
    assert {"speed", "quality", "lr", "ablate", "seeds-baseline", "seeds-final", "tokenizer", "scaling",
            "shakespeare", "lr-wide", "speed-final"} <= set(s)
    assert dict(s["speed-final"])["f1-fast-kernels"]["model"]["kernels"] == "fast"
    assert len(s["scaling"]) == 9
    q = dict(s["quality"])
    assert q["q4-qk-norm"]["model"] == {"attn": "sdpa", "pos": "rope", "norm": "rmsnorm", "mlp": "swiglu",
                                        "qk_norm": True}


def test_final_lr_comes_from_best_lr_run(dataset, monkeypatch):
    from tinylm.train import DEFAULTS
    experiments.append_row({"run": "lr-lr-0.002", "set": "lr", "status": "ok", "bpb": "1.10",
                            "config": '{"lr": 0.002}'})
    experiments.append_row({"run": "lr-lr-0.0006", "set": "lr", "status": "ok", "bpb": "1.20",
                            "config": '{"lr": 0.0006}'})
    assert experiments.best_lr() == 0.002
    assert dict(experiments.sets(False)["ablate"])["final"]["lr"] == 0.002
    monkeypatch.setattr(experiments, "FINAL_LR", 3e-4)
    assert experiments.best_lr() == 3e-4


def test_rerun_only_when_configuration_changes(dataset, monkeypatch):
    monkeypatch.setattr(experiments, "FIXED_BUDGET_SETS", set())   # allow --tokens on the tiny set for this test
    experiments.run_set("smoke", "cpu", False, None)
    experiments.run_set("smoke", "cpu", False, 100_000)          # different budget: both runs are redone
    rows = list(csv.DictReader(open("results/runs.csv")))
    assert len(rows) == 4 and all(r["config_hash"] for r in rows)
    experiments.run_set("smoke", "cpu", False, 100_000)          # same budget again: skipped
    assert len(list(csv.DictReader(open("results/runs.csv")))) == 4


def test_fixed_budget_sets_refuse_tokens_override(dataset):
    import pytest
    with pytest.raises(SystemExit):
        experiments.run_set("scaling", "cpu", False, 5_000_000)


def test_failed_run_is_recorded_and_the_rest_continue(dataset, monkeypatch):
    real = experiments.train

    def flaky(cfg, resume=False):
        if cfg["out"].endswith("tiny-a"):
            raise RuntimeError("boom")
        return real(cfg, resume=resume)

    monkeypatch.setattr(experiments, "train", flaky)
    experiments.run_set("smoke", "cpu", False, None)
    rows = {r["run"]: r for r in csv.DictReader(open("results/runs.csv"))}
    assert rows["smoke-tiny-a"]["status"] == "error" and "boom" in rows["smoke-tiny-a"]["error"]
    assert rows["smoke-tiny-b"]["status"] == "ok"


def test_old_csv_header_is_upgraded(dataset):
    import os
    os.makedirs("results", exist_ok=True)
    old = [c for c in experiments.COLUMNS if c not in ("config_hash", "error")]
    with open("results/runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=old)
        w.writeheader()
        w.writerow({"run": "old", "set": "x", "status": "ok", "bpb": "1.0", "config": "{}"})
    experiments.append_row({"run": "new", "set": "x", "status": "ok", "bpb": "0.9", "config_hash": "abc"})
    rows = list(csv.DictReader(open("results/runs.csv")))
    assert [r["run"] for r in rows] == ["old", "new"] and rows[1]["config_hash"] == "abc"


def test_best_lr_includes_the_wide_sweep(dataset):
    experiments.append_row({"run": "lr-lr-0.004", "set": "lr", "status": "ok", "bpb": "0.70", "config": '{"lr": 0.004}'})
    experiments.append_row({"run": "lr-wide-lr-0.008", "set": "lr-wide", "status": "ok", "bpb": "0.69",
                            "config": '{"lr": 0.008}'})
    assert experiments.best_lr() == 0.008


def test_report_handles_every_set(dataset):
    import json
    from tinylm.train import DEFAULTS, config_hash, merge
    i = 0
    for name, runs in experiments.sets(True).items():
        for rn, over in runs:
            i += 1
            full = f"{name}-{rn}"
            c = merge(merge(merge(DEFAULTS, {"tokens": experiments.TOKENS}), over), {"out": f"runs/{full}"})
            status = "diverged" if full == "lr-wide-lr-0.016" else "ok"
            experiments.append_row({"run": full, "set": name, "status": status, "bpb": str(0.7 + i / 1000),
                                    "val_loss": "2.0", "tok_per_s": "100000", "peak_mem_mb": "2000",
                                    "params": "5000000", "nonemb_params": str(1_000_000 * (1 + i % 3)),
                                    "tokens": str(c["tokens"]), "wall_s": "100", "config_hash": config_hash(c),
                                    "config": json.dumps({k: v for k, v in c.items() if k != "out"})})
    # a quick trial with a different budget must not replace the real run in the charts
    trial = merge(merge(DEFAULTS, {"tokens": 1000}), dict(experiments.sets(True)["quality"])["q0-gpt2-style"])
    experiments.append_row({"run": "quality-q0-gpt2-style", "set": "quality", "status": "ok", "bpb": "9.9",
                            "config_hash": config_hash(trial), "config": json.dumps(trial)})
    rows = report.load()
    assert rows["quality-q0-gpt2-style"]["bpb"] != 9.9
    report.main()
    text = open("results/RESULTS.md").read()
    assert "did not finish: lr-wide-lr-0.016" in text


def test_checkpoint_from_old_kernel_version_is_not_reused(dataset, monkeypatch):
    import tinylm.train as T
    from tinylm.train import DEFAULTS, merge, train
    c = merge(DEFAULTS, {"out": "runs/k", "device": "cpu", "tokens": 20_000, "batch_size": 8, "n_evals": 1,
                         "eval_tokens": 2_000, "model": {"n_layer": 1, "d_model": 32, "n_head": 4, "block_size": 32,
                                                          "norm": "rmsnorm", "kernels": "fast"}})
    first = train(c, quiet=True)
    monkeypatch.setattr(T, "KERNEL_VERSION", T.KERNEL_VERSION + 1)
    again = train(c, resume=True, quiet=True)          # must retrain, not return the old summary
    assert again["wall_s"] != first["wall_s"] or again["tok_per_s"] != first["tok_per_s"]


def test_equivalent_configs_hash_the_same():
    from tinylm.train import DEFAULTS, config_hash, merge
    a = merge(DEFAULTS, {"tokens": 40_000_000, "lr": 1.0, "data": "data/tok4096"})
    b = merge(DEFAULTS, {"tokens": 4e7, "lr": 1, "data": "data\\tok4096/", "model": {"kernels": "simple", "dropout": 0.0}})
    assert config_hash(a) == config_hash(b)
    assert config_hash(a) != config_hash(merge(a, {"model": {"n_layer": 7}}))


def test_group_with_tokens_is_refused_before_anything_runs(dataset):
    import pytest
    with pytest.raises(SystemExit):
        experiments.run_set("fixes", "cpu", False, 1_000)
    import os
    assert not os.path.exists("results/runs.csv")


def test_command_line_tools_run(dataset):
    """Run the real command-line entry points, not just the functions behind them."""
    import json
    import os
    import subprocess
    import sys
    from tinylm.tokenizer import Tokenizer
    import random
    rng = random.Random(0)
    words = ["".join(rng.choice("abcdefghijklmnop") for _ in range(rng.randint(2, 7))) for _ in range(400)]
    tok = Tokenizer.train([" ".join(rng.choice(words) for _ in range(3000))], 300)
    assert tok.vocab_size == 300                      # must match the fake data's vocabulary
    tok.save("data/tokenizer-300.json")
    meta = json.loads(open("data/tok4096/meta.json").read())
    meta["tokenizer"] = "data\\\\tokenizer-300.json"      # as written on Windows
    open("data/tok4096/meta.json", "w").write(json.dumps(meta))
    # A Windows pipe uses cp1252, which cannot print every character the model can write.
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    def run(*a):
        r = subprocess.run([sys.executable, "-m", *a], capture_output=True, encoding="cp1252", errors="replace", env=env)
        assert r.returncode == 0, f"{a[0]} failed:\n{r.stderr[-1500:]}"
        return r
    run("tinylm.train", "--config", "", "--set", "out=runs/cli", "device=cpu", "tokens=20000", "batch_size=8",
        "n_evals=1", "eval_tokens=2000", "model.n_layer=1", "model.d_model=32", "model.n_head=4",
        "model.block_size=32", "model.pos=rope", "model.norm=rmsnorm", "model.kernels=fast")
    run("tinylm.tokenizer", "show", "--tok", "data/tokenizer-300.json", "नमस्ते")
    run("tinylm.sample", "--run", "cli", "--prompt", "hello नमस्ते", "--tokens", "10", "--device", "cpu")
    run("tinylm.analyze", "--run", "cli", "--samples", "3", "--length", "20", "--device", "cpu")
    out = run("tinylm.export", "--run", "cli", "--out", "web")
    assert json.loads(out.stdout)["max_abs_diff"] < 1e-3
    run("tinylm.experiments", "run", "smoke", "--device", "cpu")
    run("tinylm.report")
    assert open("results/RESULTS.md").read().count("smoke-tiny") == 2
