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
