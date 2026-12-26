# TinyLM: notes for Claude

**Status: complete.** All experiments have run, and every number in README.md has been checked against `results/runs.csv`.

## Commands
```powershell
.\.venv\Scripts\Activate.ps1
pytest                                          # 128 tests, about 2 minutes on CPU
python -m tinylm.experiments list               # all experiment sets
python -m tinylm.experiments run <set|all|fixes>
python -m tinylm.report                         # charts and results/RESULTS.md from runs.csv
python -m tinylm.analyze --run ablate-final     # samples, memorization, attention
python -m tinylm.export --run ablate-final --out web
python -m tinylm.bench                          # kernel timings on the GPU
.\scripts\finish.ps1 -From analysis             # unattended remaining steps; log in results\finish.log
```

The demo at https://arnavgoel28.github.io/tinylm/ is redeployed by `.github/workflows/demo.yml` when `web/` changes on `main`.

## Design rules to keep
- **One configurable GPT** (`model.py`), with each design choice as a config switch. The `kernels: fast` switch must stay numerically equal to `simple`, which tests check.
- **Bits per byte** is the quality metric.
  - Comparing tokenizers needs `train_bytes` and `eval_bytes`, as in the `tokenizer-fair` set; never a token budget.
- **The runner skips a run only if both its name and its config hash match** (`config_hash` in train.py).
  - When fast-kernel numerics change, bump `KERNEL_VERSION`.
  - Old rows without a hash count as kernel version 1.
  - Checkpoints store their hash.
- **The noise rule:** a difference is real only if it exceeds 2 × the seed standard deviation, or 2√2 × for an ablation, which is a difference of two single runs.

## Key results
- **Final vs baseline:** 0.6794 vs 0.7470 BPB, 3 seeds each, 9.1% lower.
- **Speed ladder:** 3.7× faster.
- **Fast kernels:** 1.62× faster at the same quality.
- **Tokenizer:** 4,096 is best, measured fairly.
- **Large model (14.2M):** 0.6578 at 40M tokens.

## Known Windows pitfalls
- **pytest temp folder:** pytest's default temp folder in AppData isn't accessible here, so `pyproject.toml` sets `--basetemp=.pytest_tmp`.
- **Paused console:** clicking inside a console window can pause the program with no visible error, as happened to the analysis for about 10 hours. Press Esc to resume.
- **Paths in metadata:** `meta.json` is written with forward slashes, and loading accepts either.
- **`.github/workflows/tests.yml`:** if it's missing, move `ci/tests.yml` into place.

## Possible next steps
- WSL2 and `torch.compile` as speed step S5.
- Seeds for the scaling runs.
- Per-size learning rates.
