# TinyLM: Build Plan in Phases

The whole project is done in one day, in five phases. Each phase adds code, you run it on your GPU, check the results, and learn the concepts before moving on.

| Phase | What gets built | You run | Time |
|---|---|---|---|
| 1 | Tokenizer and data pipeline | Download, train 3 tokenizers, prepare data | About 30–45 min, mostly CPU |
| 2 | Configurable GPT model | Tests: shapes, leakage, parameter counts, KV cache | Minutes |
| 3 | Training, bits per byte, experiment runner | Shakespeare check against Karpathy's result, then the baseline seeds | About 15–25 min of GPU |
| 4 | All experiments and charts | Speed, quality, learning rate, ablations, seeds, tokenizer, scaling | **About 4–7 hours of GPU**, so start before evening |
| 4b | Faster kernels for the final model, wider learning-rate check | Benchmark, then 4 runs | About 30 min |
| 5 | Analysis, samples, ONNX export, write-up | Memorization check, attention maps, README | About 30 min |

Phase 4 is long because it trains about 38 models. It runs unattended: start it, then do the lessons while it trains. If it isn't finished by night, leave the laptop on. The 2 AM sync will commit whatever is done.

---

## Setup (once)
```powershell
cd D:\CODE\Projects\tinylm
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# PyTorch with CUDA: copy the command from https://pytorch.org/get-started/locally/
python -m pip install -r requirements.txt
python -m pip install -e .
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
The last line should print `True` and your GPU's name.

## Phase 1: Tokenizer and data
**Files:** `tokenizer.py`, `data.py`, `tests/test_tokenizer.py`

```powershell
pytest
python -m tinylm.data download --max-mb 400
python -m tinylm.tokenizer train --vocab 4096
python -m tinylm.tokenizer train --vocab 1024
python -m tinylm.tokenizer train --vocab 8192
python -m tinylm.data prepare --vocab 4096
python -m tinylm.data prepare --vocab 1024
python -m tinylm.data prepare --vocab 8192
python -m tinylm.data shakespeare
python -m tinylm.tokenizer show --tok data/tokenizer-4096.json "Once upon a time, Lily found a shiny red ball."
```

**Check**
- [ ] All tests pass
- [ ] `data/tok4096/meta.json` exists, with train tokens in the tens of millions
- [ ] Bytes per token is higher for 8192 than for 1024 (a larger vocabulary packs more text into each token)
- [ ] `show` turns common words into single tokens

## Phase 2: Model
**Files:** `model.py`, `tests/test_model.py`

```powershell
pytest
python -c "from tinylm.model import GPT, GPTConfig; m = GPT(GPTConfig(vocab_size=4097)); print(f'{m.num_params():,} total, {m.num_nonembedding():,} without embeddings')"
```

**Check**
- [ ] All 64 configuration combinations pass
- [ ] Leakage test passes for both attention types and both position types
- [ ] The base model has about 4.72M non-embedding parameters; work it out by hand using ARCHITECTURE.md section 4.6

## Phase 3: Training and evaluation
**Files:** `train.py`, `evaluate.py`, `experiments.py`, `sample.py`, `configs/base.yaml`, `tests/test_train.py`, `tests/test_experiments.py`

```powershell
pytest
python -m tinylm.experiments run smoke
python -m tinylm.experiments run shakespeare
python -m tinylm.sample --run shakespeare-karpathy-char --prompt "ROMEO:" --tokens 300
python -m tinylm.experiments run seeds-baseline
```

**Check**
- [ ] Shakespeare validation loss is close to the roughly 1.47 that Karpathy's nanoGPT reports. Ours has no bias terms, so a small difference is expected.
- [ ] The samples look like Shakespeare in shape: names, line breaks and old-style words
- [ ] The three baseline seeds give similar bits per byte. Their spread is your noise level.

## Phase 4: Experiments
**Files:** `report.py`

Time one run first: look at `wall_s` for `seeds-baseline-q0-seed1` in `results/runs.csv`, then multiply by the number of runs (`python -m tinylm.experiments list`).

```powershell
python -m tinylm.experiments run all
python -m tinylm.report
```
`run all` goes through every set in order: seeds-baseline, speed, quality, lr, ablate, seeds-final, tokenizer and scaling. After the `lr` set, it automatically uses the learning rate with the lowest bits per byte for the final configuration. It skips finished runs, so if it stops you can run the same command again and it continues. To fix the rate yourself instead, set `FINAL_LR` in `src/tinylm/experiments.py`.

If you're short on time, add `--tokens 20000000` to the command, so all comparisons still use the same budget.

**Check**
- [ ] Charts appear in `results/`
- [ ] Every speed step keeps BPB within the seed noise (if not, a speed change is altering the maths, which is a bug)
- [ ] The learning-rate curve has its lowest point inside the range, not at either end

## Phase 4b: Win back the speed
The final model learns about 9% more per token but trains 2.3x slower, so per minute it barely beats the baseline (see `results/curves.png`). This phase makes it faster without changing its maths.

**Files:** `model.py` (new `kernels` switch), `bench.py`, updated `experiments.py` and `report.py`

```powershell
pytest
python -m tinylm.bench
python -m tinylm.experiments run phase4b
python -m tinylm.report
```
Optional: `python -m pip install triton-windows`, then `python -m tinylm.bench --compile`. If compile works, run `python -m tinylm.experiments run speed-final --compile`.

**Check**
- [ ] Tests confirm fast and simple kernels give the same output and gradients
- [ ] `bench` shows where the time goes, piece by piece
- [ ] `speed-final-f1-fast-kernels` has the same BPB as `f0` (within noise) and a higher speed
- [ ] `lr-wide` shows whether a learning rate above 0.004 is better. If it is, say so in the write-up: the ablations used 0.004.

## Phase 5: Analysis and write-up
**Files:** `analyze.py`, `export.py`

```powershell
python -m tinylm.analyze --run ablate-final --prompts "Once upon a time" "Lily wanted to"
python -m tinylm.export --run ablate-final
```

**Write the README:**
1. Headline with measured values only
2. The waterfall chart
3. Ranked list of what mattered, marking results within the noise as "no clear effect"
4. Surprises compared with what large-model papers report
5. Memorization result, compared with the held-out baseline
6. What broke and how you found it
7. Limits: one dataset, small models, one GPU
8. Credit: Karpathy's "Let's build GPT" video and nanoGPT for the baseline design

## Finishing (after the code review)
An independent review found bugs in resuming, run skipping and the tokenizer comparison. They are fixed and covered by tests. To finish everything in one go, double-click `scripts\finish.bat` (or run `powershell -ExecutionPolicy Bypass -File .\scripts\finish.ps1`). It:
1. Runs the tests
2. Runs the benchmark
3. Reruns only what the fixes affect: the fast-kernel run, two more fast-kernel seeds and the fair tokenizer study, about 30 minutes
4. Rebuilds the charts
5. Analyses the final and large models: samples, memorization check, attention maps
6. Exports the final model for the browser demo

Everything is logged in `results\finish.log`. To view the demo: `cd web`, then `python -m http.server`, and open http://localhost:8000.
