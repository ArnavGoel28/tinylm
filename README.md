# TinyLM

**What makes a small language model learn efficiently, and by how much?**

[![tests](https://github.com/ArnavGoel28/tinylm/actions/workflows/tests.yml/badge.svg)](https://github.com/ArnavGoel28/tinylm/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

TinyLM is a controlled study of small GPT-style language models, run on one laptop GPU (RTX 4050, 6 GB).

- **The method:** start from a GPT-2-style baseline, then change one thing at a time at a fixed training budget, and measure both quality and speed.
- **The measures:** quality in **bits per byte** and speed in **tokens per second**.
- **The checks:** each result is checked against seed noise.
- **The finished model:** [try it in your browser](https://arnavgoel28.github.io/tinylm/).

![TinyLM browser demo](docs/images/demo.png)
*The final 5.7M-parameter model running in the browser. Clicking a generated word shows the model's top five choices at that point: after "Max liked to", it put 60.6% on "play".*

---

## Contents
- [Results at a glance](#results-at-a-glance)
- [What I built](#what-i-built)
- [How it works](#how-it-works)
- [Results in detail](#results-in-detail)
- [Proof: how to check every claim](#proof-how-to-check-every-claim)
- [Installation](#installation)
- [Usage](#usage)
- [What broke and how it was found](#what-broke-and-how-it-was-found)
- [Limits](#limits)
- [Project layout](#project-layout)
- [License and credits](#license-and-credits)

---

## Results at a glance

| Finding | Result |
|---|---|
| Final model vs GPT-2-style baseline, same 40M-token budget | **9.1% lower bits per byte**: 0.6794 vs 0.7470, mean of 3 seeds each, about 37× the seed noise |
| Speed ladder: TF32, bf16, fused attention, fused AdamW | **3.7× faster training**: 59.6k → 221.9k tokens/s, peak memory 3.4 → 1.9 GB |
| Fast kernels for RoPE and RMSNorm | **About 1.6× faster** training step with the same quality: 0.6777 vs 0.6794 |
| What improved quality | **RoPE** (−0.026) and **SwiGLU** (−0.024), then the tuned **learning rate** (−0.014) |
| What didn't | **RMSNorm**: no clear effect. **QK-norm**: borderline |
| Best vocabulary size, compared fairly | **4,096 tokens**. 8,192 is no better (0.6739 vs 0.6741), is slower and uses 38% more memory |
| Scaling | With little data the smallest model wins. At 40M tokens, the 14M model is best (0.6578) |
| Memorization | Generated stories share 37% of their 8-token sequences with the training data, against 33% for real unseen stories |
| Sanity check against Karpathy's nanoGPT | Tiny Shakespeare validation loss **1.472**, against the roughly 1.47 nanoGPT reports |

---

## What I built

Everything is written from scratch in PyTorch except the optimizer and the ONNX runtime.

| Component | What it does | File |
|---|---|---|
| **Byte-level BPE tokenizer** | Trains merges incrementally using a heap; deterministic; keeps Hindi vowel signs inside words | `src/tinylm/tokenizer.py` |
| **Data pipeline** | Streams TinyStories, tokenizes in parallel, stores `uint16` binary files with byte counts; seeded, resumable batch sampler | `src/tinylm/data.py` |
| **Configurable GPT** | One model with switches for learned or rotary positions, LayerNorm or RMSNorm, GELU or SwiGLU, QK-norm, manual or fused attention, simple or fast kernels; KV cache | `src/tinylm/model.py` |
| **Training loop** | bf16 and TF32, fused AdamW, warm-up and cosine schedule, token or byte budgets, bit-exact checkpoint and resume, CSV logs | `src/tinylm/train.py` |
| **Bits-per-byte evaluator** | Predicts every validation token exactly once; fair across tokenizers | `src/tinylm/evaluate.py` |
| **Experiment runner** | 15 named experiment sets; skips only runs whose configuration is identical; records failures and carries on | `src/tinylm/experiments.py` |
| **Report** | 8 charts and a results table, generated from `results/runs.csv` | `src/tinylm/report.py` |
| **Analysis** | Samples, a memorization check against all 100M training tokens, attention maps | `src/tinylm/analyze.py` |
| **Benchmark** | GPU timing of each kernel and of a full training step | `src/tinylm/bench.py` |
| **ONNX export and browser demo** | Exports the model, checks it against PyTorch, and runs it in the browser with a JavaScript port of the tokenizer | `src/tinylm/export.py`, `web/` |
| **128 tests** | Run on Windows and Linux with GitHub Actions (`.github/workflows/tests.yml`) | `tests/` |

---

## How it works

```mermaid
flowchart LR
  D[TinyStories] --> TK[BPE tokenizer]
  TK --> PR[Prepare]
  D --> PR
  PR --> BIN[(train.bin, val.bin)]
  EX[Experiment sets] --> RN[Runner]
  RN --> TR[Trainer]
  BIN --> TR
  TR --> CK[(Checkpoints)]
  TR --> EV[Bits-per-byte evaluator]
  EV --> CSV[(results/runs.csv)]
  CSV --> RP[Charts]
  CK --> AN[Samples, memorization, attention]
  CK --> OX[ONNX export]
  OX --> WEB[Browser demo]
```

### The experiment design
1. **Fixed budget.** Every run in a comparison sees the same 40M training tokens, in the same order, and is scored on the same validation text.
2. **One change at a time.** Each rung of a ladder adds exactly one setting to the rung before.
3. **Ablations.** Each change is removed from the final model, to measure its own effect rather than the effect in the order it was added.
4. **Measured noise.** The baseline, the final model and the fast kernels each have 3 seeds.
5. **The rule for "real":** a change counts only if it is larger than 2 standard deviations of the seed spread (±0.0037 BPB). An ablation is a difference of two single runs, so its band is ±0.0051.

**Bits per byte** is the total prediction loss divided by the amount of text, so models with different vocabularies can be compared. Perplexity per token can't do that, because a bigger vocabulary packs more text into each token.

More detail is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), and the full requirements are in [docs/SRS.md](docs/SRS.md).

---

## Results in detail

All figures come from the runs in [`results/runs.csv`](results/runs.csv), and every chart is generated from that file by `python -m tinylm.report`.

### 1. Speed: 3.7× faster without changing the maths

![Speed ladder](results/speed_ladder.png)

| Step | Speed | Peak memory | BPB |
|---|---|---|---|
| S0 FP32, attention written out by hand | 59.6k tok/s | 3.4 GB | 0.7456 |
| S1 + TF32 | 70.2k | 3.4 GB | 0.7451 |
| S2 + bf16 autocast | 88.1k | 3.0 GB | 0.7455 |
| S3 + fused attention (SDPA) | **211.2k** | **1.9 GB** | 0.7459 |
| S4 + fused AdamW | 221.9k | 1.9 GB | 0.7452 |

- **Fused attention gave the biggest gain, not bf16.** Hand-written attention stores a 256×256 score matrix for every head, and that memory traffic was the bottleneck.
- **Every step stays within the seed noise on BPB,** so none of them changed the results.

### 2. Quality: what each change is worth

![Quality ladder](results/quality_waterfall.png)

![Ablations](results/ablations.png)

| Change | Added in the ladder | Removed from the final model | Verdict |
|---|---|---|---|
| Rotary position embeddings (RoPE) | −0.0257 | +0.0254 | **Largest effect** |
| SwiGLU MLP (same parameter count) | −0.0244 | +0.0088 | **Real** |
| Learning rate 0.001 → 0.004 | −0.0143 | | **Real** |
| QK-norm | −0.0055 | +0.0047 | Borderline: about the size of the noise |
| RMSNorm instead of LayerNorm | +0.0021 | +0.0012 | No clear effect |

**The effects don't simply add up.** SwiGLU gained 0.0244 when it was added at learning rate 0.001, but removing it at 0.004 costs only 0.0088, because the higher learning rate makes up part of the gap. That's why both the ladder and the ablations are reported.

**Learning-rate sweep**

![Learning-rate sweep](results/lr_sweep.png)

| Learning rate | BPB |
|---|---|
| 0.0003 | 0.7956 |
| 0.0006 | 0.7185 |
| 0.001 | 0.6916 |
| 0.002 | 0.6824 |
| **0.004** | **0.6773** |
| 0.008 | 0.7086 |
| 0.016 | 0.7130 |

The best rate sits inside the range, not at its edge.

### 3. The better model is slower, and fast kernels win part of that back

![Learning curves](results/curves.png)

- **Per token versus per minute.** Each quality step learns more per token, but the RoPE, RMSNorm and QK-norm steps also cut training speed from 222k to 98k tok/s. Measured by wall-clock time, the curves end up close together.
- **Why it's slow.** These operations are memory-bound: each one makes several passes over memory.
- **The fix.** Fast versions do the same maths in fewer passes: RoPE as a single complex-number multiplication, and RMSNorm through PyTorch's fused kernel.

![Simple vs fast kernels](results/speed_final.png)

| On the RTX 4050 (bf16, batch 64×256) | Simple | Fast | Speed-up |
|---|---|---|---|
| RMSNorm, forward and backward | 2.84 ms | 1.07 ms | 2.66× |
| RoPE, forward and backward | 2.26 ms | 1.37 ms | 1.66× |
| Full training step | 96.7k tok/s | 151.6k tok/s | **1.57×** |
| BPB, mean of 3 seeds | 0.6794 | 0.6777 | Same, within noise |

These figures are from the benchmark run logged in [`results/finish.log`](results/finish.log). An earlier run on the same laptop measured 2.87×, 2.40× and 1.62×. Laptop GPU timings vary with temperature and clock speed, so treat the speed-ups as roughly 1.6× for a full step, not as exact.

Even with the fast kernels, the final model trains at 0.71× the baseline's speed, so part of its quality gain is paid for in time.

### 4. Tokenizer size: 4,096 tokens is the best choice

![Tokenizer study](results/tokenizer.png)

| Vocabulary | BPB | Training speed (text) | Peak memory |
|---|---|---|---|
| 1,024 | 0.7101 | 0.54 MB/s | 1.7 GB |
| **4,096** | **0.6741** | **0.61 MB/s** | 2.4 GB |
| 8,192 | 0.6739 | 0.54 MB/s | 3.3 GB |

- **The setup is fair:** every vocabulary trains on the same 156 MB of text and is scored on the same 2 MB of validation stories.
- **4,096 is also the fastest at reading text.** A 1,024 vocabulary processes more tokens per second, but each token carries less text.
- **The first version of this study was wrong.** It fixed the number of *tokens* rather than the amount of text, and showed 8,192 ahead by 0.0058, an advantage that came entirely from reading more text. An independent code review caught this ([below](#what-broke-and-how-it-was-found)).

### 5. Scaling: bigger models need more data

![Scaling](results/scaling.png)

| Model (non-embedding parameters) | 10M tokens | 20M tokens | 40M tokens |
|---|---|---|---|
| Small (0.8M) | **0.9667** | 0.8331 | 0.7619 |
| Base (4.7M) | 1.0234 | 0.8097 | 0.6773 |
| Large (14.2M) | 0.9731 | **0.7752** | **0.6578** |

- **With little data, the smallest model wins.** The ranking flips as the budget grows, which is the same trade-off between model size and data described by the Chinchilla scaling result.
- **Caveat:** all three sizes use the learning rate tuned for the base model.

### 6. What the model writes, and whether it copies

A sample from the final model, seed 0, with the prompt "Once upon a time":

> Once upon a time, there was a little boy named Timmy. Timmy loved to play outside in the rain. He would splash and splash around in the puddles. One day, Timmy's mom took him to the park to play. While they were playing, Timmy heard a loud noise. He looked out of the window and saw a big puddle under a tree.

- **What's good:** the grammar is fluent and the characters stay consistent.
- **What slips:** the scene logic. He's in the park, then looking out of a window, which is typical of a model this size.
- **More samples:** [`results/analysis/`](results/analysis/).

**Memorization check.** I compared 8-token sequences (8-grams) from 100 generated stories with all 100M training tokens.

| Text | Share of 8-grams also in the training data |
|---|---|
| Real, unseen validation stories | 33.1% |
| Generated by the final model (5.7M) | 37.2% |
| Generated by the large model (14.2M) | 38.7% |

- **Why compare with real stories:** TinyStories is very repetitive, so even unseen stories share a third of their 8-grams with the training data.
- **The result:** the models sit 4–6 points above that baseline. That's little copying, rising slightly with model size.

**What the attention heads learned**

![Attention maps](results/analysis/ablate-final/attention.png)

This shows every layer and head of the final model on "Once upon a time".

### 7. Check against a known result
**What was checked:** the baseline code, using the settings from Karpathy's "Let's build GPT" video on Tiny Shakespeare (character level).

**Result:** a best validation loss of **1.472**, against the roughly 1.47 that nanoGPT reports. After that point the model overfits the 1 MB dataset (final loss 1.712), which is why nanoGPT reports its best checkpoint rather than its last.

---

## Proof: how to check every claim

| Claim | Where the evidence is | How to check it yourself |
|---|---|---|
| Every result number | [`results/runs.csv`](results/runs.csv): one row per run, with its full config, config hash, Git commit, GPU and PyTorch version | `python -m tinylm.report` rebuilds every chart and [`results/RESULTS.md`](results/RESULTS.md) from it |
| Training curves | `runs/<run>/log.csv` and `eval.csv` | Plotted in `results/curves.png` |
| Kernel speed-ups | Benchmark output in [`results/finish.log`](results/finish.log) | `python -m tinylm.bench` |
| Fast kernels don't change the maths | `test_fast_kernels_give_same_output`: outputs and gradients equal to 1e-5 | `pytest tests/test_model.py` |
| Runs are reproducible | Same seed, bit-identical result. Interrupted runs resume exactly, with and without dropout | `pytest tests/test_train.py -k resume` |
| Bits per byte is computed correctly | A hand-worked example; every token predicted exactly once | `pytest tests/test_train.py -k bits_per_byte` |
| The tokenizer study is fair | `test_eval_set_bytes_same_text_for_any_tokenizer` | `pytest tests/test_train.py -k eval_set_bytes` |
| The browser model equals the PyTorch model | `web/model.json`: maximum difference 1.7e-5 | `python -m tinylm.export --run ablate-final` |
| The browser tokenizer equals the Python one | 2,000 real stories (441,006 tokens), no mismatch; plus `tests/test_web_tokenizer.py` | `pytest tests/test_web_tokenizer.py` (needs Node.js) |
| Everything works on Windows | 126 tests passed on the RTX 4050 laptop (`results/finish.log`); all 128 run on Windows and Linux on every push | `pytest` |

Output from `results/finish.log` on the laptop (Windows, Python 3.14, PyTorch 2.16 with CUDA 13.2):

```text
126 passed, 1 warning in 123.54s (0:02:03)
Device NVIDIA GeForce RTX 4050 Laptop GPU, batch 64 x 256, torch.bfloat16
Piece                   simple ms    fast ms  speed-up
RMSNorm (B,T,256)           2.840      1.068     2.66x
RoPE (B,8,T,32)             2.263      1.366     1.66x
Final model, full step    ms/step    k tok/s
simple kernels              169.3       96.7
fast kernels                108.1      151.6
```

Two tests were added after this run, bringing the total to 128.

---

## Installation

### Requirements
- Python 3.10 or newer (tested on 3.12, 3.13 and 3.14)
- An NVIDIA GPU with about 4 GB of free memory for training; the large scaling model needs about 4.5 GB. Tests and the demo also run on CPU.
- About 2 GB of disk for the data
- Node.js 20+, only for the browser-tokenizer test

### Windows (PowerShell)
```powershell
git clone https://github.com/ArnavGoel28/tinylm.git
cd tinylm
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# PyTorch with CUDA: pick your CUDA version at https://pytorch.org/get-started/locally/
python -m pip install torch --index-url https://download.pytorch.org/whl/cu132

python -m pip install -r requirements.txt
python -m pip install -e .
pytest
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### Linux and macOS
```bash
git clone https://github.com/ArnavGoel28/tinylm.git
cd tinylm
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install torch            # or the CUDA build from pytorch.org
pip install -r requirements.txt && pip install -e .
pytest
```

### Troubleshooting
| Problem | Fix |
|---|---|
| `No module named torch` | Install PyTorch first, as above |
| `torch.cuda.is_available()` is `False` | Run `nvidia-smi`: your driver must support the CUDA version of the build you installed |
| pytest `PermissionError` in `AppData\Local\Temp` | Already handled: `pyproject.toml` points pytest at `.pytest_tmp` in the project |
| A long run seems frozen on Windows | Clicking inside a console window pauses the program. Press Esc |
| Demo says it can't load the model | Serve the folder over HTTP (`python -m http.server`) rather than opening the file directly |

---

## Usage

### Try the trained model in your browser
Open **https://arnavgoel28.github.io/tinylm/**. Click any generated word to see the model's top five choices and which earlier words it looked at.

To run it from your own copy instead (the trained model is included in `web/`):
```powershell
cd web
python -m http.server
```
Then open http://localhost:8000. Generation runs on your device, at about 20 tokens per second in Chrome.

### Generate text from the command line
This needs a trained run in `runs/`:
```powershell
python -m tinylm.sample --run ablate-final --prompt "Once upon a time" --tokens 200
```

### Reproduce the whole study
```powershell
python -m tinylm.data download --max-mb 400        # 400 MB of TinyStories
python -m tinylm.tokenizer train --vocab 4096      # also 1024 and 8192
python -m tinylm.data prepare --vocab 4096         # also 1024 and 8192
python -m tinylm.experiments run all               # about 3 hours on an RTX 4050
python -m tinylm.experiments run fixes             # fast kernels, extra seeds, fair tokenizer study
python -m tinylm.report
python -m tinylm.analyze --run ablate-final
python -m tinylm.export --run ablate-final --out web
```
- `python -m tinylm.experiments list` shows all 15 experiment sets.
- A stopped run continues where it left off when you run the same command again.
- On Windows, `scripts\finish.bat` runs the remaining steps unattended and logs to `results\finish.log`.

### Train one model with your own settings
```powershell
python -m tinylm.train --set model.pos=rope model.mlp=swiglu model.kernels=fast lr=4e-3 tokens=20000000
```

---

## What broke and how it was found

After the first experiments, two independent code reviews were run by separate AI agents. Their job was to try to break the code. Every confirmed problem was fixed, covered by a new test, and only the affected experiments were rerun.

| Problem | Effect | Fix |
|---|---|---|
| The tokenizer study compared different amounts of text | The wrong conclusion that 8,192 tokens was better | Budgets in bytes; validation by whole stories |
| Fast QK-norm fell back to an unfused path under bf16 | The kernel speed-up was understated | Weight cast to the input's dtype; speed rerun |
| Runs were skipped by name only | A quick trial run could replace a real result | A configuration hash for every run |
| An old fast-kernel checkpoint would have been reused after the kernels changed | A stale result under a new label | The hash is stored in the checkpoint |
| Resume would crash on CUDA and didn't save the GPU random state | Interrupted runs couldn't continue reliably | Fixed, with a bit-exact resume test |
| Cached and uncached generation differed after 256 tokens | Output depended on the cache | Recompute once the window is full |
| The ablation noise band was too narrow | Small effects looked certain | ±2√2 sd for differences of two runs |
| Data prepared on Windows couldn't be loaded on Linux | Analysis failed on Linux | Forward slashes in metadata |
| The export command's option didn't match its function | The export failed on the real run | Fixed, plus a test that runs every command-line tool |

---

## Limits
- **One dataset.** TinyStories is simple and repetitive; the results may not carry over to harder text.
- **Small scale.** Models are 0.8M–14M parameters, trained on at most 156 MB of text.
- **Most single runs have one seed.** Only the baseline, the final model and the fast kernels have 3.
- **Ladder order.** Changes were added in a fixed order, and they interact. The ablations only partly address this.
- **Context length favours larger vocabularies.** A 256-token window holds more text when each token carries more.
- **No `torch.compile` step.** It needs Triton, which isn't officially supported on Windows.

---

## Project layout
```text
tinylm/
├── src/tinylm/
│   ├── tokenizer.py     byte-level BPE
│   ├── data.py          download, prepare, batch sampler
│   ├── model.py         configurable GPT, KV cache, fast kernels
│   ├── train.py         training loop, checkpoints, config hashing
│   ├── evaluate.py      bits per byte
│   ├── experiments.py   experiment sets and runner
│   ├── report.py        charts and results table
│   ├── analyze.py       samples, memorization, attention
│   ├── bench.py         kernel benchmark
│   ├── export.py        ONNX export and parity check
│   └── sample.py        text generation
├── tests/               128 tests
├── results/             runs.csv, charts, analysis, logs
├── web/                 browser demo with the trained model
├── docs/                requirements, architecture, build plan, images
├── scripts/             unattended finish script for Windows
└── configs/             base configuration
```

---

## License and credits

- **Code:** [MIT License](LICENSE). © 2026 Arnav Goel.
- **Data:** TinyStories (Eldan and Li, 2023, [arXiv:2305.07759](https://arxiv.org/abs/2305.07759)) is not included in this repository. Its authors publish it under the CDLA-Sharing-1.0 licence on [Hugging Face](https://huggingface.co/datasets/roneneldan/TinyStories).
- **Tiny Shakespeare** comes from Karpathy's char-rnn repository.
- **Baseline design:** Andrej Karpathy's "Let's build GPT: from scratch, in code, spelled out" and [nanoGPT](https://github.com/karpathy/nanoGPT).
- **Browser inference:** [ONNX Runtime Web](https://onnxruntime.ai/).
