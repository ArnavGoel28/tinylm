# TinyLM: Architecture

## 1. System overview

```mermaid
flowchart LR
  D[TinyStories] --> TK[BPE trainer]
  TK --> TJ[(tokenizer-4k.json)]
  D --> PR[Prepare]
  TJ --> PR
  PR --> BIN[(train.bin, val.bin, meta.json)]
  EX[Experiment sets] --> RN[Runner]
  RN --> TR[Trainer]
  BIN --> TR
  CF[Config] --> TR
  TR --> CK[(Checkpoints)]
  TR --> LG[(Per-run logs)]
  TR --> EV[BPB evaluator]
  EV --> RC[(results/runs.csv)]
  RC --> RP[Report: charts]
  LG --> RP
  CK --> AN[Analysis: samples, memorization, attention]
  CK --> OX[ONNX export]
  OX --> WB[Browser demo]
  CK --> P2[Project 2: quantization]
```

## 2. Components

| Module | Responsibility |
|---|---|
| `tokenizer.py` | Byte-level BPE: training, encoding with a cache, decoding, save and load |
| `data.py` | Downloads and tokenizes the data, writes binary files and metadata, and provides the seeded batch sampler |
| `model.py` | Configurable GPT: attention, RoPE, norms, MLPs, KV cache, parameter counts |
| `train.py` | Training loop, precision and speed switches, schedule, token budget, logging, checkpoints |
| `evaluate.py` | Bits per byte on fixed windows |
| `experiments.py` | Named experiment sets and a runner that skips finished runs |
| `report.py` | Charts from `results/runs.csv` and run logs |
| `analyze.py` | Samples, memorization check, attention maps |
| `export.py` | ONNX export and parity check |

## 3. Training step

```mermaid
sequenceDiagram
  participant R as Runner
  participant T as Trainer
  participant S as Sampler
  participant M as Model
  participant O as AdamW
  participant E as Evaluator
  R->>T: config and run name
  loop until token budget reached
    T->>S: next batch (seeded)
    S-->>T: x, y
    T->>M: forward under autocast
    M-->>T: loss
    T->>M: backward
    T->>O: clip, set learning rate, step
    T->>T: log every N steps, checkpoint every 10 minutes
  end
  T->>E: bits per byte on fixed windows
  E-->>T: BPB
  T-->>R: summary row
```

## 4. Model

### 4.1 Block
Pre-norm residual blocks:

```text
x = x + Attention(Norm(x))
x = x + MLP(Norm(x))
```

A final norm is applied, then the output layer, which shares weights with the token embedding when `tie_embeddings` is on.

### 4.2 Config switches

| Field | Options | Default (Q0) |
|---|---|---|
| `pos` | `learned`, `rope` | `learned` |
| `norm` | `layernorm`, `rmsnorm` | `layernorm` |
| `mlp` | `gelu`, `swiglu` | `gelu` |
| `qk_norm` | `true`, `false` | `false` |
| `attn` | `manual`, `sdpa` | `manual` |
| `tie_embeddings` | `true`, `false` | `true` |
| `n_layer`, `n_head`, `d_model` | integers | 6, 8, 256 |
| `block_size` | integer | 256 |

There are no bias terms in Linear layers or norms, which keeps parameter counts simple to compare.

### 4.3 Attention shapes
For batch B, length T, H heads of size D = d_model / H:

| Step | Shape |
|---|---|
| Input | (B, T, d) |
| One Linear to Q, K, V, then split into heads | 3 × (B, H, T, D) |
| QK-norm, if on: RMSNorm over D for Q and K | (B, H, T, D) |
| RoPE, if on: rotate Q and K | (B, H, T, D) |
| Manual: `softmax(mask(QKᵀ / √D)) V` | (B, H, T, D) |
| SDPA: `F.scaled_dot_product_attention(Q, K, V, is_causal=True)` | (B, H, T, D) |
| Join heads, output Linear | (B, T, d) |

### 4.4 RoPE
For each pair of dimensions (2i, 2i+1) at position p, with frequency θᵢ = 10000^(−2i/D):

```text
[x₂ᵢ, x₂ᵢ₊₁] → [x₂ᵢ cos(pθᵢ) − x₂ᵢ₊₁ sin(pθᵢ),  x₂ᵢ sin(pθᵢ) + x₂ᵢ₊₁ cos(pθᵢ)]
```

Cos and sin tables are computed once. With a KV cache, positions continue from the cache length.

### 4.5 MLP and parameter matching
- **GELU:** `Linear(d, 4d) → GELU → Linear(4d, d)`, which is 8d² parameters.
- **SwiGLU:** `Linear(d, h) ⊙ SiLU(Linear(d, h)) → Linear(h, d)`, which is 3dh parameters. To match the GELU count, h = 8d/3, rounded to a multiple of 32. For d = 256 that is h = 672, which has 1.6% fewer MLP parameters. The report lists actual counts.

### 4.6 Parameter count
With V = vocabulary size, T = block size and L = layers:

| Part | Parameters |
|---|---|
| Token embedding | V·d |
| Learned positions (only if `pos=learned`) | T·d |
| Attention per layer | 4d² |
| MLP per layer | 8d² (GELU) or 3dh (SwiGLU) |
| Norms per layer | 2d |
| QK-norm per layer (if on) | 2D |
| Final norm | d |
| Output layer (only if not tied) | V·d |

**Non-embedding parameters** exclude the token embedding, positions and output layer. They are used for the scaling plot.

**Scaling sizes** (GELU, V = 4096):

| Name | L × d (heads) | Non-embedding |
|---|---|---|
| small | 4 × 128 (4) | about 0.79M |
| base | 6 × 256 (8) | about 4.72M |
| large | 8 × 384 (8) | about 14.2M |

### 4.7 KV cache
Each attention layer stores K and V for earlier positions. In each new step only the newest token is processed, and its Q attends to all cached K and V. With learned positions the context stops at `block_size`. Beyond that, the sampler drops the cache and recomputes on the last `block_size` tokens.

## 5. Training

| Setting | Default |
|---|---|
| Optimizer | AdamW, betas (0.9, 0.95), eps 1e-8 |
| Weight decay | 0.1 on 2D weight matrices only; 0 on norms and embeddings |
| Learning rate | Peak 1e-3, 2% warm-up, cosine decay to 10% of peak |
| Gradient clipping | 1.0 |
| Batch | 64 × 256 tokens (16,384 per step) |
| Token budget | 40M tokens, about 2,440 steps |
| Initialization | Normal(0, 0.02); output projections of each block scaled by 1/√(2L) |

**Mixed precision:** bf16 autocast for the forward pass. No gradient scaler is needed, because bf16 has the same exponent range as FP32. The RTX 40 series supports bf16.

**Throughput:** measured as the median over logged intervals after the first 10% of steps, to leave out warm-up and compilation.

## 6. Evaluation: bits per byte

1. Take the first N tokens of `val.bin` (default N = 524,288).
2. Cut them into windows of `block_size + 1` tokens that overlap by one token, so every token after the first is predicted exactly once.
3. Sum the cross-entropy in nats over every predicted token.
4. Count the UTF-8 bytes of the predicted tokens, using each token's byte length from the tokenizer. The end-of-text token counts as 0 bytes.
5. BPB = total nats / (ln 2 × total bytes).

Because steps 1 to 4 depend only on the data and tokenizer, every model with the same tokenizer is evaluated on identical text. Models with different tokenizers see slightly different amounts of text from the same stories, and BPB normalizes for that.

## 7. Experiment runner

`experiments.py` defines named sets. Each set is a list of `(run_name, config_overrides)`.

| Set | Runs |
|---|---|
| `speed` | S0 to S4, plus S5 with `--compile`, each adding one switch |
| `quality` | Q0 to Q4, each adding one change, on the best speed settings |
| `ablate` | Final config with each change removed in turn |
| `lr` | Learning rates 3e-4, 6e-4, 1e-3, 2e-3 and 4e-3 on Q4; the best becomes Q5 (`FINAL`) |
| `seeds` | Baseline and final config with seeds 1, 2 and 3 |
| `tokenizer` | Vocabulary 1k, 4k and 8k on the final config |
| `scaling` | small, base and large at token budgets of 10M, 20M and 40M |
| `smoke` | Two tiny runs to check the pipeline |
| `shakespeare` | Character-level check against Karpathy's video settings |

Before a run starts, the runner reads `results/runs.csv` and skips any run whose name is already there with status `ok`.

**`runs.csv` columns:** run, set, status, seed, git commit, GPU, torch version, params, non-embedding params, tokens, steps, wall seconds, tokens per second, peak memory (MB), final train loss, validation loss, BPB, and the config as JSON.

## 8. Design decisions

| Chosen | Alternative | Reason |
|---|---|---|
| Fixed token budget | Fixed steps | Batch size changes would otherwise change the comparison |
| Bits per byte | Perplexity | Fair across tokenizers |
| One configurable model | Separate model files | Every difference between runs is visible in the config |
| Learning-rate sweep as its own step | Fixed learning rate throughout | Architecture changes often move the best learning rate |
| CSV results | Experiment-tracking service | Works offline, easy to read and commit |
| Compile optional | Always compile | Windows support is limited |

## 9. Failure handling

| Failure | Behaviour |
|---|---|
| Loss becomes NaN or infinite | Stop the run, mark it `diverged` in `runs.csv` with the step, and continue with the next run |
| Out of memory | Mark the run `oom` and continue; lower `batch_size` and raise `grad_accum` |
| Run interrupted | Resume from the latest checkpoint with `--resume` |
| `torch.compile` fails | Mark the run `compile_failed` and continue |

## 10. Directory layout

```text
tinylm/
  configs/base.yaml
  src/tinylm/
    tokenizer.py  data.py  model.py  train.py  evaluate.py
    experiments.py  report.py  analyze.py  sample.py  export.py
  tests/
  data/          (generated, not committed)
  runs/          (checkpoints and logs, not committed)
  results/       (runs.csv and charts, committed)
  docs/
```
