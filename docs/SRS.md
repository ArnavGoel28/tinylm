# TinyLM: Software Requirements Specification

| | |
|---|---|
| **Version** | 2.0 |
| **Date** | 24 December 2026 |
| **Author** | Arnav Goel |
| **Hardware** | Laptop RTX 4050 (check VRAM with `nvidia-smi`; usually 6 GB) |
| **Status** | In progress |

## 1. The question

> **On one laptop GPU and a fixed training budget, which architecture and training choices make a small language model learn the most per hour, and by how much?**

The goal is not just to train a GPT. TinyLM trains a baseline, then changes **one thing at a time** under a **fixed token budget**, measuring both quality and speed. The result is a ranked, measured list of what matters, backed by charts and repeat runs.

### 1.1 Why this matters
- Reports that "RoPE, RMSNorm and SwiGLU are better" usually come from large models. This project tests whether that holds for a 5–20M parameter model on TinyStories.
- Speed work such as bf16, fused attention and `torch.compile` is measured separately from quality work, so each gain is attributed correctly.
- It produces the model that project 2 (LLM on a 6 GB GPU) uses for its first quantization experiments.

### 1.2 What a visitor should take away
1. A waterfall chart: quality and speed after each change.
2. A small scaling curve: how loss improves with model size.
3. A tokenizer study: how vocabulary size changes quality per byte.
4. A browser demo: type a prompt and see the next-token probabilities and attention.
5. An honest failure section: what the model still gets wrong, and checks that it isn't copying its training data.

## 2. Scope

### 2.1 Included
- Byte-level BPE tokenizer written from scratch, with vocabularies of 1k, 4k and 8k
- Configurable GPT: position encoding, normalization, MLP type, weight tying and attention implementation, each set by config
- Training with bf16, fused AdamW, optional `torch.compile`, checkpointing and resume
- Evaluation in **bits per byte**, so models with different tokenizers can be compared fairly
- An experiment runner that runs the ladder, ablations and scaling study and writes one results table
- Charts, sample gallery, memorization check and browser demo

### 2.2 Not included
- Instruction tuning or chat
- Multi-GPU training
- Datasets other than TinyStories
- Custom CUDA or Triton kernels, which belong to project 2

### 2.3 Constraints
- One laptop GPU. Each ablation run must finish in about **15 minutes or less**, so the full study fits in about a day of GPU time.
- `torch.compile` needs Triton, which isn't officially supported on Windows. Compile is optional: off by default on Windows, and tested in WSL2 if you want that rung.
- Results come from your own runs. Expected values in this document are rough guides and must not be published as results.

## 3. Experiment design

### 3.1 Fixed budget
Every run in a comparison uses the **same number of training tokens**, the same data order and the same evaluation windows. Default budget: **40M tokens** per run, so a fast configuration takes a few minutes. Increase it if runs are quick.

Comparing runs at equal tokens isolates quality. Comparing them at equal **wall-clock time** shows the practical effect, because a faster model sees more tokens in an hour. The report shows both.

### 3.2 Speed ladder
Each step keeps everything before it.

| Step | Change | Expected effect |
|---|---|---|
| S0 | FP32, attention written out by hand, standard AdamW | Baseline |
| S1 | Enable TF32 matmuls | Faster; should not change loss meaningfully |
| S2 | bf16 autocast | Faster, less memory |
| S3 | `scaled_dot_product_attention` (fused attention) | Faster and less memory, especially at longer contexts |
| S4 | Fused AdamW | A bit faster |
| S5 | `torch.compile` (WSL2 or Linux) | Usually faster after a compile delay |

Metrics: training tokens per second, peak memory and final bits per byte. A speed step that changes bits per byte by more than the run-to-run noise is a bug to investigate.

### 3.3 Quality ladder
Run on top of the fastest stable speed setting. Each step keeps everything before it.

| Step | Change | Why it might help |
|---|---|---|
| Q0 | GPT-2 style: learned positions, LayerNorm, GELU MLP, tied embeddings | Baseline |
| Q1 | Rotary position embeddings (RoPE) | Relative positions; no position table |
| Q2 | RMSNorm in place of LayerNorm | Simpler, slightly cheaper |
| Q3 | SwiGLU MLP, with hidden size chosen so the parameter count matches | Gated MLPs often learn more per parameter |
| Q4 | QK-norm (normalizing queries and keys) | More stable at higher learning rates |
| Q5 | Learning-rate sweep on Q4, keeping the best rate | Architecture changes often move the best learning rate |

### 3.4 One-at-a-time ablations
A ladder shows the order you chose. Ablations show each change's own effect. Starting from the final Q configuration, **remove one change at a time** and measure the loss. This shows whether a change only helped because of an earlier one.

### 3.5 Studies
| Study | Runs | Output |
|---|---|---|
| Tokenizer | Vocabulary 1k, 4k and 8k, same model body, **same training text (156 MB) and same validation stories (2 MB)** | Bits per byte and MB of text per second for each |
| Scaling | About 0.8M, 4.7M and 14M non-embedding parameters, several token budgets | Loss against parameters and against compute |
| Noise | Repeat baseline and final configuration with 3 seeds | Run-to-run spread, used to judge every other difference |

### 3.6 Deciding what counts as a real difference
A change counts as an improvement only if its gain is larger than **twice the standard deviation** across the 3 seeds of the baseline. Smaller differences are reported as "no clear effect".

## 4. Functional requirements

**Must** is required for the v1 release, **Should** comes next, and **Could** is optional.

| ID | Area | Requirement | Priority | Accepted when |
|---|---|---|---|---|
| FR-1 | Tokenizer | Train byte-level BPE from scratch at a chosen vocabulary size, with a deterministic tie-break | Must | Two runs give identical files |
| FR-2 | Tokenizer | Encode and decode with a round trip on any UTF-8 text | Must | Property test on random Unicode passes |
| FR-3 | Tokenizer | `<|endoftext|>` can only come from the data pipeline, never from story text | Must | Test passes |
| FR-4 | Data | Tokenize TinyStories into `uint16` train and validation files, storing the byte count of each split | Must | Byte counts match the source text |
| FR-5 | Data | Training batches come from a seeded sampler, so the same seed gives the same data order | Must | Two samplers with one seed give identical batches |
| FR-6 | Model | One GPT class with config options: position (learned or RoPE), norm (LayerNorm or RMSNorm), MLP (GELU or SwiGLU), QK-norm, tied embeddings, attention (manual or SDPA) | Must | Every combination runs forward and backward in a test |
| FR-7 | Model | No position can see a later position | Must | Changing a future token leaves earlier logits unchanged, for both attention types |
| FR-8 | Model | Manual and SDPA attention give the same output | Must | Maximum difference below 1e-5 in FP32 |
| FR-9 | Model | Report parameter counts, both total and without embeddings | Must | Matches the formula in ARCHITECTURE.md |
| FR-10 | Training | Precision, TF32, fused AdamW and compile are each config switches | Must | Each can be turned on and off independently |
| FR-11 | Training | AdamW with warm-up and cosine decay; weight decay only on matrices; gradient clipping | Must | Optimizer groups are listed in the log |
| FR-12 | Training | Stop after a set number of tokens, not steps | Must | Runs with different batch sizes see the same token count |
| FR-13 | Training | Save and resume model, optimizer, sampler position, step and random state | Must | A resumed run's loss curve continues the original within noise |
| FR-14 | Training | Log loss, learning rate, gradient norm, tokens per second and peak memory to CSV | Must | Log file has all columns |
| FR-15 | Evaluation | Bits per byte on a fixed validation set | Must | Matches a hand calculation on a tiny example |
| FR-16 | Experiments | One command runs a named experiment set (speed ladder, quality ladder, ablations, tokenizer, scaling, seeds) | Must | Writes one row per run to `results/runs.csv` |
| FR-17 | Experiments | Every result row stores config, seed, Git commit, GPU name, PyTorch version and run time | Must | Columns present |
| FR-18 | Experiments | Runs that already finished with the same configuration are skipped (matched by a hash of every setting that can change the result); interrupted runs resume | Must | Running twice does not repeat finished runs; changing a setting reruns only the affected runs |
| FR-19 | Report | Waterfall, loss curves, scaling plot and tokenizer chart are generated from `runs.csv` | Must | One command creates every chart |
| FR-20 | Generation | Sampling with temperature, top-k, top-p and a seed | Must | Same seed gives the same text |
| FR-21 | Generation | KV cache gives the same output as recomputation, including after the context window fills | Should | Token-for-token match well past `block_size` |
| FR-22 | Analysis | Memorization check: share of generated 8-grams found in the training text | Should | Reported for 100 samples |
| FR-23 | Analysis | Attention maps for each layer and head on chosen prompts | Should | Saved as images and JSON for the demo |
| FR-24 | Export | ONNX export of the final model | Should | Logits match PyTorch within 1e-3 |
| FR-25 | Demo | Browser page: generate text, show top-5 next tokens and attention | Should | Works in Chrome and Edge at https://arnavgoel28.github.io/tinylm/ |

## 5. Non-functional requirements

| ID | Quality | Requirement | How to check |
|---|---|---|---|
| NFR-1 | Reproducibility | Same config and seed give a final loss within 1% on the same machine | Rerun the baseline |
| NFR-2 | Fairness | Runs in a comparison share data order and evaluation text. Within one tokenizer this means the same tokens and windows; across tokenizers, the same training bytes and the same validation stories | Config check in the runner; `test_eval_set_bytes_same_text_for_any_tokenizer` |
| NFR-3 | Memory | Default configurations fit in 5 GB of VRAM | Peak memory column |
| NFR-4 | Run time | A default ablation run takes 15 minutes or less | Run time column |
| NFR-5 | Reliability | A crash loses at most 10 minutes of training | Checkpoint interval |
| NFR-6 | Honesty | Charts show the seed spread; nothing is reported from a single run without saying so | Chart review |
| NFR-7 | Portability | Tests pass on Windows and Linux on CPU | GitHub Actions on every push |
| NFR-8 | Reliability | A finished run is skipped only if its configuration is identical; a changed configuration is rerun; a failed run is recorded and the next run starts | Runner tests |
| NFR-9 | Exactness | Resuming an interrupted run gives exactly the same result as an uninterrupted one, with or without dropout | `test_resume_continues`, `test_resume_with_dropout_is_exact` |

## 6. Data
- **Source:** TinyStories on Hugging Face (`roneneldan/TinyStories`). Check its licence on the dataset page and credit it.
- **Splits:** the dataset's train and validation splits. The validation split is never used for training or for training the tokenizer.
- **Tokenizer training text:** a fixed sample of about 20 MB from the training split.
- **Evaluation set:** a fixed 2 MB slice of validation text, cut into the same windows for every model.

## 7. Metrics

| Metric | Definition | Why |
|---|---|---|
| **Bits per byte (BPB)** | Total cross-entropy in nats over the evaluation tokens, divided by (ln 2 × UTF-8 bytes of that text) | Compares models with different tokenizers fairly |
| Validation loss | Mean cross-entropy per token | Familiar; only comparable with the same tokenizer |
| Tokens per second | Training tokens processed per second after warm-up | Speed |
| Peak memory | `torch.cuda.max_memory_allocated()` | Fits the 6 GB GPU or not |
| Quality per hour | BPB reached after 30 minutes of training | Practical value of a speed change |
| 8-gram overlap | Share of generated 8-grams found in training text | Memorization check |

## 8. Visual results

| Visual | Shows |
|---|---|
| Ladder waterfall | BPB and tokens per second after each step, with seed error bars where available |
| Loss curves | Validation BPB against tokens and against wall-clock time |
| Ablation bars | Loss increase when each change is removed from the final model |
| Scaling plot | Final loss against non-embedding parameters, on log scales |
| Tokenizer chart | BPB and speed for each vocabulary size |
| Attention gallery | A grid of heads showing patterns such as previous-token and first-token attention |
| Sample gallery | Good samples, typical failures, and the memorization score |

## 9. Test plan

| Type | Test | Covers |
|---|---|---|
| Unit | Tokenizer is deterministic; round trip; special token safety | FR-1, FR-2, FR-3 |
| Unit | Data byte counts; seeded sampler | FR-4, FR-5 |
| Unit | Every config combination runs; leakage test; manual equals SDPA; parameter counts | FR-6, FR-7, FR-8, FR-9 |
| Integration | Switches toggle; optimizer groups; token budget; resume continues | FR-10 to FR-14 |
| Unit | Bits per byte on a hand-worked example | FR-15 |
| Integration | Tiny experiment set runs, skips finished runs, writes all columns; charts build | FR-16 to FR-19 |
| Unit | Seeded sampling; KV cache equals recomputation | FR-20, FR-21 |

## 10. Risks

| Risk | Effect | Response |
|---|---|---|
| Differences smaller than run-to-run noise | False conclusions | 3 seeds for key configs; the 2-standard-deviation rule |
| Learning rate is tuned for the baseline only | Later steps look worse than they are | Q5 sweeps the learning rate on the final architecture |
| Speed numbers vary with laptop heat and power | Unfair speed comparison | Plugged in, same power mode, median of steady-state steps |
| `torch.compile` unavailable on Windows | S5 is missing | Mark it "WSL2 only" or skip it |
| Training on validation text by mistake | Results are invalid | Split check in tests |

## 11. Done when
- [x] All Must requirements pass
- [x] Speed ladder, quality ladder and ablations are measured, with 3 seeds for the baseline and final configurations
- [x] Scaling and tokenizer studies are measured
- [x] Every chart is generated from `results/runs.csv`
- [x] README opens with a table of measured results
- [x] Failure section and memorization score are written
- [x] Browser demo works at https://arnavgoel28.github.io/tinylm/
