# TinyLM

**What makes a small language model learn efficiently?**

A measured study on one laptop GPU. A GPT-style baseline is trained, then improved one change at a time under a fixed token budget, measuring quality in bits per byte and speed in tokens per second.

> **Result:** not measured yet.

## Status
Built in phases; see [docs/PLAN.md](docs/PLAN.md).

- [ ] Phase 1: tokenizer and data
- [ ] Phase 2: model
- [ ] Phase 3: training and evaluation
- [ ] Phase 4: experiments
- [ ] Phase 5: analysis and write-up

## Documents
- [Requirements](docs/SRS.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Build plan](docs/PLAN.md)

## Credits
The baseline follows the design in Andrej Karpathy's "Let's build GPT: from scratch, in code, spelled out" video and his nanoGPT repository. The data is TinyStories (Eldan and Li, 2023).
