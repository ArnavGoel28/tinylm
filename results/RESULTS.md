# Results

Generated from `runs.csv` by `python -m tinylm.report`.

- Seed standard deviation (baseline): 0.0018 BPB. Differences under 0.0037 are treated as no clear effect.
- Seed standard deviation (final): 0.0018 BPB. Differences under 0.0036 are treated as no clear effect.

![speed_ladder.png](speed_ladder.png)
![quality_waterfall.png](quality_waterfall.png)
![ablations.png](ablations.png)
![lr_sweep.png](lr_sweep.png)
![scaling.png](scaling.png)
![tokenizer.png](tokenizer.png)
![curves.png](curves.png)

## All runs

| Run | BPB | Val loss | k tok/s | Peak MB | Params | Minutes |
|---|---|---|---|---|---|---|
| smoke-tiny-a | 1.6923 | 4.7100 | 20.4 | 109 | 0.36M | 0.2 |
| smoke-tiny-b | 1.7012 | 4.7348 | 12.9 | 109 | 0.36M | 0.3 |
| shakespeare-karpathy-char | 2.4699 | 1.7120 | 140.6 | 1620 | 10.75M | 14.3 |
| seeds-baseline-q0-seed1 | 0.7452 | 2.0488 | 198.2 | 1867 | 5.84M | 3.4 |
| seeds-baseline-q0-seed2 | 0.7470 | 2.0537 | 201.6 | 1867 | 5.84M | 3.3 |
| seeds-baseline-q0-seed3 | 0.7489 | 2.0588 | 202.5 | 1867 | 5.84M | 3.2 |
| speed-s0-baseline | 0.7456 | 2.0499 | 59.6 | 3429 | 5.84M | 11.3 |
| speed-s1-tf32 | 0.7451 | 2.0485 | 70.2 | 3429 | 5.84M | 9.5 |
| speed-s2-bf16 | 0.7455 | 2.0496 | 88.1 | 3016 | 5.84M | 7.6 |
| speed-s3-sdpa | 0.7459 | 2.0507 | 211.2 | 1867 | 5.84M | 3.2 |
| speed-s4-fused-adamw | 0.7452 | 2.0488 | 221.9 | 1867 | 5.84M | 3.0 |
| quality-q0-gpt2-style | 0.7452 | 2.0488 | 222.0 | 1867 | 5.84M | 3.0 |
| quality-q1-rope | 0.7195 | 1.9781 | 169.0 | 2010 | 5.77M | 4.0 |
| quality-q2-rmsnorm | 0.7216 | 1.9838 | 140.1 | 2217 | 5.77M | 4.8 |
| quality-q3-swiglu | 0.6971 | 1.9166 | 131.2 | 2408 | 5.72M | 5.1 |
| quality-q4-qk-norm | 0.6916 | 1.9015 | 98.4 | 2702 | 5.72M | 6.8 |
| lr-lr-0.0003 | 0.7956 | 2.1873 | 98.4 | 2702 | 5.72M | 6.8 |
| lr-lr-0.0006 | 0.7185 | 1.9754 | 98.4 | 2702 | 5.72M | 6.8 |
| lr-lr-0.001 | 0.6916 | 1.9015 | 98.4 | 2702 | 5.72M | 6.8 |
| lr-lr-0.002 | 0.6824 | 1.8762 | 98.4 | 2702 | 5.72M | 6.8 |
| lr-lr-0.004 | 0.6773 | 1.8622 | 98.4 | 2702 | 5.72M | 6.8 |
| ablate-final | 0.6773 | 1.8622 | 98.4 | 2702 | 5.72M | 6.8 |
| ablate-minus-rope | 0.7027 | 1.9319 | 118.5 | 2655 | 5.79M | 5.6 |
| ablate-minus-rmsnorm | 0.6785 | 1.8654 | 113.5 | 2495 | 5.72M | 5.9 |
| ablate-minus-swiglu | 0.6861 | 1.8863 | 103.9 | 2511 | 5.77M | 6.4 |
| ablate-minus-qk_norm | 0.6820 | 1.8751 | 131.2 | 2408 | 5.72M | 5.1 |
| seeds-final-final-seed1 | 0.6773 | 1.8622 | 98.4 | 2702 | 5.72M | 6.8 |
| seeds-final-final-seed2 | 0.6802 | 1.8701 | 98.4 | 2702 | 5.72M | 6.8 |
| seeds-final-final-seed3 | 0.6807 | 1.8714 | 98.4 | 2702 | 5.72M | 6.8 |
| tokenizer-vocab-1024 | 0.7347 | 1.5743 | 107.3 | 2020 | 4.94M | 6.2 |
| tokenizer-vocab-4096 | 0.6773 | 1.8622 | 98.4 | 2702 | 5.72M | 6.8 |
| tokenizer-vocab-8192 | 0.6715 | 1.9247 | 88.7 | 3612 | 6.77M | 7.5 |
| scaling-small-10m | 0.9667 | 2.6577 | 312.9 | 1511 | 1.33M | 0.6 |
| scaling-small-20m | 0.8331 | 2.2904 | 319.0 | 1511 | 1.33M | 1.1 |
| scaling-small-40m | 0.7619 | 2.0948 | 320.9 | 1511 | 1.33M | 2.2 |
| scaling-base-10m | 1.0234 | 2.8135 | 98.4 | 2702 | 5.72M | 1.7 |
| scaling-base-20m | 0.8097 | 2.2260 | 98.4 | 2702 | 5.72M | 3.4 |
| scaling-base-40m | 0.6773 | 1.8622 | 98.4 | 2702 | 5.72M | 6.8 |
| scaling-large-10m | 0.9731 | 2.6752 | 44.2 | 4508 | 15.74M | 3.8 |
| scaling-large-20m | 0.7752 | 2.1311 | 44.2 | 4508 | 15.74M | 7.5 |
| scaling-large-40m | 0.6578 | 1.8085 | 39.1 | 4508 | 15.74M | 16.7 |
