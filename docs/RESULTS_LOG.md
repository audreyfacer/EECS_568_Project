# Results Log

Dated record of the numbers and decisions from the method build. Rules are in `REQUIREMENTS.md`, the method in `PROJECTPLAN.md`.

## 2026-12-07: Setup decisions

- Work happens on the local branch `agents/method-build`.
- Configs are JSON files in `configs/`, read with the standard library, so the course-pinned `requirements.txt` stays unchanged.
- Method change from `PROJECTPLAN.md`: **no type embedding**. PyHealth already gives each code type its own embedding table, so a per-type vector would add nothing the tables cannot learn. Attention pooling (`use_attn_pool`) is ablated instead.
- Ablations on mortality:
  - `use_self_attn`: Transformer encoder over the codes;
  - `use_attn_pool`: attention pooling, versus masked mean pooling;
  - `use_class_weight`: `pos_weight` in the BCE loss, computed from the train split only.
- Tuning and dev runs use `--no-test` and write outside `output/`, so the test split is touched only by the final runs.
- Only the method is tuned. The RNN keeps the course defaults (10 epochs, batch 64, lr 1e-3). The report must state this.

## 2026-12-07: Wave 0, local reference run

The unchanged script ran on this Windows machine (CPU, 12 cores): `--task mortality --seed 42`.

| Source | Test AUROC | Test AUPRC |
|---|---|---|
| Teammate's Mac (`output/result_mortality_rnn_seed42.json`) | 0.8595 | 0.3751 |
| This machine | 0.8639 | 0.4157 |

- Cohort: 45,006 samples, 1,858 positives (4.13%); split 36,011 / 4,495 / 4,500. These match the specification, with no cohort WARNING.
- The same code and seed give different numbers on the two platforms. AUPRC differs by 0.04, a sign that it is volatile at a 4% positive rate.
- Decision: every final number, the RNN included, is rerun on this machine by `run_all`. The Mac JSONs are not mixed into the tables.
- Timing: the first data load took 366 s while the PyHealth cache was being built. Training took 328 s, slowed by other jobs on the CPU, so it is not a cost-table number.

## 2026-12-07: Wave 2, compute cost of self-attention

- One full-data codeattn run (10 epochs, batch 64, emb 128, 1 layer) takes about 9 min per epoch on this CPU, about 90 min per run. The RNN takes about 5 min.
- Per training step on dev data:

  | Model | Seconds per step |
  |---|---|
  | RNN | 0.06 |
  | codeattn, with self-attention | 0.67 |
  | codeattn, without self-attention | 0.02 |

- Cause: each code type was padded separately to the batch maximum. A batch was therefore about (max diagnoses + max procedures + max drugs) ≈ 250 tokens long.
- Codes per admission, with no duplicates within an admission:

  | Type | Mean | p95 | Max |
  |---|---|---|---|
  | Diagnoses | 9.6 | 18 | 63 |
  | Procedures | 3.7 | 9 | 35 |
  | Drugs | 29.2 | 85 | 284 |

- Fix: pack each admission's codes before padding, so the batch length becomes the longest admission in the batch. The model computes the same thing, because padding is masked.
- Data note: the drug codes in this dataset are NDC codes, not ATC as `REQUIREMENTS.md` says.

## 2026-12-07: Wave 2, making codeattn affordable

Profiling showed that dropout mask generation (`aten::bernoulli_`) took 42% of the encoder's step time on CPU.

Cost changes:
- Codes are packed per admission before padding. This saves about 10%, because one long admission still sets the batch width.
- **Token cap `max_codes=128`:** an admission's codes are taken in the order diagnoses, procedures, drugs and cut after 128, so only trailing drugs are lost. This truncates 2.44% of admissions; the share would be 7.33% at a cap of 96 and 21.1% at 64.
  - Total codes per admission: mean 42.6, p95 108, p99 156, max 352.
  - `PROJECTPLAN.md` allowed a cap ("Cap tokens per admission if needed and report the cap").
  - The RNN still sees every code. The report must say so.
- **No dropout inside the Transformer layer.** Measured on one encoder layer (batch 64, 128 tokens): 0.45 s per step, against 0.20 s without dropout. The `dropout` hyperparameter now applies only before the output layer.
- Per-step cost on full-data batches, before turning off encoder dropout (batch 64, 10 threads, CPU idle):

  | Embedding | No cap | Cap 128 | Cap 96 |
  |---|---|---|---|
  | 128 | 0.79 s | 0.50 s | 0.36 s |
  | 64 | 0.64 s | 0.37 s | 0.22 s |

Tuning:
- The first M3 run (embedding 128, encoder dropout 0.1, no cap) was stopped after 2 epochs. Its val AUROC was 0.8415 after epoch 0 and 0.8505 after epoch 1.
- The grid is reduced to 4 runs, a half-fraction of emb {64,128} × layers {1,2} × lr {1e-3,5e-4}, with dropout 0.1. Two run at a time with 5 threads each; selection is on val AUROC.

## 2026-12-07: Wave 2, tuning grid (mortality, seed 42, validation only)

4 runs, with 2 running at a time on 5 threads each, so `train_seconds` are not clean cost numbers. Dropout 0.1, 4 heads, `max_codes` 128, 10 epochs, batch 64; selection on val AUROC.

| emb | layers | lr | val AUROC | val AUPRC | best epoch (0-idx) | train s |
|---|---|---|---|---|---|---|
| **64** | **1** | **1e-3** | **0.8457** | **0.3756** | 2 | 636 |
| 128 | 1 | 5e-4 | 0.8447 | 0.3487 | 1 | 1880 |
| 64 | 2 | 5e-4 | 0.8436 | 0.3679 | 2 | 904 |
| 128 | 2 | 1e-3 | 0.8399 | 0.3433 | 1 | 3238 |
| RNN reference | | 1e-3 | 0.8701 | 0.4084 | | |

Val AUROC by epoch for the chosen config: 0.8385, 0.8393, **0.8457**, 0.8189, 0.8203, 0.8161, 0.8192, 0.8241, 0.8179, 0.8128.

- Every config peaks at epoch 1-2 and then overfits; larger models overfit faster.
- The 4 configs are within 0.006 of each other.
- The best codeattn is **0.024 val AUROC below the RNN**.
- Frozen for now: emb 64, 1 layer, lr 1e-3.
- Next: diagnostic runs on validation (class weighting; pooling that discards the code count) before the final runs.

## 2026-12-07: Wave 2, diagnostics and frozen config (mortality, seed 42, validation only)

Starting point: emb 64, 1 layer, lr 1e-3, `max_codes` 128. Each diagnostic changes one thing.

| Run | Change | Epochs | val AUROC | val AUPRC |
|---|---|---|---|---|
| A | no class weight | 3 | 0.8573 | 0.3791 |
| B | no self-attention (class weight on) | 3 | 0.8482 | 0.3105 |
| C | no self-attention, no class weight | 3 | 0.8203 | 0.2704 |
| D | gated sigmoid pooling (keeps code count), no class weight | 5 | 0.8260 | 0.3385 |
| E | sum pooling, as in the RNN, no class weight | 5 | 0.8235 | 0.3869 |
| F | no self-attention, gated pooling, no class weight | 5 | 0.7854 | 0.3515 |
| G | dropout 0.3, no class weight | 5 | 0.8559 | 0.3956 |
| H | dropout 0.5, no class weight | 5 | 0.8504 | 0.3831 |
| I | dropout 0.1, no class weight | 5 | **0.8573** | 0.3791 |
| RNN | course defaults | 10 | 0.8701 | 0.4084 |

Findings:
- **Class weighting** (`pos_weight` ≈ 23) costs 0.012 val AUROC when self-attention is on. It is turned off in the full model.
- **Pooling that keeps the code count** (gated or sum) is worse. The hypothesis that softmax pooling loses a useful "number of codes" signal is rejected; softmax attention pooling stays.
- **More dropout** does not help AUROC. Dropout 0.3 gives the best AUPRC (0.396), but selection is on AUROC.
- Every curve peaks at epoch 2 (0-indexed).
- Self-attention: the only clean comparison is C vs. A (both without class weighting), where it adds +0.037 val AUROC. With class weighting on, removing it changes little: B 0.8482 vs. the grid model 0.8457, a −0.0025 difference for self-attention.

**Frozen method:**
- `configs/codeattn.json`: emb 64, 1 layer, 4 heads, dropout 0.1, lr 1e-3, batch 64, **5 epochs**, no class weight, `max_codes` 128.
- 5 epochs: every validation curve peaks at epoch 2, and the best checkpoint is kept anyway. The RNN keeps the course default of 10.

Variants for Table 2:
- `codeattn_no_selfattn`
- `codeattn_no_attnpool`
- `codeattn_classweight`: renamed from `codeattn_no_classweight`, because class weighting is now *added* to the full model rather than removed.

The method is **0.013 val AUROC below the RNN** on seed 42. This is expected to carry over to test. It is flagged as a question for the user.
