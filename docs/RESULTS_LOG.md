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

## 2026-12-08: Wave 3, final runs (`scripts/run_all.py`, test split, seeds 42/43/44)

- All 21 runs ran on this machine, one after another, with nothing else on the CPU.
- Cohort: every `stdout.txt` shows 45,006 samples and the split 36,011 / 4,495 / 4,500. Mortality has 1,858 positives (4.13%) and LOS 9,423 (20.94%). There is no cohort WARNING.
- Reproduction: the seed-42 RNN reproduces the Wave 0 local reference exactly (0.8639 / 0.4157).
- The method's seed-42 val AUROC (0.8572) matches tuning diagnostic I (0.8573).

### Table 1 (test, mean ± std over 3 seeds)

| Model | Mortality AUROC | Mortality AUPRC | LOS AUROC | LOS AUPRC |
|---|---|---|---|---|
| RNN | 0.865 ± 0.008 | 0.414 ± 0.013 | 0.598 ± 0.007 | 0.289 ± 0.005 |
| CodeAttention | 0.866 ± 0.007 | 0.401 ± 0.015 | 0.593 ± 0.003 | 0.280 ± 0.003 |
| Δ | +0.001 | −0.013 | −0.006 | −0.008 |

### Table 2 (mortality, test)

| Variant | AUROC | AUPRC |
|---|---|---|
| Full (codeattn) | 0.866 ± 0.007 | 0.401 ± 0.015 |
| − self-attention | 0.837 ± 0.023 | 0.271 ± 0.012 |
| − attention pooling (masked mean) | 0.857 ± 0.010 | 0.388 ± 0.002 |
| + class weighting | 0.855 ± 0.011 | 0.338 ± 0.048 |

### Per-seed test results (AUROC / AUPRC)

| Run | 42 | 43 | 44 |
|---|---|---|---|
| mortality rnn | 0.8639 / 0.4157 | 0.8575 / 0.4264 | 0.8732 / 0.4004 |
| mortality codeattn | 0.8686 / 0.3891 | 0.8584 / 0.4177 | 0.8715 / 0.3969 |
| mortality no_selfattn | 0.8107 / 0.2573 | 0.8461 / 0.2755 | 0.8538 / 0.2808 |
| mortality no_attnpool | 0.8670 / 0.3895 | 0.8479 / 0.3861 | 0.8548 / 0.3896 |
| mortality classweight | 0.8626 / 0.3628 | 0.8414 / 0.2823 | 0.8597 / 0.3677 |
| los rnn | 0.5936 / 0.2845 | 0.6061 / 0.2941 | 0.5956 / 0.2874 |
| los codeattn | 0.5955 / 0.2783 | 0.5924 / 0.2832 | 0.5896 / 0.2792 |

### Cost (mean over seeds; CPU Intel64 Family 6 Model 154, 12 cores, no GPU)

| Task | Model | Params | Param MB | Epochs | Train s | Test infer s |
|---|---|---|---|---|---|---|
| mortality | rnn | 1,716,609 | 6.55 | 10 | 162.7 | 0.78 |
| mortality | codeattn | 759,618 | 2.90 | 5 | 155.0 | 1.65 |
| mortality | codeattn_no_selfattn | 709,634 | 2.71 | 5 | 38.3 | 0.54 |
| mortality | codeattn_no_attnpool | 759,553 | 2.90 | 5 | 152.7 | 1.65 |
| mortality | codeattn_classweight | 759,618 | 2.90 | 5 | 155.3 | 1.72 |
| los | rnn | 1,716,609 | 6.55 | 10 | 149.7 | 0.72 |
| los | codeattn | 759,618 | 2.90 | 5 | 154.3 | 1.66 |

### Reading the results

- **Mortality:** CodeAttention ties the RNN on AUROC (+0.001, well inside one std of 0.007-0.008) and is 0.013 lower on AUPRC. The improvement over the baseline is not significant.
- **Ablations:** self-attention is the component that matters. Removing it costs 0.029 AUROC and 0.130 AUPRC. Attention pooling adds a little (+0.009 AUROC, +0.013 AUPRC). Class weighting hurts, most of all AUPRC (−0.063), and makes it unstable (std 0.048).
- **LOS:** a null result, as expected (Δ −0.006 AUROC).
- **Cost:** CodeAttention has 2.3× fewer parameters (64-d embeddings). Per epoch it trains about 2× slower than the RNN, and it is 2× slower at inference, but it trains for half as many epochs.
- AUPRC differs a lot across platforms (Mac and Windows differ by 0.04 on the same RNN run). All numbers here come from one machine.

## 2026-12-08: Wave 3, extra credit (mortality, seed 42 checkpoints, test split)

### X1: robustness (`output/robustness/`)

Codes are dropped at test time with a fixed RNG (seed 0). Each code type keeps at least 1 code. A fully dropped type becomes `<unk>`, so this measures distribution shift, not true absence.

| Perturbation | RNN AUROC / AUPRC | CodeAttention AUROC / AUPRC |
|---|---|---|
| none | 0.8639 / 0.4157 | 0.8686 / 0.3891 |
| drop 10% | 0.8679 / 0.3982 | 0.8650 / 0.3654 |
| drop 30% | 0.8439 / 0.3600 | 0.8523 / 0.3174 |
| drop 50% | 0.8360 / 0.2928 | 0.8284 / 0.2135 |
| all diagnoses dropped | 0.8718 / 0.3996 | 0.8753 / 0.3424 |
| all procedures dropped | 0.8371 / 0.3825 | 0.8509 / 0.3827 |
| all drugs dropped | 0.7664 / 0.1896 | 0.7377 / 0.1218 |

- **Drugs carry the most signal for both models.** Removing them costs about 0.10-0.13 AUROC and halves AUPRC or worse.
- **Diagnoses add almost nothing.** Dropping them leaves AUROC unchanged or slightly higher.
- **CodeAttention loses AUPRC faster under random drops:** −0.176 at 50%, against −0.123 for the RNN. Its AUROC holds better at 30%.
- **One draw only:** a single RNG draw on one seed. Treat differences under 0.01 as noise.

### X2: attention pooling weights (`output/interpret/interpret.md`)

- Test split: 4,500 admissions, 193 deaths. Codes are ranked by mean pooling weight in the admissions that contain them, with a minimum of 20 admissions.
- **Deaths:** several of the top codes are clinically plausible markers of dying in hospital:
  - diagnoses 99592 (severe sepsis), 0389 (septicemia), 78552 (septic shock), 2762 (acidosis);
  - procedures 9671 (mechanical ventilation) and 3891 (arterial catheterization).
- **Survivors:** some high-acuity codes rank high too (78551 cardiogenic shock, 42820 systolic heart failure). Attention marks codes as important for the prediction, but it is not a death signal on its own.
- **Confident errors:**
  - False positives attend to acute markers (acidosis 2762, arterial line 3891).
  - Confident false negatives (p < 0.002) are short admissions whose codes look routine (e.g. 6 codes: tobacco use disorder 3051, anemia 2859).
  - Codes alone cannot flag these deaths.
- **Caveat:** attention weights are not causal attributions. The report should say "attended", not "caused".

## 2026-12-08: Round 2, Steps A and B for CodeAttention v2 (`docs/UPDATEDPLAN.md`, mortality, validation only)

Up to 3 runs at a time on 4 threads each, so `train_seconds` are not clean.

Step A changes one setting at a time on seed 42. The reference R is the full model with drugs first (F1), `max_codes` 96 (F2) and 3 epochs (F6); counts, weight decay and code dropout are off.

| Run | Change | val AUROC | val AUPRC | Kept? |
|---|---|---|---|---|
| R | reference | 0.8553 | 0.3804 | reference |
| cap 64 | `max_codes` 64 | 0.8493 | 0.3808 | no (AUROC −0.006) |
| +counts (F3) | `use_counts` | 0.8468 | 0.3826 | no (AUROC −0.0085) |
| +wd 1e-4 (F4) | `weight_decay` 1e-4 | 0.8528 | 0.4008 | **yes** (AUPRC +0.020, AUROC −0.0025) |
| +wd 1e-3 | `weight_decay` 1e-3 | 0.8324 | 0.3373 | no |
| +code dropout 0.1 (F5) | on top of wd 1e-4 | 0.8541 | 0.3951 | no (AUPRC −0.0057) |
| +code dropout 0.2 | on top of wd 1e-4 | 0.8538 | 0.3880 | no |
| RETAIN | `--model retain`, 10 epochs | 0.8260 | 0.3463 | report only; still improving at epoch 9, 791 s |

**Step B** runs the frozen config (R + wd 1e-4) on 3 seeds:

| | Seed 42 | Seed 43 | Seed 44 | Mean val AUROC | Mean val AUPRC |
|---|---|---|---|---|---|
| CodeAttention v2 | 0.8528 / 0.4008 | 0.8714 / 0.3950 | 0.8678 / 0.3920 | 0.8640 | 0.3959 |
| RNN (Wave 3 JSONs) | 0.8701 / 0.4084 | 0.8690 / 0.4210 | 0.8689 / 0.4027 | 0.8693 | 0.4107 |

**FAIL:** CodeAttention v2 is below the RNN on both mean val AUROC (−0.005) and AUPRC (−0.015).

**Overfitting:**
- R overfits by epoch 2. Train loss falls 0.1195 → 0.1032 while val loss rises 0.1205 → 0.1230 and val AUPRC falls 0.398 → 0.380.
- With wd 1e-4, val loss falls every epoch on all 3 seeds. The train/val loss gap at epoch 2 is 0.001-0.007, against 0.020 without weight decay.
- With only 3 epochs, this may just mean training stopped before the peak.

**Frozen CodeAttention v2:** emb 64, 1 layer, 4 heads, dropout 0.1, lr 1e-3, weight decay 1e-4, 3 epochs, `max_codes` 96, drugs first, no counts, no code dropout. `codeattn_no_counts` is therefore identical to the full config.

**Next:** the FM bag-of-codes fallback (UPDATEDPLAN section 7), as the user approved in advance.

## 2026-12-08: Round 2, FM fallback (UPDATEDPLAN section 7, mortality, validation only)

`models/fm_codes.py` combines four parts:
- per-type sums of code embeddings;
- `log1p` code counts per type;
- the FM pairwise interaction `0.5*((Σe)² − Σe²)` over all codes;
- a 2-layer MLP on top.

The self-check verifies the interaction term against a brute-force sum over pairs.

Tuning runs (seed 42; up to 3 at a time, so timings are not clean):

| Run | Change from base | val AUROC | val AUPRC | best ep | Kept? |
|---|---|---|---|---|---|
| base | emb 64, hidden 64, dropout 0.1, wd 1e-4, 10 ep, interactions + counts | 0.8589 | 0.3534 | 7 | reference |
| dropout 0.3 | dropout | 0.8673 | 0.3893 | 6 | yes |
| wd 0 | weight decay | 0.8023 | 0.2183 | 6 | no |
| wd 1e-3 | weight decay | 0.8847 | 0.4595 | 7 | yes |
| emb 128 | embedding | 0.8359 | 0.3227 | 3 | no |
| no interactions | on base | 0.8701 | 0.3918 | 2 | info only |
| no counts | on base | 0.8453 | 0.3607 | 7 | info only |

**Frozen FM:** emb 64, hidden 64, dropout 0.3, lr 1e-3, weight decay 1e-3, 10 epochs, interactions and counts on.

**Step B: PASS.**

| | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---|---|---|---|
| FM | 0.8844 / 0.4595 | 0.8796 / 0.4558 | 0.8783 / 0.4417 | **0.8808 / 0.4523** |
| RNN (course defaults) | 0.8701 / 0.4084 | 0.8690 / 0.4210 | 0.8689 / 0.4027 | 0.8693 / 0.4107 |

FM seed-42 loss by epoch:

| Epoch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Train | 0.268 | 0.158 | 0.136 | 0.127 | 0.121 | 0.118 | 0.116 | 0.114 | 0.111 | 0.108 |
| Val | 0.166 | 0.142 | 0.130 | 0.121 | 0.117 | 0.113 | 0.112 | **0.110** | 0.110 | 0.110 |

- The train/val gap stays below 0.002 through epoch 8, so there is no early peak and fall.
- The base config (wd 1e-4) overfit hard: train loss fell to about 0.03 while val loss rose.

**Fairness check: weight decay on the RNN.** The orchestrator ran one informational run on validation, seed 42, with the course RNN plus weight decay 1e-3:
- Result: val AUROC **0.8844**, AUPRC **0.4425**, 581 s training. Val AUROC by epoch: 0.834, 0.857, 0.868, 0.877, 0.883, 0.871, 0.872, 0.884, 0.867, 0.884.
- Most of FM's validation gain over the course-default RNN comes from weight decay. On this seed FM equals the weight-decayed RNN on AUROC and is +0.017 on AUPRC.
- With weight decay the RNN trains 3.6× slower (581 s vs. about 160 s), probably because the dense decay update touches every row of the large embedding tables.
- **Decision:** add `configs/rnn_wd.json` as a tuned-baseline row in Table 1, with a second Δ row (FM − RNN with weight decay), so the comparison is fair. `run_all` now runs 30 runs:
  - rnn, rnn_wd, codeattn and fm on both tasks;
  - fm_no_interactions and fm_no_counts on mortality.
  The course-default RNN stays as the required baseline.
- **Not tuned for the RNN:** only weight decay 1e-3 was tried, matching FM's chosen value.

## 2026-12-09: Round 2 final runs (test)

**Interruption and resume.**
- The 30-run `run_all` started on 2026-12-08 at 16:44. At 18:06:22 Claude Code stopped it because the system was critically low on memory while the session was idle; Windows Update was servicing at the time.
- It stopped mid-epoch in `los_rnn_wd_seed43`, after 10 completed runs (all `rnn`, plus `rnn_wd` mortality seeds 42-44 and LOS seed 42). No code path stopped it on purpose: there is no early stopping or timeout.
- Changes made to finish the job:
  - `run_all` now skips any run whose `result_*.json` exists, so the 10 runs from 12-08 were kept.
  - The job was launched as a detached process outside Claude Code, with system sleep blocked while it ran.
  - The partial `los_rnn_wd_seed43` folder was deleted.

**Scope.**
- 14 new runs:
  - `rnn_wd` LOS seeds 43-44;
  - `fm` on both tasks;
  - `fm_no_interactions` and `fm_no_counts` on mortality.
- CodeAttention v2 was dropped from `run_all` and Table 1 because it failed Step B on validation.
- The v1 CodeAttention outputs were removed from `output/`; they remain in commit `b201996`.
- Everything is now 24 runs over 3 seeds (42, 43, 44).

### Table 1 (test, mean ± std over 3 seeds)

| Model | Mortality AUROC | Mortality AUPRC | LOS AUROC | LOS AUPRC |
|---|---|---|---|---|
| RNN | 0.865 ± 0.008 | 0.414 ± 0.013 | 0.598 ± 0.007 | 0.289 ± 0.005 |
| RNN + weight decay | 0.875 ± 0.003 | 0.445 ± 0.017 | 0.608 ± 0.003 | 0.299 ± 0.002 |
| FM | **0.876 ± 0.002** | **0.483 ± 0.012** | **0.618 ± 0.002** | **0.306 ± 0.002** |
| Δ (FM - RNN) | +0.011 | +0.069 | +0.019 | +0.018 |
| Δ (FM - RNN + weight decay) | +0.001 | +0.039 | +0.009 | +0.008 |

### Table 2 (mortality ablations, test)

| Variant | AUROC | AUPRC |
|---|---|---|
| FM (full) | 0.876 ± 0.002 | 0.483 ± 0.012 |
| − pairwise interactions | 0.870 ± 0.002 | 0.464 ± 0.010 |
| − log counts | 0.877 ± 0.003 | 0.479 ± 0.008 |

### Cost (mean per run, same CPU)

| Model | Params | Train s (mortality / LOS) | Infer s (mortality / LOS) |
|---|---|---|---|
| RNN | 1,716,609 | 230 / 264 | 0.97 / 1.08 |
| RNN + weight decay | 1,716,609 | 664 / 509 | 5.09 / 3.84 |
| FM | 726,209 | 82 / 82 | 0.63 / 0.66 |

The RNN timings come from 12-08 and the rest from 12-09, under different background load, so compare them roughly only.

**Findings.**
- **FM beats the course RNN on every metric of both tasks.** The largest gain is mortality AUPRC, +0.069 (0.414 → 0.483), which is about 5× the RNN's seed std.
- **FM against the fair baseline (RNN + weight decay):**
  - Mortality AUROC is a tie (+0.001).
  - Mortality AUPRC is clearly better (+0.039, about 2-3 std).
  - LOS is better on both metrics (+0.009 AUROC, +0.008 AUPRC; each about 3-4 std).
  - Part of FM's gain over the course RNN comes from weight decay. The rest comes from the model.
- **The FM interaction term carries signal.** Removing it costs 0.006 AUROC and 0.019 AUPRC on mortality.
- **Log counts make no difference on test** (within noise). On validation, at the old wd 1e-4 base, removing them hurt; with wd 1e-3 they are not needed.
- **LOS is still weak for every model** (AUROC around 0.6). Codes carry little signal about length of stay.
- **FM is cheaper:** 2.4× fewer parameters, about 3× faster training than the RNN and about 6-8× faster than the RNN with weight decay, and faster inference.
- `output/robustness/` and `output/interpret/` still describe CodeAttention v1 (12-07). They were not re-run for FM.

## 2026-12-09: Deliverables rebuilt around FM

**Tables:** `aggregate.py` now follows the handout's required layout:
- Table 1 has the columns Mortality AUPRC, Mortality AUROC, Prolonged stay AUPRC, Prolonged stay AUROC, and the rows Baseline (RNN), Our method (FM), Δ (Method − Baseline), plus the RNN + weight decay row and its Δ row.
- Table 2 has the rows Full, w/o C1 and w/o C2, and the columns AUPRC and AUROC.

**Code:**
- `run_all.py` accepts config names, so one command trains the baseline only (`run_all.py rnn`) or the method only (`run_all.py fm fm_no_interactions fm_no_counts`).

**Robustness** (`scripts/robustness.py`; RNN, RNN + wd and FM; mortality, seed-42 checkpoints, test):

| Perturbation | RNN AUROC / AUPRC | RNN + wd | FM |
|---|---|---|---|
| none | 0.864 / 0.416 | 0.875 / 0.441 | 0.878 / 0.496 |
| drop 10% | 0.868 / 0.398 | 0.870 / 0.413 | 0.874 / 0.466 |
| drop 30% | 0.844 / 0.360 | 0.857 / 0.372 | 0.852 / 0.425 |
| drop 50% | 0.836 / 0.293 | 0.832 / 0.315 | 0.825 / 0.339 |
| no diagnoses | 0.872 / 0.400 | 0.874 / 0.430 | 0.875 / 0.471 |
| no procedures | 0.837 / 0.383 | 0.858 / 0.440 | 0.858 / 0.470 |
| no drugs | 0.766 / 0.190 | 0.792 / 0.227 | 0.786 / 0.248 |

- FM has the best AUPRC under every perturbation.
- FM's AUROC degrades fastest at 50% dropped. Its interaction features scale with admission size, so heavy dropping shifts its inputs most.

**Interpretability:** `scripts/interpret.py` was rewritten from CodeAttention attention to FM occlusion attribution, saved to `output/interpret/interpret.md`. The contribution of a code is the drop in the logit when that code is removed. Code descriptions come from PyHealth's `InnerMap`.
- Drugs account for 78% of absolute contribution, diagnoses 14% and procedures 7%.
- Risk-raising codes in deaths: IV morphine (+1.74), mechanical ventilation, intubation, norepinephrine, phenylephrine and septicemia.
- Risk-lowering codes in survivors: routine oral drugs.
- Confident false positives are survivors who received critical-care drugs.

**Figures:** `scripts/figures.py` writes `report/figures/main_results`, `ablation` and `loss_curves`. `robustness.png` is copied from `output/robustness/`.
- The `rnn` `log.txt` files hold two runs, from 12-07 and 12-08. The loss curves use the last 10 epochs, which belong to the reported 12-08 run.

**Report:** a draft in `report/main.tex`, to be uploaded with `figures/` into the NeurIPS 2024 Overleaf template. It has not been compiled locally because no LaTeX is installed here; the estimated length is 8-9 pages.

**Presentation:** `docs/PRESENTATIONPLAN.md` is rewritten around FM (9 slides, about 9:15). The earlier plans are archived verbatim at the end of the file.
