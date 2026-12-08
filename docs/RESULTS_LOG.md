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
