# Updated Plan: fixing CodeAttention

The first version of CodeAttention ties the RNN instead of beating it. This plan lists the fixes to the current architecture and how we test them. Numbers come from `RESULTS_LOG.md` and `output/tables.md`.

**Goals**
1. Beat the RNN on mortality (test AUROC and AUPRC, mean over 3 seeds).
2. Train faster than the RNN.
3. Stop overfitting.

---

## 1. Where we are

| Mortality (test, 3 seeds) | AUROC | AUPRC | Train s |
|---|---|---|---|
| RNN | 0.865 ± 0.008 | 0.414 ± 0.013 | 163 |
| CodeAttention | 0.866 ± 0.007 | 0.401 ± 0.015 | 155 |
| Δ | +0.001 | −0.013 | |

## 2. Why the current model falls short

**The token cap cuts the most useful codes.**
- `models/code_attention.py` puts codes in the order diagnoses, procedures, drugs, then keeps the first `max_codes=128`, so only drugs are ever lost.
- The robustness test shows drugs carry most of the signal: dropping all of them costs 0.13 AUROC. Dropping all diagnoses *raises* AUROC by 0.007.
- The cut admissions are the longest ones, which are likely the sickest.

**Softmax pooling throws away admission size.**
- The pooling weights sum to 1, so an admission with 10 codes and one with 150 can pool to the same vector.
- The RNN adds up its embeddings, which keeps the count.
- Diagnostic E (sum pooling) had higher val AUPRC than softmax pooling (0.387 vs. 0.379) but lower AUROC: the count helps, but losing attention costs more.

**The model overfits early.**
- Every validation curve peaks at epoch 2 (0-indexed) and then falls.
- There is no weight decay, and dropout inside the encoder was removed for speed.

**Training cost is driven by sequence length.**
- Self-attention is about 75% of training time (155 s with it, 38 s without).
- Step time grows with the number of tokens: at embedding 64, 0.37 s per step with a cap of 128 and 0.22 s with a cap of 96.

---

## 3. The fixes

| # | Fix | What changes | Why | Goal |
|---|---|---|---|---|
| F1 | **Drugs first** | Build the token list as drugs, procedures, diagnoses before the cap | Truncation then drops diagnoses, which carry almost no signal, instead of drugs | Accuracy |
| F2 | **Lower cap** | `max_codes` 128 → 96 (also try 64) | Safe once F1 makes the cut hit diagnoses; about 40% faster per step | Speed |
| F3 | **Count features** | `log(1 + count)` of codes per type, taken before truncation, concatenated to the pooled vector; head input becomes `embedding_dim + 3`; flag `use_counts` | Gives back the admission-size signal the RNN has, while keeping attention | Accuracy |
| F4 | **Weight decay** | New config key `weight_decay`, passed to `trainer.train(weight_decay=...)`; PyHealth's Trainer already supports it. Try 1e-4 and 1e-3 | Standard regulariser; costs nothing | Overfitting |
| F5 | **Code dropout in training** | During training only, randomly remove a fraction `code_dropout` of each admission's codes (try 0.1, 0.2), keeping at least one | Acts as data augmentation, and shorter sequences train faster | Overfitting, speed |
| F6 | **Fewer epochs** | `epochs` 5 → 3 | Curves peak at epoch 2; the best checkpoint is kept anyway | Speed |

The RNN keeps the course defaults (10 epochs, batch 64, lr 1e-3), as before.

---

## 4. How we test them

All tuning uses the **validation split only** (`--no-test`, output written outside `output/`). The test split is used once, in Step C.

**Step A: one change at a time (seed 42).**
1. Start from F1 + F2 + F6. This is the new reference.
2. Add F3, then F4, then F5, one at a time.
3. Keep a fix only if it improves val AUROC or AUPRC without lowering the other by more than 0.005.

**Step B: check across seeds.**
- Run the combined config on seeds 42, 43 and 44 (validation).
- Compare against the RNN's `val_auroc` and `val_auprc` already saved in the Wave 3 result JSONs.
- Go on only if the mean of both beats the RNN. Otherwise, switch to the fallback (section 7).

**Step C: final runs.**
- Freeze `configs/codeattn.json` and rerun `scripts/run_all.py` (test split, 3 seeds, all ablations).

**Time budget:** each run takes about 1–1.5 min on this CPU, so Steps A and B (about 10 runs) take about 15 min. Step C is 21 runs.

---

## 5. Ablations (new Table 2)

| Variant | Config |
|---|---|
| Full | `codeattn` |
| − self-attention | `codeattn_no_selfattn` |
| − attention pooling | `codeattn_no_attnpool` |
| − count features | `codeattn_no_counts` (new) |

`codeattn_classweight` leaves the main table; its result stays in `RESULTS_LOG.md` as a negative finding. Update `ABLATIONS` in `scripts/run_all.py` and `ABL` in `scripts/aggregate.py` to match.

---

## 6. What counts as success

- **Accuracy:** mean test AUROC above 0.865 and AUPRC above 0.414. If the gain is within one std, the report says so plainly.
- **Speed:** mean `train_seconds` below the RNN's (about 160 s).
- **Overfitting:** validation curves stop peaking in the first epochs and falling afterwards; the report shows the train/val gap.

---

## 7. Fallback if Step B fails

**FM bag-of-codes model.** It keeps what makes the RNN strong and adds the code interactions the ablations showed matter, without self-attention's cost:

```
codes → embeddings
  ├─ sum per type + log(count per type)
  └─ pairwise interactions: 0.5 * [(Σe)² − Σe²]   (linear time)
→ concat → 2-layer MLP → logit
```

- Expected to train about 4× faster than the RNN.
- Same test protocol as section 4.

**RETAIN.** One validation run of `--model retain`, used only in the report, to show why attention over visits cannot help when every sample is one visit.

---

## 8. Caveats the report must state

- The RNN is not tuned; the method is.
- The token cap and how many admissions it truncates (after F1, it drops diagnoses, not drugs).
- The models train for different numbers of epochs.
- AUPRC varies across platforms (Mac vs. Windows differ by 0.04 on the same RNN run). All numbers come from one machine.

---

## 9. Files to change

| File | Change |
|---|---|
| `models/code_attention.py` | F1, F3, F5, plus self-test asserts for each |
| `baseline_synthetic_mimic3_rnn.py` | Read `weight_decay` from the config and pass it to `trainer.train` |
| `configs/codeattn*.json` | New keys: `use_counts`, `code_dropout`, `weight_decay`; new `max_codes` and `epochs` |
| `configs/codeattn_no_counts.json` | New ablation config |
| `scripts/run_all.py`, `scripts/aggregate.py` | New ablation list |
| `README.md` | Document the new config keys |
| `docs/RESULTS_LOG.md` | Record the Step A–C results |
