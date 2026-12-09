**Deprecated.** Superseded by `docs/UPDATEDPLAN.md` (current method plan) and `docs/RESULTS_LOG.md` (what was built and measured). Agents and readers should disregard this file.

# Project Plan

What we are building, why it should work, and how it is implemented. The task list and order are in `ROADMAP.md`; the rules and grading are in `REQUIREMENTS.md`.

---

## 1. What

We predict two outcomes for each hospital admission in PyHealth's synthetic MIMIC-III, using only the admission's diagnosis (ICD-9), procedure (ICD-9) and drug (ATC) codes:

| Task | Label | Positives |
|---|---|---|
| Mortality (primary) | `HOSPITAL_EXPIRE_FLAG` | 1,858 / 45,006 (4.13%) |
| Prolonged stay | stay > 7 days | 9,423 / 45,006 (20.94%) |

We replace the provided RNN baseline with a **code-level attention encoder** and show, with ablations over 3 seeds, which parts of it account for the gain.

### Where we start: the baseline

`baseline_synthetic_mimic3_rnn.py` trains PyHealth's `RNN` for 10 epochs. Test results over seeds 42/43/44 (`output/result_*_rnn_seed*.json`):

| Task | AUROC | AUPRC |
|---|---|---|
| Mortality | 0.862 ± 0.002 | 0.396 ± 0.019 |
| Prolonged stay | 0.599 ± 0.009 | 0.289 ± 0.005 |

These match the reference (0.86 and 0.59), so the pipeline is correct and these are the numbers we must beat.

---

## 2. Why

### The baseline's weakness

The cohort function wraps each admission's codes as **one visit**: `"conditions": [conditions]`. So every sample is a sequence of length 1. For each code type, PyHealth's RNN:

1. embeds every code,
2. **sums** the embeddings into one vector,
3. runs a GRU over a one-step sequence (so the recurrence does nothing),
4. concatenates the three type vectors and applies a linear head.

The model is therefore close to a bag-of-codes: a sum of embeddings per type. It cannot tell which codes matter more for a given patient, and it cannot model interactions between codes (for example, a diagnosis that is only dangerous together with a certain drug or procedure). Interactions across the three types are only seen by the final linear layer.

This is also why RETAIN and PyHealth's Transformer (both built for sequences of visits) should not help much here: their attention runs over visits, and there is only one.

### Our fix: attention over codes

The useful structure is **among the codes within the admission**, so we put attention there. Each code becomes a token, and all codes of all three types go into one set:

- **Self-attention** lets every code look at every other code, across types. A drug can change how a diagnosis is read. This is the interaction the RNN cannot model.
- **Attention pooling** learns a weight per code instead of summing them equally, so a few high-risk codes can dominate the prediction. The weights also give us interpretability for free (extra credit X2).
- **Type embeddings** tell the model whether a token is a diagnosis, a procedure or a drug, since some code vocabularies overlap and the role of a code depends on its type.
- **Class weighting** in the loss counters the 4% positive rate on mortality, which should help AUPRC most.

Because codes in an admission have no order, the encoder uses **no positional encoding**: it treats the admission as a set, which is what it is.

### What we expect

- **Mortality:** a gain in AUROC and a larger gain in AUPRC, since attention can focus on the few codes that signal death.
- **Prolonged stay:** little or no gain. Length of stay is only weakly encoded in the codes of the synthetic data (the baseline is at 0.60 AUROC). An honest null result with analysis earns full credit.
- **Ablations:** removing self-attention should cost the most if code interactions matter; removing type embeddings or class weighting should cost less. Either outcome is reportable as long as it is measured.

---

## 3. How

### Architecture

```
codes of the admission (dx + proc + drug), padded and masked
  → code embedding  +  type embedding (dx / proc / drug)          [use_type_emb]
  → N Transformer encoder layers, no positional encoding           [use_self_attn]
  → attention pooling: weight per code, weighted sum               (mean pooling when off)
  → dropout → linear → logit
  → BCE loss, positive class weighted                              [use_class_weight]
```

Each bracketed flag is one ablation. With every flag off, the model reduces to roughly the baseline's bag-of-codes, so Table 2 shows the contribution of each part.

### Fitting into the existing code

The new model follows the same interface as the models already in `MODELS`, so the rest of the script stays unchanged:

- `models/code_attention.py`: a PyHealth `BaseModel` subclass with the same constructor as `RNN` (`dataset, feature_keys, label_key, mode`, plus our kwargs). `forward()` returns `{loss, y_prob, y_true}`, which is what PyHealth's `Trainer` expects. It reuses `BaseModel`'s tokenizers to map codes to indices.
- `baseline_synthetic_mimic3_rnn.py`: add the class to `MODELS` and add a `--config` flag that reads a YAML file for epochs, batch size, learning rate and model kwargs.
- Data loading, the cohort function, the patient split (seed 42), the `Trainer`, evaluation and the result JSON stay exactly as they are. This keeps the cohort numbers and split identical to the baseline, so the comparison is fair and there is no leakage.

### Configs

```
configs/
  rnn.yaml                  baseline
  codeattn.yaml             full method (final, frozen after tuning)
  codeattn_no_selfattn.yaml
  codeattn_no_typeemb.yaml
  codeattn_no_classweight.yaml
```

Ablations are config files, not code forks. Tuning (embedding size, layers, learning rate, dropout) uses the validation split only; the test split is touched once per final run.

### Experiments and outputs

- Every config runs with seeds 42, 43 and 44. The method runs on both tasks; ablations run on mortality (prolonged stay optional).
- Each run writes `output/result_<task>_<model>_seed<N>.json` (same format as today) plus logs and a checkpoint.
- An aggregation script reads these JSONs and builds:
  - **Table 1:** RNN vs. method on both tasks, AUROC and AUPRC, mean ± std, plus a Δ row.
  - **Table 2:** mortality ablations, AUROC and AUPRC, mean ± std.
- A `run_all` script runs everything and then the aggregation, so the whole result set is one command.

### Cost

We report parameter count, training time (already in `train_seconds`), inference time and peak memory for the RNN and the method. A baseline run takes about 70 s, so the full grid (2 models × 2 tasks × 3 seeds plus 3 ablations × 3 seeds) fits in well under an hour.

### Extra credit

Both use the saved checkpoints, so they need no retraining:

- **Robustness:** randomly drop 10/30/50% of codes, or a whole code type, at test time and compare how fast RNN and method degrade.
- **Interpretability:** read the attention-pooling weights to list the most-attended codes for deaths vs. survivors, and study 2–3 confident errors.

---

## 4. Risks

| Risk | Plan |
|---|---|
| Method does not beat RNN on mortality | Tune on validation first; class weighting and attention pooling alone should still help AUPRC. Report honestly if not. |
| Prolonged stay shows no gain | Expected. Analyse why (weak signal in codes) instead of chasing it. |
| Large variance across seeds | Report mean ± std as required; do not cherry-pick seeds. |
| Checkpoints excluded by `.gitignore` (`*.ckpt`) | Force-add the final ones or document how to regenerate them (ROADMAP I3). |
| Long admissions make attention slow | Cap tokens per admission if needed and report the cap; the cost table will show it. |
