# Presentation Plan (final: FM bag-of-codes)

**Format:**
- 8–10 minutes, 10 slides, target 9 min 30 s.
- Every member presents.
- The course requires the flow Motivation → Method → Results → Takeaways, and the key tables plus at least one insight.

**Sources:**
- Numbers: `output/tables.md` and `docs/RESULTS_LOG.md`, 2026-12-09 entry. Test split, mean ± std over seeds 42, 43, 44.
- Figures: `report/figures/`.

The archive at the end keeps the earlier CodeAttention plans for reference. Do not present from it.

| Slide | Title | Section | Speaker | Time |
|---|---|---|---|---|
| 1 | Predicting outcomes from admission codes | Motivation | Member 1 | 0:45 |
| 2 | Data and task | Motivation | Member 1 | 1:00 |
| 3 | The challenge: one visit per sample | Method | Member 2 | 1:00 |
| 4 | First attempt: CodeAttention | Method | Member 2 | 0:45 |
| 5 | Our method: FM bag-of-codes | Method | Member 2 | 1:30 |
| 6 | Experimental setup and overfitting | Results | Member 3 | 0:30 |
| 7 | Main results (Table 1) | Results | Member 3 | 1:30 |
| 8 | Ablations and cost (Table 2) | Results | Member 4 | 1:00 |
| 9 | Insight: what drives predictions | Results | Member 4 | 0:45 |
| 10 | Takeaways and limitations | Takeaways | Member 4 | 0:45 |

---

## Slide 1: Predicting outcomes from admission codes (Motivation)

- **Question:** can the diagnosis, procedure and drug codes of one hospital admission predict:
  - whether the patient dies in hospital?
  - whether the stay lasts more than 7 days?
- **Why it matters:** codes exist for every admission. Early risk flags help triage and bed planning at no extra data cost.
- **Goal (course):** beat the provided RNN baseline with an advanced deep learning method; mortality is the headline task.
- **Speaker note:** one sentence on the result to hook the audience: "We beat the baseline on both tasks, with a model that is smaller and 3× faster."

## Slide 2: Data and task (Motivation)

- **Data:** PyHealth synthetic MIMIC-III, the official course copy, verified by checksum. It contains no real patients.
- **Visual:** the cohort table, which our pipeline reproduces exactly:

  | Quantity | Value |
  |---|---|
  | Admissions in cohort | 45,006 |
  | Mortality positives | 1,858 (4.1%) |
  | Prolonged-stay positives | 9,423 (20.9%) |
  | Train / val / test (by patient, seed 42) | 36,011 / 4,495 / 4,500 |

- **Input:** the admission's codes only:
  - ICD-9 diagnoses: 9.6 per admission;
  - ICD-9 procedures: 3.7 per admission;
  - NDC drug codes: 29.2 per admission.

  No times, labs or discharge fields.
- **Output:** two probabilities, from one model per task.
- **Metrics:** AUROC and AUPRC. AUPRC matters most, because only 4% of admissions end in death.

## Slide 3: The challenge: one visit per sample (Method)

- In this cohort every sample is **one admission = one visit**.
- **The baseline RNN:**
  - It sums the code embeddings per type, then runs a GRU for a single step.
  - It is effectively a function of three sums of codes.
  - It cannot directly model "drug A matters more when diagnosis B is present".
- **Existing methods** (RETAIN, BEHRT-style Transformers) are built for sequences of visits. Here their sequence has length 1.
- **The useful structure is among the codes inside the admission**, and code combinations carry meaning (for example, vasopressors + sepsis).
- **Visual:** a diagram of codes → sum per type → GRU (1 step) → output, with "sequence length = 1" highlighted.
- **Speaker note:** this motivates both of our models: first attention over codes (next slide), then FM.

## Slide 4: First attempt: CodeAttention (Method)

- **Idea:** attention over the **codes inside the admission**, not over visits.
- **Visual:** the architecture diagram (from the archived Round 1 plan below):
  ```
  codes (dx + proc + drug) → embeddings → Transformer encoder (self-attention, no positional encoding)
    → attention pooling (weight per code) → linear → probability
  ```
- **Result:** a tie with the RNN, not a win.

  | Test, 3 seeds | Mortality AUPRC | Mortality AUROC |
  |---|---|---|
  | Baseline (RNN) | 0.414 ± 0.013 | 0.865 ± 0.008 |
  | CodeAttention | 0.401 ± 0.015 | 0.866 ± 0.007 |

  - Prolonged stay: AUROC 0.593 ± 0.003, AUPRC 0.280 ± 0.003, also below the RNN.
  - A revised version (drug codes kept first, weight decay 1e-4) still fell below the RNN on validation over 3 seeds, so we did not run it on test.
- **What it taught us** (CodeAttention ablation, test):
  - Removing self-attention dropped AUPRC 0.401 → 0.271, so **code interactions carry signal**.
  - Attention is quadratic in codes, and an admission can have up to 352. The model was slow and overfit.
- **Transition line:** "We kept the interactions and dropped the attention." This leads to FM.
- **Sources:** `docs/PROJECTPLAN.md` (design), `docs/UPDATEDPLAN.md` (fixes we tried), `docs/RESULTS_LOG.md` (Waves 2-3, Round 2 Steps A-B), `models/code_attention.py`.

## Slide 5: Our method: FM bag-of-codes (Method)

- **Visual:** architecture diagram:
  ```
  codes (dx + proc + drug) → embeddings (64-d, one table per type)
    ├─ per-type sums of embeddings                        (bag of codes, as in the baseline)
    ├─ C1: FM pairwise interactions 0.5·((Σe)² − Σe²)     (every pair of codes, linear cost)
    └─ C2: log(1 + #codes) per type                       (admission size)
  → concat → MLP (64, ReLU, dropout 0.3) → mortality / prolonged-stay probability
  ```
- **C1, the added component:** a learned, low-rank weight on every pair of co-occurring codes, across types. It acts like a co-occurrence graph without building a graph.
- **C2:** makes admission size explicit.
- **Regularized:** weight decay 1e-3 and dropout 0.3, chosen on validation only.
- **Small:** 0.73M parameters, against 1.72M for the RNN.
- **Speaker note:** the formula computes all pairs in O(n·d), and a unit test checks it against brute force.

## Slide 6: Experimental setup and overfitting (Results)

- **Protocol:**
  - fixed patient split (seed 42);
  - 10 epochs with Adam (lr 1e-3, batch 64);
  - best epoch chosen on validation AUROC;
  - test evaluated once, for seeds 42, 43 and 44.
- **Tuning on validation only:** weight decay was the decisive setting (val AUROC 0.859 → 0.885).
- **Visual:** `report/figures/loss_curves.png`:
  - the baseline's validation loss rises after epoch 3 (overfitting);
  - weight decay closes the gap for both the RNN and FM.
- **Fairness:** we also gave the RNN the same weight decay and report it as an extra row.

## Slide 7: Main results (Table 1) (Results)

- **Visual:** Table 1, plus `report/figures/main_results.png`:

  | Model | Mortality AUPRC | Mortality AUROC | Prolonged stay AUPRC | Prolonged stay AUROC |
  |---|---|---|---|---|
  | Baseline (RNN) | 0.414 ± 0.013 | 0.865 ± 0.008 | 0.289 ± 0.005 | 0.598 ± 0.007 |
  | **Our method (FM)** | **0.483 ± 0.012** | **0.876 ± 0.002** | **0.306 ± 0.002** | **0.618 ± 0.002** |
  | Δ (Method − Baseline) | **+0.069** | +0.011 | +0.018 | +0.019 |
  | RNN + weight decay | 0.445 ± 0.017 | 0.875 ± 0.003 | 0.299 ± 0.002 | 0.608 ± 0.003 |
  | Δ (Method − RNN + wd) | +0.039 | +0.001 | +0.008 | +0.009 |

- **Headline:** mortality AUPRC 0.414 → 0.483 (+17% relative). Every FM seed beats every RNN seed.
- **A fair baseline:** weight decay alone gives the RNN +0.031. FM still adds +0.039 AUPRC on every seed. On AUROC the two tie.
- **Prolonged stay:** weak signal for every model (AUROC about 0.6), but FM gains a small amount on every seed. This is an honest near-null result.

## Slide 8: Ablations and cost (Table 2) (Results)

- **Visual:** Table 2, plus `report/figures/ablation.png`:

  | Model variant | AUPRC | AUROC |
  |---|---|---|
  | FM (full) | 0.483 ± 0.012 | 0.876 ± 0.002 |
  | Full w/o C1 (pairwise interactions) | 0.464 ± 0.010 | 0.870 ± 0.002 |
  | Full w/o C2 (log counts) | 0.479 ± 0.008 | 0.877 ± 0.003 |

- **C1 carries signal:** removing it costs 0.019 AUPRC, on every seed.
- **C2 does not matter** once the model is regularized.
- **Where the +0.069 comes from:** regularization +0.031, bag-of-codes MLP +0.019, pairwise interactions +0.019.
- **Cost:**
  - FM trains in 82 s, against about 250 s for the RNN;
  - it has 2.4× fewer parameters;
  - inference is about 1.5× faster.
  - There is no accuracy-versus-efficiency trade-off: the better model is also cheaper.

## Slide 9: Insight: what drives predictions (Results, extra credit)

- **Insight (occlusion attribution):** drugs carry 78% of the model's evidence.
  - Top risk-raising codes in deaths: IV morphine, mechanical ventilation and intubation, the vasopressors norepinephrine and phenylephrine, septicemia. These are markers of critical illness and comfort care.
  - Risk-lowering codes: routine oral ward drugs (warfarin, metoprolol, potassium chloride), which signal a patient well enough to take oral medication.
  - Confident false positives are survivors who got the same critical-care drugs: the model is fooled by treatment intensity.
- **Robustness:** `report/figures/robustness.png`, one seed.
  - FM keeps the best AUPRC under every code-dropping test.
  - Dropping all drugs hurts every model most.
  - FM's AUROC degrades faster at 50% dropped.
- **Source:** `output/interpret/interpret.md`. Remind the audience that the data is synthetic, so this is not a clinical claim.

## Slide 10: Takeaways and limitations (Takeaways)

- **Takeaways:**
  - For single-admission data, model the **set of codes and their pairwise interactions**, not a sequence.
  - FM beats the course baseline on both tasks, with the headline gain on mortality AUPRC (+0.069). It is smaller and faster.
  - Always tune the baseline too: weight decay explains about half of the gain, and the interactions carry the rest.
  - Negative result: our first model, CodeAttention (self-attention over codes), tied the baseline. Its ablation showed that interactions matter, which led to FM.
- **Limitations:**
  - synthetic data;
  - one fixed split with 3 seeds;
  - only weight decay was tuned for the RNN;
  - prolonged stay is weakly predictable from codes.
- **Reproducible:** `python scripts/run_all.py` rebuilds every table from configs, logs and checkpoints.

---

## Preparation checklist

- [ ] Build the slides from this outline, in one consistent template, with the slide number and speaker name on each slide.
- [ ] Slide 3: a baseline diagram. Slide 4: a CodeAttention diagram. Slide 5: an FM architecture diagram. Reuse the ASCII layouts above.
- [ ] Drop in figures from `report/figures/`: `loss_curves`, `main_results`, `ablation` and `robustness`.
- [ ] Copy Tables 1 and 2 exactly from `output/tables.md`.
- [ ] Timed rehearsal with all four members. Aim for 9:30; slides 6 and 9 can shrink if the talk runs long.
- [ ] Prepare backup answers:
  - Why not RETAIN or a Transformer? The sequence has length 1. CodeAttention tied the RNN at higher cost, and RETAIN scored 0.826 val AUROC.
  - Is the gain just regularization? No: FM beats RNN + wd by +0.039 AUPRC on every seed.
  - Why is prolonged stay weak? The codes carry little length-of-stay signal in the synthetic data, and the course expects this.

---

# Archive: earlier plans (superseded, kept for reference)

`PROJECTPLAN.md` and `UPDATEDPLAN.md` are kept in `docs/` as the CodeAttention design record (slide 4). `ROADMAP.md` was removed on 2026-12-09 and remains in git history.

## Round 1 plan (CodeAttention) and Round 2 addendum

8–10 minutes, 7 slides, all four members present. Flow required by the course: Motivation → Method → Results → Takeaways.

Numbers below are the Wave 3 results (`RESULTS_LOG.md`). If the fixes in `UPDATEDPLAN.md` are run before the presentation, replace them with the new Table 1 and Table 2.

| Slide | Title | Section | Speaker | Time |
|---|---|---|---|---|
| 1 | Predicting outcomes from admission codes | Motivation | Member 1 | 1 min |
| 2 | Data and task | Motivation | Member 1 | 1.5 min |
| 3 | Why the baseline is limited | Method | Member 2 | 1 min |
| 4 | CodeAttention | Method | Member 2 | 1.5 min |
| 5 | Main results | Results | Member 3 | 1.5 min |
| 6 | What matters: ablations and robustness | Results | Member 3 / Member 4 | 1.5 min |
| 7 | Takeaways | Takeaways | Member 4 | 1 min |

---

### Slide 1: Predicting outcomes from admission codes

- **Question:** can the codes recorded during a hospital admission predict whether the patient dies in hospital, or stays longer than 7 days?
- **Why it matters:** early risk flags help triage and resource planning; codes are available for every admission.
- **Our goal:** beat the course's RNN baseline with a better deep learning model, backed by ablations over 3 seeds.

### Slide 2: Data and task

- PyHealth synthetic MIMIC-III: 45,006 admissions, each with diagnosis, procedure and drug codes.
- Two binary tasks:

  | Task | Positives |
  |---|---|
  | In-hospital mortality (primary) | 4.1% |
  | Prolonged stay (> 7 days) | 20.9% |

- Split 80/10/10 by patient (seed 42); tuning on validation only; test used once.
- Metrics: AUROC and AUPRC (AUPRC is the harder one at a 4% positive rate).
- **Visual:** small table of codes per admission (mean 42.6; drugs dominate at 29.2).

### Slide 3: Why the baseline is limited

- Every sample is **one visit**, so the RNN's recurrence runs over a sequence of length 1.
- In practice it adds up the code embeddings: a bag of codes with a linear head.
- It cannot weight codes differently per patient, or model interactions (a drug that changes what a diagnosis means).
- Visit-level models (RETAIN, PyHealth Transformer) have the same problem: attention over one visit does nothing.
- **Visual:** diagram of codes → sum → GRU over 1 step → output.

### Slide 4: CodeAttention

- Put attention over the **codes inside the admission**, not over visits.
- **Visual:** architecture diagram:
  ```
  codes (dx + proc + drug) → embeddings → Transformer encoder (self-attention)
    → attention pooling (weight per code) → linear → probability
  ```
- **Self-attention:** every code can look at every other code, across types.
- **Attention pooling:** a learned weight per code; doubles as interpretability.
- No positional encoding: an admission is a set of codes, not a sequence.
- Cost-conscious: 64-d embeddings, 1 layer, 2.3× fewer parameters than the RNN.

### Slide 5: Main results

- **Visual:** Table 1 (test, mean ± std over 3 seeds):

  | | Mortality AUROC | Mortality AUPRC | LOS AUROC | LOS AUPRC |
  |---|---|---|---|---|
  | RNN | 0.865 ± 0.008 | 0.414 ± 0.013 | 0.598 ± 0.007 | 0.289 ± 0.005 |
  | CodeAttention | 0.866 ± 0.007 | 0.401 ± 0.015 | 0.593 ± 0.003 | 0.280 ± 0.003 |
  | Δ | +0.001 | −0.013 | −0.006 | −0.008 |

- Mortality: a tie with the RNN, within one std.
- Prolonged stay: a null result for both models; codes carry little signal about length of stay.
- Cost: similar training time per run, about 2× slower inference.

### Slide 6: What matters: ablations and robustness

- **Visual:** Table 2 as a bar chart (mortality AUPRC):

  | Variant | AUROC | AUPRC |
  |---|---|---|
  | Full | 0.866 | 0.401 |
  | − self-attention | 0.837 | 0.271 |
  | − attention pooling | 0.857 | 0.388 |
  | + class weighting | 0.855 | 0.338 |

- **Insight 1:** code interactions matter: removing self-attention costs 0.13 AUPRC.
- **Insight 2:** drugs carry the signal: dropping all drug codes costs 0.13 AUROC; dropping diagnoses costs nothing.
- **Insight 3:** attention picks clinically plausible codes for deaths: severe sepsis, septic shock, acidosis, mechanical ventilation.
- **Visual:** `output/robustness/robustness.png`.

### Slide 7: Takeaways

- Attention over codes, not visits, is the right structure for single-admission data; the ablation proves interactions carry signal.
- Matching a strong bag-of-codes baseline is hard: our model ties it on mortality.
- What we learned and would fix next (`UPDATEDPLAN.md`): keep drug codes when truncating, give back admission size, regularise.
- Prolonged stay is not predictable from codes alone in this data.
- Limitations: synthetic data, one machine, untuned baseline.
- Reproducible: one command (`scripts/run_all.py`) rebuilds every table.

---

### Preparation checklist

- [ ] Build the slides from this outline; one consistent template.
- [ ] Architecture diagram (slide 4) and ablation bar chart (slide 6).
- [ ] Swap in new numbers if `UPDATEDPLAN.md` is run.
- [ ] Timed rehearsal with all four members; aim for 9 minutes.

---

### Updated plan: Round 2 results (2026-12-09)

This section replaces the numbers and the method in slides 4-7 above. Slides 1-3 are unchanged. Source: `RESULTS_LOG.md`, 2026-12-09 entry, test results, mean ± std over 3 seeds.

### Slide 4 (new): FM bag-of-codes

- The admission is a **set of codes**, so model it as one, with explicit code-pair interactions.
- **Visual:** architecture diagram:
  ```
  codes (dx + proc + drug) → embeddings
    ├─ per-type sums of embeddings
    ├─ log1p code counts per type
    └─ FM pairwise interaction 0.5·((Σe)² − Σe²) over all codes
  → concat → 2-layer MLP → probability
  ```
- The FM term captures every pair of codes (for example, a drug that changes what a diagnosis means) at linear cost.
- Regularisation (weight decay 1e-3, dropout 0.3) was tuned on validation only.
- 0.73M parameters: 2.4× fewer than the RNN.
- Speaker note: CodeAttention (Round 1) tied the RNN and failed our validation gate after the fixes, so we moved to FM. Mention it in one line as the negative result.

### Slide 5 (new): Main results

- **Visual:** Table 1:

  | | Mortality AUROC | Mortality AUPRC | LOS AUROC | LOS AUPRC |
  |---|---|---|---|---|
  | RNN (course baseline) | 0.865 ± 0.008 | 0.414 ± 0.013 | 0.598 ± 0.007 | 0.289 ± 0.005 |
  | RNN + weight decay | 0.875 ± 0.003 | 0.445 ± 0.017 | 0.608 ± 0.003 | 0.299 ± 0.002 |
  | **FM (ours)** | **0.876 ± 0.002** | **0.483 ± 0.012** | **0.618 ± 0.002** | **0.306 ± 0.002** |
  | Δ vs RNN | +0.011 | +0.069 | +0.019 | +0.018 |
  | Δ vs RNN + weight decay | +0.001 | +0.039 | +0.009 | +0.008 |

- **Headline:** FM beats the course baseline on every metric. Mortality AUPRC rises from 0.414 to 0.483 (+17% relative).
- **Fairness:** we gave the RNN the same weight decay. FM still wins on AUPRC and on LOS, and ties on mortality AUROC.
- **Cost:** about 3× faster training and smaller inference cost than the RNN.

### Slide 6 (new): What matters: ablations

- **Visual:** Table 2 as a bar chart (mortality AUPRC):

  | Variant | AUROC | AUPRC |
  |---|---|---|
  | FM (full) | 0.876 | 0.483 |
  | − pairwise interactions | 0.870 | 0.464 |
  | − log counts | 0.877 | 0.479 |

- **Insight 1:** code interactions matter. Removing the FM term costs 0.019 AUPRC.
- **Insight 2:** regularisation matters as much as architecture. Weight decay alone lifts the RNN by 0.03 AUPRC.
- **Insight 3:** admission size (log counts) adds nothing once the model is regularised.
- The robustness and attention-interpretation figures (`output/robustness/`, `output/interpret/`) are from CodeAttention v1. Either drop them, or re-run them for FM before using them.

### Slide 7 (new): Takeaways

- For single-admission data, treat the admission as a set of codes. Pairwise interactions plus strong regularisation beat the course RNN.
- A fair, tuned baseline shrinks the gap: always tune the baseline too.
- Prolonged stay remains hard (AUROC around 0.62). Codes alone carry little signal about length of stay.
- Negative result: self-attention over codes (CodeAttention) did not beat the baseline.
- Limitations: synthetic data, one machine, only weight decay tuned for the RNN.
- Reproducible: `scripts/run_all.py` rebuilds every table and resumes if interrupted.

### Updated checklist

- [ ] Replace slides 4-7 with the content above.
- [ ] New architecture diagram for FM (slide 4) and an ablation bar chart (slide 6).
- [ ] Decide whether to re-run robustness and interpretability for FM, or drop those visuals.
- [ ] Timed rehearsal with all four members; aim for 9 minutes.
