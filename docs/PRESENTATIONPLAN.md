# Presentation Plan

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

## Slide 1: Predicting outcomes from admission codes

- **Question:** can the codes recorded during a hospital admission predict whether the patient dies in hospital, or stays longer than 7 days?
- **Why it matters:** early risk flags help triage and resource planning; codes are available for every admission.
- **Our goal:** beat the course's RNN baseline with a better deep learning model, backed by ablations over 3 seeds.

## Slide 2: Data and task

- PyHealth synthetic MIMIC-III: 45,006 admissions, each with diagnosis, procedure and drug codes.
- Two binary tasks:

  | Task | Positives |
  |---|---|
  | In-hospital mortality (primary) | 4.1% |
  | Prolonged stay (> 7 days) | 20.9% |

- Split 80/10/10 by patient (seed 42); tuning on validation only; test used once.
- Metrics: AUROC and AUPRC (AUPRC is the harder one at a 4% positive rate).
- **Visual:** small table of codes per admission (mean 42.6; drugs dominate at 29.2).

## Slide 3: Why the baseline is limited

- Every sample is **one visit**, so the RNN's recurrence runs over a sequence of length 1.
- In practice it adds up the code embeddings: a bag of codes with a linear head.
- It cannot weight codes differently per patient, or model interactions (a drug that changes what a diagnosis means).
- Visit-level models (RETAIN, PyHealth Transformer) have the same problem: attention over one visit does nothing.
- **Visual:** diagram of codes → sum → GRU over 1 step → output.

## Slide 4: CodeAttention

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

## Slide 5: Main results

- **Visual:** Table 1 (test, mean ± std over 3 seeds):

  | | Mortality AUROC | Mortality AUPRC | LOS AUROC | LOS AUPRC |
  |---|---|---|---|---|
  | RNN | 0.865 ± 0.008 | 0.414 ± 0.013 | 0.598 ± 0.007 | 0.289 ± 0.005 |
  | CodeAttention | 0.866 ± 0.007 | 0.401 ± 0.015 | 0.593 ± 0.003 | 0.280 ± 0.003 |
  | Δ | +0.001 | −0.013 | −0.006 | −0.008 |

- Mortality: a tie with the RNN, within one std.
- Prolonged stay: a null result for both models; codes carry little signal about length of stay.
- Cost: similar training time per run, about 2× slower inference.

## Slide 6: What matters: ablations and robustness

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

## Slide 7: Takeaways

- Attention over codes, not visits, is the right structure for single-admission data; the ablation proves interactions carry signal.
- Matching a strong bag-of-codes baseline is hard: our model ties it on mortality.
- What we learned and would fix next (`UPDATEDPLAN.md`): keep drug codes when truncating, give back admission size, regularise.
- Prolonged stay is not predictable from codes alone in this data.
- Limitations: synthetic data, one machine, untuned baseline.
- Reproducible: one command (`scripts/run_all.py`) rebuilds every table.

---

## Preparation checklist

- [ ] Build the slides from this outline; one consistent template.
- [ ] Architecture diagram (slide 4) and ablation bar chart (slide 6).
- [ ] Swap in new numbers if `UPDATEDPLAN.md` is run.
- [ ] Timed rehearsal with all four members; aim for 9 minutes.

---

## Updated plan: Round 2 results (2026-12-09)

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
