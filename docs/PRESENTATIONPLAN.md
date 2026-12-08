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
