# Project Requirements: Health Prediction on Synthetic MIMIC-III

EECS 568, Fall 2026. Team of 4. Project support: Chen Chen (chenchen@ku.edu)

## 1. Objective

Build and evaluate deep learning models that predict two binary outcomes for each hospital admission in PyHealth's synthetic MIMIC-III. Start from the provided RNN baseline, then improve on it with a more advanced deep learning method. Back the improvement with a reproducible pipeline, ablations and an honest analysis.

| | Task 1: In-hospital mortality (**primary**) | Task 2: Prolonged stay |
|---|---|---|
| Label | `HOSPITAL_EXPIRE_FLAG` | `DISCHTIME − ADMITTIME > 7 days` |
| Positives | 1,858 (4.13%) | 9,423 (20.94%) |
| Baseline AUROC (reference) | 0.86 | 0.59 |

- **Input:** the admission's diagnosis codes (ICD-9), procedure codes (ICD-9) and drug codes (ATC) only.
- **Output:** probability of each outcome. Use one shared backbone with two heads, or two separate models.
- **Headline result:** improvement (Δ) over the baseline on mortality. An honest null result on prolonged stay, with analysis, earns full credit.

## 2. Fixed rules (same for every team)

### 2.1 Data
- Use the official `synthetic_mimic3_eecs568.zip` from Canvas (38 MB, six tables). The public mirror is not the official copy.
- Unzip it into `data/`, which must be outside git or in `.gitignore`. Never commit the CSV files.
- Check it with `python baseline_synthetic_mimic3_rnn.py --verify` (SHA-256 checksums).
- **Never modify, filter or re-save the CSVs.** Do all preprocessing in code.

### 2.2 Cohort and split
- Use the official cohort function: one sample per admission that has all three code types.
- The pipeline must reproduce these numbers:

  | Quantity | Value |
  |---|---|
  | Patients | 49,993 |
  | Hospital admissions | 52,769 |
  | Task cohort | 45,006 |
  | Mortality positives | 1,858 (4.13%) |
  | Prolonged-stay positives | 9,423 (20.94%) |
  | Train / val / test (split by patient, seed 42) | 36,011 / 4,495 / 4,500 |

- Split 80/10/10 by patient with `split_by_patient(..., seed=42)`, for every run.

### 2.3 No leakage
- Forbidden inputs: `DEATHTIME`, `DISCHTIME`, `DISCHARGE_LOCATION`, `LOS`, `DOD`, or any other field that encodes the outcome or the end of the stay.
- Choose hyperparameters on the validation split. Use the test split only for final reporting.

### 2.4 Evaluation
- Metrics: AUROC and AUPRC on the test split.
- Seeds: run 42, 43 and 44, and report mean ± std. Call `set_seed(seed)` before building the model.

### 2.5 Environment
- Python 3.11, `pyhealth==1.1.6` (not 2.x), `torch>=2.2`, `numpy<2`, `pandas<2`, `setuptools<81`. These are pinned in `requirements.txt` and `environment.yml`.

## 3. Deliverables

### 3.1 Baseline (status: runs done)
- 3.1.1 RNN baseline on mortality for seeds 42, 43 and 44.
- 3.1.2 RNN baseline on prolonged stay for seeds 42, 43 and 44.
- 3.1.3 Results match the reference (mortality AUROC about 0.86, prolonged stay about 0.59).

### 3.2 Advanced method
- 3.2.1 One advanced direction, for example:
  - an attention or Transformer encoder (BEHRT-style);
  - reverse-time attention (RETAIN);
  - a graph or hypergraph model over code co-occurrence.
- 3.2.2 **A clear description of the architecture:** inputs, layers, pooling, heads and loss.
- 3.2.3 **Justified design choices:** why this component should help on this data.
- 3.2.4 Results on **both** tasks, 3 seeds each.
- 3.2.5 **Ablations:** at least one on mortality that removes the added component. Each component must be defined in the method section. An ablation on prolonged stay is optional.
- 3.2.6 **Cost discussion:** training and inference time, parameter count and memory, weighed against the accuracy gained.

### 3.3 Code (reproducible)
- 3.3.1 One command trains the baseline and one trains the method.
- 3.3.2 Hyperparameters live in config files (`configs/`), not in code.
- 3.3.3 Runs for seeds 42, 43 and 44, with logs and checkpoints saved.
- 3.3.4 A metric/aggregation script that produces mean ± std and Δ tables.
- 3.3.5 A `--verify` data check, with `data/` in `.gitignore`.
- 3.3.6 A pinned environment (`requirements.txt`, `environment.yml`).
- 3.3.7 A README covering setup, data, verify, how to reproduce each table, and the output layout.

### 3.4 Report (6–10 pages, NeurIPS 2024 LaTeX template on Overleaf)
- 3.4.1 Task definition and cohort construction, including dataset statistics.
- 3.4.2 Baseline description and results.
- 3.4.3 Your method and design choices.
- 3.4.4 **Table 1 (required):** baseline vs. method on both tasks (AUPRC and AUROC for each), plus a Δ row. Every cell is mean ± std over the 3 seeds on the test split.
- 3.4.5 **Table 2 (required):** mortality ablations (Full; Full without component 1; Full without component 2), AUPRC and AUROC, mean ± std.
- 3.4.6 Optional: error analysis and case studies.
- 3.4.7 Optional: efficiency (time, memory, hardware).
- 3.4.8 Limitations.
- 3.4.9 Data statement: synthetic data, no real patient data used.

### 3.5 Presentation (8–10 minutes)
- 3.5.1 Flow: Motivation → Method → Results → Takeaways.
- 3.5.2 Show the key tables and at least one insight.
- 3.5.3 Every team member presents.

### 3.6 Extra credit (up to +10)
- 3.6.1 Robustness to missing or sparse data: stress tests such as dropping codes at test time.
- 3.6.2 Interpretability: attention or feature attribution, error case studies, auditing.

## 4. Grading (110 points)

| Component | Points | What is checked |
|---|---|---|
| Correctness & Reproducibility | 25 | Official data and cohort reproduced; no leakage; pinned environment; 3 seeds; logs and checkpoints |
| Method Quality | 25 | Technical soundness; justified design choices |
| Evidence & Analysis | 20 | Table 1 with Δ for both tasks, mean ± std; at least one meaningful mortality ablation |
| Report Clarity | 15 | Clear writing; readable tables and figures; claims backed by evidence |
| Presentation | 15 | Motivation → method → results → takeaways in 8–10 minutes |
| Extra Credit | +10 | Robustness stress tests; interpretability |

## 5. Known constraints and risks
- **Each sample is a single visit.** The cohort function wraps each admission's codes as one visit, so models built for visit sequences (RETAIN's α, PyHealth's Transformer) have a sequence of length 1. The useful structure is among the codes *within* the admission.
- **Class imbalance:** mortality positives are 4%, so AUPRC is the harder, more telling metric.
- **Prolonged stay is only weakly predictable from codes** in the synthetic data. A null result is acceptable but must be analysed.
- **`.gitignore` excludes `*.ckpt`,** yet checkpoints are a graded deliverable. Force-add them or document how to regenerate them.
