# Submission checklist

Checked against the course handout (`docs/Course Project - Health Prediction on Synthetic MIMIC-III.pdf`, slides 14-25) on 2026-12-09. Status: **done**, **todo** (the team must still act), or **risk** (done, but a grader may question it).

## Correctness & reproducibility (25 pts)

| Requirement | Where | Status |
|---|---|---|
| Official data, SHA-256 `--verify` | `baseline_synthetic_mimic3_rnn.py --verify` | done |
| CSVs not modified; `data/` git-ignored, no CSV committed | `.gitignore` | done |
| Reproduces the cohort: 49,993 patients, 52,769 admissions, 45,006 cohort, 1,858 / 9,423 positives, split 36,011 / 4,495 / 4,500 | checked and printed by every run; see any `output/*/stdout.txt` | done |
| Official cohort function and fixed split (seed 42); `set_seed` before the model | `baseline_synthetic_mimic3_rnn.py` | done |
| No forbidden inputs (`DEATHTIME`, `DISCHTIME`, `DISCHARGE_LOCATION`, `LOS`, `DOD`) | inputs are codes only; `DISCHTIME` is used only for the LOS label | done |
| Pinned environment | `requirements.txt` (`pyhealth==1.1.6`, `numpy<2`, `pandas<2`, `setuptools<81`), `environment.yml` | done |
| Seeds 42, 43, 44; logs; checkpoints | 24 runs; every `output/*_seed*/` folder has `log.txt` and a committed `best.ckpt` | done |
| One-command training for baseline and method, with configs | `scripts/run_all.py` (all), `run_all.py rnn`, `run_all.py fm fm_no_interactions fm_no_counts`; `configs/*.json` | done |
| Metric script | `scripts/aggregate.py` → `output/tables.md` | done |
| README | `README.md` | done |

## Method quality (25 pts)

| Requirement | Where | Status |
|---|---|---|
| Clear architecture description | report §4 (equations, components C1 and C2), slide 5 | done |
| Justified design choices | report §4 "Why these choices", tuning table §5 | done |
| "Pick one direction": attention, RETAIN, or graph over code co-occurrence | FM pairwise interactions are framed as a factorized code co-occurrence graph (report §1 and §4). CodeAttention (the attention direction) is reported as a negative result | **risk**: FM is not literally one of the three listed examples. The framing is honest and documented. Ask Chen Chen if unsure |
| Hyperparameters chosen on validation only | `--no-test` tuning, `docs/RESULTS_LOG.md` | done |

## Evidence & analysis (20 pts)

| Requirement | Where | Status |
|---|---|---|
| Table 1: baseline vs. method on both tasks, Δ row, AUPRC and AUROC, mean ± std over 3 seeds on test | `output/tables.md`, report "Required Table 1" (handout column order) | done |
| Headline Δ on mortality | +0.069 AUPRC, +0.011 AUROC | done |
| Table 2: ablation on mortality removing the added component | Full, w/o C1 (interactions), w/o C2 (counts); report "Required Table 2" | done |
| Each component defined in the method section | report §4, "Components" | done |
| Overfitting analysis | report §5 and Figure 1 (loss curves) | done |
| Training and inference cost discussion | report §8, cost table | done |

## Report (15 pts)

| Requirement | Where | Status |
|---|---|---|
| NeurIPS 2024 LaTeX template | `report/main.tex` uses `neurips_2024`. Upload it and `report/figures/` into the Overleaf template | **todo**: compile in Overleaf; not compiled locally |
| 6-10 pages | estimated 8-9 pages | **todo**: confirm after compiling |
| Structure: task/cohort, baseline, method, main table, ablations, (error analysis), (efficiency), limitations, data statement | report §2-§11 | done |
| Author names | `\author{...}` has placeholders | **todo**: fill in the four names |

## Presentation (15 pts)

| Requirement | Where | Status |
|---|---|---|
| Motivation → Method → Results → Takeaways, 8-10 min | `docs/PRESENTATIONPLAN.md`, 10 slides, about 9:30, including the first model (CodeAttention) on slide 4 | done (outline) |
| Key tables and at least one insight | slides 7-9 | done (outline) |
| Every member presents | speaker column | **todo**: assign real names, build the slides, rehearse |

## Extra credit (up to +10)

| Item | Where | Status |
|---|---|---|
| Robustness stress tests | `scripts/robustness.py` → `output/robustness/`, report §9 | done (seed 42 only) |
| Interpretability and error cases | `scripts/interpret.py` → `output/interpret/interpret.md`, report §9 | done |
