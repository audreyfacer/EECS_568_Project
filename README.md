# Health prediction on synthetic MIMIC-III

EECS 568 course project. We predict in-hospital mortality (primary task) and prolonged stay (> 7 days) for each admission in PyHealth's synthetic MIMIC-III. The input is the admission's diagnosis, procedure and drug codes. We compare the course RNN baseline with our method, **FM**, a factorization-machine bag-of-codes model (`models/fm_codes.py`). FM models every pairwise interaction between the codes of an admission, adds log code counts, and classifies with a small MLP.

Data statement: the data is synthetic (PyHealth's synthetic MIMIC-III). No real patient data is used.

## Setup

Python 3.11, from the repository root.

```
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Or with conda: `conda env create -f environment.yml && conda activate eecs568`. The environment pins `pyhealth==1.1.6`, `numpy<2`, `pandas<2` and `setuptools<81`.

## Data

Unzip the official `synthetic_mimic3_eecs568.zip` from Canvas into `data/synthetic_mimic3/`, so the six CSVs sit directly in that folder. `data/` is git-ignored. Never commit or modify the CSVs.

```
python baseline_synthetic_mimic3_rnn.py --verify
```

This checks the SHA-256 of every file and exits. Every training run also checks the cohort: 45,006 admissions, 1,858 mortality and 9,423 prolonged-stay positives, and the split 36,011 / 4,495 / 4,500. A run prints a WARNING if any of these differ.

## Reproduce everything (one command)

```
python scripts/run_all.py
```

This runs all 24 trainings: seeds 42, 43 and 44 for each of the following.

| Config | Model | Tasks |
|---|---|---|
| `rnn` | course RNN baseline | mortality, prolonged stay |
| `rnn_wd` | RNN with weight decay 1e-3 (tuned-baseline check) | mortality, prolonged stay |
| `fm` | our method | mortality, prolonged stay |
| `fm_no_interactions` | ablation: FM without the pairwise interaction term | mortality |
| `fm_no_counts` | ablation: FM without the log code counts | mortality |

`run_all.py` then writes `output/tables.md`, which holds three tables, each as Markdown and LaTeX:
- Table 1: baseline against method, both tasks, with Δ rows;
- Table 2: mortality ablations;
- a cost table.

Runs that already have a result file are skipped, so an interrupted job resumes where it stopped. `--dry-run` prints the commands without running them.

Baseline only, or method only:

```
python scripts/run_all.py rnn
python scripts/run_all.py fm fm_no_interactions fm_no_counts
```

One run:

```
python baseline_synthetic_mimic3_rnn.py --config configs/fm.json --task mortality --seed 42
```

`--task` is `mortality` or `los` (prolonged stay). Other flags:
- `--no-test` skips the test evaluation; it was used for all tuning.
- `--dev` loads a small subset, for debugging.
- `--output DIR` changes the output folder (default `./output`).

Rebuild only the tables and figures from existing results:

```
python scripts/aggregate.py > output/tables.md
python scripts/figures.py          # -> report/figures/main_results, ablation, loss_curves (.pdf and .png)
```

## Configs

Hyperparameters live in `configs/*.json`, not in code. Keys:
- `name`, `model` (`rnn` or `fm`), `epochs`, `batch_size`, `lr`, `weight_decay`;
- `model_kwargs`. For `fm` these are `embedding_dim`, `hidden_dim`, `dropout`, `use_interactions` and `use_counts`.

The final FM config: embedding 64, hidden 64, dropout 0.3, lr 1e-3, weight decay 1e-3, batch 64, 10 epochs. The best epoch is chosen on validation AUROC (the course baseline's protocol).

## Extra credit

Both scripts use the seed-42 mortality checkpoints.

```
python scripts/robustness.py   # drops codes at test time for RNN, RNN+wd, FM -> output/robustness/robustness.csv, robustness.png
python scripts/interpret.py    # occlusion attribution per code for FM         -> output/interpret/interpret.md
```

## Output layout

- `output/result_<task>_<name>_seed<N>.json`: test and validation metrics, parameter count, training and inference time, and the CPU of one run.
- `output/<task>_<name>_seed<N>/`:
  - `best.ckpt`, the checkpoint that was evaluated on test (committed);
  - `last.ckpt` (git-ignored);
  - `log.txt`, the training log with per-epoch train and validation loss and metrics;
  - `stdout.txt`.
- `output/tables.md`: Tables 1 and 2 and the cost table.
- `report/`: the report source (`main.tex`) and figures.
- `docs/RESULTS_LOG.md`: a dated log of every experiment and decision, including tuning on validation.
- `docs/PRESENTATIONPLAN.md`: the presentation outline.

The `rnn` logs hold two consecutive runs, from 2026-12-07 and 2026-12-08. The last 10 epochs belong to the reported run.

## Rules followed

- Hyperparameters were tuned on the validation split only, with `--no-test`. The test split is used only by the final runs.
- The patient split is fixed (seed 42). The run seed changes only model initialization and training.
- The inputs are diagnosis, procedure and drug codes only. No forbidden field (`DEATHTIME`, `DISCHTIME`, `DISCHARGE_LOCATION`, `LOS`, `DOD`) is used as an input. `DISCHTIME` is used only to build the prolonged-stay label.

## History

We first built CodeAttention (`models/code_attention.py`, `configs/codeattn*.json`), a Transformer encoder over the codes of an admission. It tied the RNN on mortality AUROC and lost on AUPRC. A revised version failed our validation check against the RNN, so we replaced it with FM. Both rounds are documented in `docs/RESULTS_LOG.md`. The CodeAttention code is kept for reference and is not part of `run_all.py`.
