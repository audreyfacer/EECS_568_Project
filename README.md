# Health prediction on synthetic MIMIC-III

Mortality and length-of-stay (LOS) prediction on the course's synthetic MIMIC-III data with PyHealth. A baseline RNN is compared with CodeAttention, a code-level attention model (`models/code_attention.py`), and FM, a factorization-machine bag-of-codes model (`models/fm_codes.py`).

Data statement: the data is synthetic. No real patient data is used.

## Setup

Python 3.11, from the repository root.

```
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Or with conda: `conda env create -f environment.yml && conda activate eecs568`.

## Data

Unzip the official dataset from Canvas into `data/synthetic_mimic3/` so the six CSVs sit directly in that folder. `data/` is git-ignored. Never commit or modify the CSVs.

```
python baseline_synthetic_mimic3_rnn.py --verify
```

This checks the SHA-256 of every file and exits.

## Train one model

```
python baseline_synthetic_mimic3_rnn.py --config configs/rnn.json --task mortality --seed 42
python baseline_synthetic_mimic3_rnn.py --config configs/codeattn.json --task mortality --seed 42
python baseline_synthetic_mimic3_rnn.py --config configs/fm.json --task mortality --seed 42
```

`--task` is `mortality` or `los`. Add `--dev` for a small subset (debugging), `--no-test` to skip the test evaluation, `--output DIR` to change the output folder (default `./output`).

Config keys (a config overrides the matching flags): `name`, `model` (`rnn`, `codeattn` or `fm`), `epochs`, `batch_size`, `lr`, `weight_decay` (default 0), `model_kwargs`. For `codeattn`, `model_kwargs` takes `embedding_dim`, `num_layers`, `num_heads`, `dropout`, `use_self_attn`, `use_attn_pool`, `use_class_weight`, `max_codes`, `use_counts`, `code_dropout`. For `fm`, `model_kwargs` takes `embedding_dim`, `hidden_dim`, `dropout`, `use_interactions`, `use_counts`; its ablations are `fm_no_interactions` and `fm_no_counts`. The `codeattn_*` configs are kept but no longer run.

## Reproduce the tables

```
python scripts/run_all.py
```

Runs all 30 trainings (seeds 42, 43, 44), then writes the tables to `output/tables.md`: Table 1 (RNN, RNN with weight decay, CodeAttention and FM on both tasks), Table 2 (FM mortality ablations) and the cost table, each as Markdown and LaTeX. `--dry-run` prints the 30 commands without running them.

To rebuild the tables from existing results only: `python scripts/aggregate.py` (prints to stdout).

## Extra credit

Both scripts need the `run_all.py` checkpoints (`output/mortality_<name>_seed42/best.ckpt`).

```
python scripts/robustness.py    # drops codes at test time -> output/robustness/robustness.csv, robustness.png
python scripts/interpret.py     # attention per code      -> output/interpret/interpret.md
```

## Output layout

- `output/result_<task>_<name>_seed<N>.json`: metrics and cost of one run.
- `output/<task>_<name>_seed<N>/`: `best.ckpt` (committed), `last.ckpt` (git-ignored), `log.txt`, and `stdout.txt` (written by `run_all.py`).
- `output/tables.md`: the tables. Result numbers live there and in `docs/RESULTS_LOG.md`, not in this file.

## Method

CodeAttention embeds each admission's diagnosis, procedure and drug codes with one table per code type, runs a Transformer encoder over the codes, pools them with learned attention and classifies with a plain BCE loss. FM sums each code type's embeddings, adds the pairwise interaction term 0.5 * ((sum e)^2 - sum e^2) over all codes and the log code counts, and classifies with a 2-layer MLP; its ablations drop the interaction term or the counts. The CodeAttention ablations (switching off self-attention, attention pooling or counts) are no longer run. The method follows `docs/UPDATEDPLAN.md`. Deviations from the plan are in `docs/RESULTS_LOG.md`: no type embedding, a cap on codes per admission (`max_codes`, drugs kept first, diagnoses dropped first), and no dropout inside the encoder.

## Rules

Hyperparameter tuning uses `--no-test`, so the test split is touched only by final runs. The patient split is fixed (seed 42); the run seed changes only model initialization and training.
