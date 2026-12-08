# Baseline RNN Architecture (old / course-provided)

This describes the model trained by `baseline_synthetic_mimic3_rnn.py --model rnn`, which produced the results in `output/`. The script does not define the network itself; it instantiates `pyhealth.models.RNN` (PyHealth 1.1.6) with default settings. The module printout below comes from `output/mortality_rnn/log.txt`.

```
RNN(
  (embeddings): ModuleDict(
    (conditions): Embedding(5623, 128, padding_idx=0)
    (procedures): Embedding(1726, 128, padding_idx=0)
    (drugs):      Embedding(3737, 128, padding_idx=0)
  )
  (rnn): ModuleDict(
    (conditions): RNNLayer(Dropout(p=0.5), GRU(128, 128, batch_first=True))
    (procedures): RNNLayer(Dropout(p=0.5), GRU(128, 128, batch_first=True))
    (drugs):      RNNLayer(Dropout(p=0.5), GRU(128, 128, batch_first=True))
  )
  (fc): Linear(in_features=384, out_features=1, bias=True)
)
```

## 1. Input: what one sample looks like

`_cohort_samples` builds one sample per hospital admission (only admissions that have at least one diagnosis, procedure and drug code):

| key          | source table     | content                                      |
|--------------|------------------|----------------------------------------------|
| `conditions` | DIAGNOSES_ICD    | `[[icd9_dx_1, icd9_dx_2, ...]]`              |
| `procedures` | PROCEDURES_ICD   | `[[icd9_proc_1, ...]]`                       |
| `drugs`      | PRESCRIPTIONS    | `[[ndc_1, ndc_2, ...]]`                      |
| `label`      | ADMISSIONS       | 0/1 (died in hospital, or stay > 7 days)     |

Each feature is a list of visits, where each visit is a list of codes. Here the outer list always holds exactly one visit: the current admission. No numeric features (age, labs, vitals, times) are used, only sets of medical codes.

PyHealth builds a tokenizer per feature from the dataset, so vocabularies are 5,623 diagnosis codes, 1,726 procedure codes and 3,737 drug codes (each including the `<pad>` and `<unk>` special tokens).

## 2. Forward pass, layer by layer

For each of the three feature streams independently (`B` = batch size, `V` = visits = 1, `C` = codes per visit, padded):

1. **Tokenize + pad**: codes -> integer ids, shape `[B, V, C]`.
2. **Embedding** (`nn.Embedding(vocab, 128, padding_idx=0)`): `[B, V, C, 128]`.
3. **Sum-pool over codes**: `x = sum(embeddings, dim=2)` -> `[B, V, 128]`. Each visit becomes one 128-d vector, the sum of its code embeddings. This is a bag-of-codes: order and duplicates within the admission are not modelled beyond the sum.
4. **Mask**: a visit is valid if its pooled vector is non-zero; used to find each patient's last real visit.
5. **RNNLayer**: dropout (p=0.5) on the input, then a 1-layer, unidirectional GRU with hidden size 128, run over the visit axis with packed sequences. The output is the hidden state at the last valid visit -> `[B, 128]`.

Then across streams:

6. **Concatenate** the three patient vectors -> `[B, 384]`.
7. **Linear head** `fc: 384 -> 1` -> a logit.
8. **Loss / output**: `mode="binary"` gives `BCEWithLogitsLoss` for training and `sigmoid(logit)` as the predicted probability.

```
conditions -> Embed(5623,128) -> sum codes -> Dropout -> GRU(128) --\
procedures -> Embed(1726,128) -> sum codes -> Dropout -> GRU(128) ---+-> concat(384) -> Linear(1) -> sigmoid
drugs      -> Embed(3737,128) -> sum codes -> Dropout -> GRU(128) --/
```

## 3. How many layers

Counting trainable layers along any one path from input to output:

- 1 embedding layer (per stream)
- 1 GRU layer (per stream; `num_layers=1`, not stacked, not bidirectional)
- 1 fully connected output layer (shared)

So it is a shallow, 3-layer-deep model, built as 3 parallel branches (one per code type) that merge at the final linear layer. Dropout is the only regularisation; there is no batch/layer norm and no weight decay.

Parameter count (computed from the shapes above):

| part        | parameters | share |
|-------------|-----------:|------:|
| embeddings  | 1,419,008  | 82.7% |
| 3 x GRU     |   297,216  | 17.3% |
| fc          |       385  |  ~0%  |
| **total**   | **1,716,609** |    |

Almost all capacity is in the code embeddings, not in the recurrent part.

## 4. Training setup

From the log and script:

- Optimizer Adam, lr 1e-3, no weight decay, no gradient clipping
- Batch size 64, 10 epochs, CPU
- Validation every epoch; the checkpoint with the best **validation AUROC** is reloaded before testing (early-stopping by model selection, training still runs all 10 epochs)
- Split 80/10/10 **by patient** with a fixed split seed (42), so no patient appears in both train and test
- `--seed` (42, 43, 44) changes only weight init and batch order
- Loss is plain unweighted BCE despite class imbalance (mortality 4.1% positive, LOS 20.9%)

## 5. The key quirk: the "RNN" only sees one time step

Because every sample wraps the current admission as a single visit (`"conditions": [conditions]`), the sequence length is always 1. The GRU therefore never recurs. With initial hidden state `h0 = 0`, one GRU step reduces to:

```
z = sigmoid(W_z x + b_z)
n = tanh(W_n x + b_n + r * b_hn)      (the W_hn h0 term is zero)
h = (1 - z) * n
```

That is a gated, tanh-activated feed-forward layer. In practice the model is:

> sum of code embeddings -> one gated nonlinear layer -> concat -> logistic regression

i.e. a small bag-of-codes MLP. The word "RNN" describes the PyHealth class, not what the network actually exploits here. RETAIN and Transformer (also selectable via `--model`) suffer the same limitation for the same reason: there is no visit history to attend over.

## 6. Why it was probably built like this

- **It is a reference baseline, not a tuned model.** The script header calls it the course baseline. Using an off-the-shelf PyHealth model with defaults gives every team the same, reproducible starting point to beat.
- **PyHealth's standard input format is nested visits.** `RNN`, `RETAIN` and `Transformer` all expect `[[codes per visit], ...]`. Wrapping the single admission as one visit makes the same data feed all three models (the `MODELS` dict) with no extra code.
- **One sample per admission keeps both tasks on an identical cohort.** Mortality and LOS share `_cohort_samples`, the same 45,006 admissions and the same 36,011 / 4,495 / 4,500 split, so results are comparable across tasks and teams. The checksums and `EXPECTED` counts enforce that.
- **Separate branches per code type** is PyHealth's default design: each vocabulary gets its own embedding space and encoder, and late fusion by concatenation is the simplest way to combine them.
- **Sum pooling** handles variable numbers of codes per admission cheaply and is order-invariant, which suits code sets that have no meaningful order.
- **Defaults (128-d, 1 layer, dropout 0.5, Adam 1e-3)** are PyHealth's out-of-the-box values; none were tuned for this dataset.
- **Patient-level split** avoids leakage between admissions of the same patient.

## 7. Results it produced

Test set, 3 seeds (`output/result_*_rnn_seed*.json`):

| task      | seed 42 | seed 43 | seed 44 | mean AUROC | mean AUPRC |
|-----------|--------:|--------:|--------:|-----------:|-----------:|
| mortality | 0.8595 / 0.3751 | 0.8642 / 0.4113 | 0.8624 / 0.4014 | 0.862 | 0.396 |
| LOS > 7d  | 0.5912 / 0.2854 | 0.6082 / 0.2955 | 0.5965 / 0.2868 | 0.599 | 0.289 |

(cells are AUROC / AUPRC; AUPRC baseline = positive rate, 0.041 for mortality and 0.209 for LOS)

## 8. Weaknesses worth knowing before replacing it

- **No temporal modelling** (section 5): prior admissions of the same patient are ignored entirely.
- **Overfits fast.** In the mortality log, validation AUROC peaks at epoch 2 (0.870) while training loss keeps falling and validation loss rises from epoch 3 on. Best-checkpoint reload hides this, but the last 7 epochs are wasted.
- **LOS is barely above chance (~0.60 AUROC).** Codes alone carry little signal about stay length; there are no timing, demographic or lab features.
- **Imbalance is not handled** (no class weights or sampling), which mainly hurts AUPRC for mortality.
- **Possible label leakage in the inputs.** Diagnosis and procedure ICD codes are assigned at or after discharge, so they partly describe what happened during the stay (including events near death) rather than what was known at admission. This inflates mortality performance relative to a real early-prediction setting.
- **Embeddings dominate the parameters** (83%), so most learning is code-level memorisation rather than interaction modelling.
