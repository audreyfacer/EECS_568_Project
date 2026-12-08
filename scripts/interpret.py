import argparse
import json
import os
import sys
from collections import defaultdict

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from baseline_synthetic_mimic3_rnn import MODELS, SPLIT_SEED, TASKS
from pyhealth.datasets import MIMIC3Dataset, get_dataloader, split_by_patient
from pyhealth.utils import set_seed

KEYS = ["conditions", "procedures", "drugs"]
MAX_CODES = 512
MIN_COUNT = 20
TOP = 15


def batch_tokens(batch, cap):
    rows = [[(k, c) for k in KEYS for c in batch[k][i][0][:MAX_CODES]] for i in range(len(batch[KEYS[0]]))]
    rows = [r[:cap] if cap else r for r in rows]
    width = max(len(r) for r in rows)
    return [r + [None] * (width - len(r)) for r in rows]


def table(rows):
    lines = ["| rank | type | code | mean attention | samples |", "|---|---|---|---|---|"]
    lines += [f"| {i} | {t} | {c} | {m:.4f} | {n} |" for i, ((t, c), m, n) in enumerate(rows, 1)]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="./data/synthetic_mimic3")
    ap.add_argument("--ckpt_dir", default="./output")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default="configs/codeattn.json")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--out", default="./output/interpret")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    model_kwargs = dict(cfg.get("model_kwargs", {}))
    batch_size = cfg.get("batch_size", 64)
    assert cfg["model"] == "codeattn", "interpret.py needs a codeattn config"

    set_seed(args.seed)
    base = MIMIC3Dataset(
        root=args.root,
        tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"],
        dev=args.dev,
        refresh_cache=False,
    )
    sample_dataset = base.set_task(TASKS["mortality"])
    train_ds, _, test_ds = split_by_patient(sample_dataset, [0.8, 0.1, 0.1], seed=SPLIT_SEED)
    test_dl = get_dataloader(test_ds, batch_size=batch_size, shuffle=False)
    if model_kwargs.get("use_class_weight"):
        n_train_pos = sum(s["label"] for s in train_ds)
        model_kwargs["pos_weight"] = float((len(train_ds) - n_train_pos) / n_train_pos)
    set_seed(args.seed)
    model = MODELS[cfg["model"]](dataset=sample_dataset, feature_keys=KEYS, label_key="label", mode="binary", **model_kwargs)
    model.load_state_dict(torch.load(os.path.join(args.ckpt_dir, f"mortality_{cfg['name']}_seed{args.seed}", "best.ckpt"), map_location="cpu"))
    model.eval()

    samples = []
    with torch.no_grad():
        for batch in test_dl:
            out = model(**batch)
            attn = out["attn"].cpu()
            prob = out["y_prob"].cpu().flatten()
            label = out["y_true"].cpu().flatten()
            toks = batch_tokens(batch, model.max_codes)
            assert attn.shape[1] == len(toks[0])
            assert torch.allclose(attn.sum(1), torch.ones(len(toks)), atol=1e-4)
            for i, row in enumerate(toks):
                w = defaultdict(float)
                for pos, tok in enumerate(row):
                    if tok is None:
                        assert attn[i, pos] == 0
                    else:
                        w[tok] += float(attn[i, pos])
                samples.append((int(label[i]), float(prob[i]), dict(w)))

    md = [f"# Attention interpretation: mortality, {cfg['name']}, seed {args.seed}", "",
          f"Test split: {len(samples)} admissions, {sum(s[0] for s in samples)} deaths. "
          f"Mean attention is the attention mass a code receives in an admission, averaged over the admissions of the group that contain it; "
          f"only codes in at least {MIN_COUNT} admissions of the group are listed.", ""]
    for name, grp in (("True deaths", 1), ("True survivors", 0)):
        acc = defaultdict(list)
        for lab, _, w in samples:
            if lab == grp:
                for tok, v in w.items():
                    acc[tok].append(v)
        rows = sorted(((t, sum(v) / len(v), len(v)) for t, v in acc.items() if len(v) >= MIN_COUNT), key=lambda r: -r[1])[:TOP]
        md += [f"## {name}: top {TOP} codes by mean attention", ""] + table(rows) + [""]
    cases = [("False positive", s) for s in sorted((s for s in samples if s[0] == 0), key=lambda s: -s[1])[:3]]
    cases += [("False negative", s) for s in sorted((s for s in samples if s[0] == 1), key=lambda s: s[1])[:3]]
    md += ["## Confident errors", ""]
    for name, (lab, prob, w) in cases:
        top = sorted(w.items(), key=lambda kv: -kv[1])[:5]
        md.append(f"- {name}: true label {lab}, predicted probability {prob:.4f}, {len(w)} codes. Top attended: "
                  + ", ".join(f"{t}:{c} ({v:.3f})" for (t, c), v in top))
    text = "\n".join(md) + "\n"
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "interpret.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
