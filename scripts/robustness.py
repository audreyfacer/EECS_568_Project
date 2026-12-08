import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyhealth.datasets import MIMIC3Dataset, get_dataloader, split_by_patient
from pyhealth.trainer import Trainer
from pyhealth.utils import set_seed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from baseline_synthetic_mimic3_rnn import MODELS, SPLIT_SEED, TASKS

TYPES = ["conditions", "procedures", "drugs"]
RATES = [0.1, 0.3, 0.5]


def perturb(samples, rng, rate=0.0, drop_type=None):
    out = []
    for s in samples:
        s = dict(s)
        for t in TYPES:
            codes = list(s[t][0])
            if t == drop_type:
                codes = ["<unk>"]
            elif rate > 0:
                keep = max(1, len(codes) - int(round(rate * len(codes))))
                codes = [codes[i] for i in sorted(rng.choice(len(codes), keep, replace=False))]
            s[t] = [codes]
        out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="./data/synthetic_mimic3")
    ap.add_argument("--configs", nargs="+", default=["configs/rnn.json", "configs/codeattn.json", "configs/fm.json"])
    ap.add_argument("--ckpt_dir", default="./output")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--out", default="./output/robustness")
    args = ap.parse_args()

    base = MIMIC3Dataset(root=args.root, tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"], dev=args.dev, refresh_cache=False)
    sample_dataset = base.set_task(TASKS["mortality"])
    train_ds, _, test_ds = split_by_patient(sample_dataset, [0.8, 0.1, 0.1], seed=SPLIT_SEED)
    test_samples = [test_ds[i] for i in range(len(test_ds))]
    print(f"[split] train={len(train_ds)} test={len(test_ds)}")

    scenarios = [("none", {})] + [(f"drop_{int(r * 100)}%", {"rate": r}) for r in RATES] + [(f"drop_all_{t}", {"drop_type": t}) for t in TYPES]
    rows = []
    for path in args.configs:
        cfg = json.load(open(path))
        name = cfg["name"]
        kwargs = dict(cfg.get("model_kwargs", {}))
        if kwargs.get("use_class_weight"):
            n_pos = sum(s["label"] for s in train_ds)
            kwargs["pos_weight"] = float((len(train_ds) - n_pos) / n_pos)
        set_seed(args.seed)
        model = MODELS[cfg["model"]](dataset=sample_dataset, feature_keys=TYPES, label_key="label", mode="binary", **kwargs)
        trainer = Trainer(model=model, metrics=["roc_auc", "pr_auc"], enable_logging=False)
        trainer.load_ckpt(os.path.join(args.ckpt_dir, f"mortality_{name}_seed{args.seed}", "best.ckpt"))
        for label, kw in scenarios:
            data = perturb(test_samples, np.random.default_rng(0), **kw)
            m = trainer.evaluate(get_dataloader(data, batch_size=cfg.get("batch_size", 64), shuffle=False))
            rows.append({"model": name, "perturbation": label, "auroc": round(float(m["roc_auc"]), 4), "auprc": round(float(m["pr_auc"]), 4)})
            print(rows[-1], flush=True)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "robustness.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "perturbation", "auroc", "auprc"])
        w.writeheader()
        w.writerows(rows)

    print("\nRule: each code type keeps at least 1 code per sample; a fully dropped type becomes ['<unk>'] because the RNN crashes on empty visits.")
    print(f"{'model':<12}{'perturbation':<24}{'auroc':>8}{'auprc':>8}")
    for r in rows:
        print(f"{r['model']:<12}{r['perturbation']:<24}{r['auroc']:>8.4f}{r['auprc']:>8.4f}")

    models = list(dict.fromkeys(r["model"] for r in rows))
    get = lambda m, p, k: next(r[k] for r in rows if r["model"] == m and r["perturbation"] == p)
    rate_labels = ["none"] + [s[0] for s in scenarios[1:1 + len(RATES)]]
    xs = [0] + [int(r * 100) for r in RATES]
    type_labels = [s[0] for s in scenarios[1 + len(RATES):]]
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), gridspec_kw={"width_ratios": [3, 2]})
    for i, (k, title) in enumerate([("auroc", "AUROC"), ("auprc", "AUPRC")]):
        for m in models:
            ax[i][0].plot(xs, [get(m, p, k) for p in rate_labels], marker="o", label=m)
        ax[i][0].set_xlabel("codes dropped (%)")
        ax[i][0].set_ylabel(title)
        ax[i][0].set_xticks(xs)
        ax[i][0].legend()
        wd = 0.8 / len(models)
        for j, m in enumerate(models):
            ax[i][1].bar(np.arange(len(type_labels)) + j * wd, [get(m, p, k) for p in type_labels], wd, label=m)
        ax[i][1].set_xticks(np.arange(len(type_labels)) + wd * (len(models) - 1) / 2)
        ax[i][1].set_xticklabels([t.replace("drop_all_", "") for t in type_labels])
        ax[i][1].set_xlabel("whole type dropped")
        ax[i][1].set_ylabel(title)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "robustness.png"), dpi=150)


if __name__ == "__main__":
    main()
