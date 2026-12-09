import argparse
import json
import os
import sys
from collections import defaultdict

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from baseline_synthetic_mimic3_rnn import MODELS, SPLIT_SEED, TASKS
from pyhealth.datasets import MIMIC3Dataset, split_by_patient
from pyhealth.utils import set_seed

KEYS = ["conditions", "procedures", "drugs"]
VOCAB = {"conditions": "ICD9CM", "procedures": "ICD9PROC", "drugs": "NDC"}
MIN_COUNT = 20
TOP = 15


def describer():
    from pyhealth.medcode import InnerMap
    maps = {}
    for k, v in VOCAB.items():
        try:
            maps[k] = InnerMap.load(v)
        except Exception:
            maps[k] = None

    def name(k, c):
        try:
            return maps[k].lookup(c) if maps[k] else ""
        except Exception:
            return ""
    return name


def occlusion(model, s):
    variants = [s]
    toks = []
    for k in KEYS:
        codes = s[k][0]
        if len(codes) < 2:
            continue
        for c in dict.fromkeys(codes):
            v = dict(s)
            v[k] = [[x for x in codes if x != c]]
            variants.append(v)
            toks.append((k, c))
    batch = {k: [v[k] for v in variants] for k in KEYS + ["label"]}
    with torch.no_grad():
        logit = model(**batch)["logit"].flatten()
    return float(logit[0]), dict(zip(toks, (logit[0] - logit[1:]).tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="./data/synthetic_mimic3")
    ap.add_argument("--ckpt_dir", default="./output")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default="configs/fm.json")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--out", default="./output/interpret")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    assert cfg["model"] == "fm", "interpret.py needs an fm config"

    set_seed(args.seed)
    base = MIMIC3Dataset(root=args.root, tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"], dev=args.dev, refresh_cache=False)
    sample_dataset = base.set_task(TASKS["mortality"])
    _, _, test_ds = split_by_patient(sample_dataset, [0.8, 0.1, 0.1], seed=SPLIT_SEED)
    set_seed(args.seed)
    model = MODELS["fm"](dataset=sample_dataset, feature_keys=KEYS, label_key="label", mode="binary", **cfg.get("model_kwargs", {}))
    model.load_state_dict(torch.load(os.path.join(args.ckpt_dir, f"mortality_{cfg['name']}_seed{args.seed}", "best.ckpt"), map_location="cpu"))
    model.eval()

    rows = []
    for i in range(len(test_ds)):
        s = test_ds[i]
        logit, contrib = occlusion(model, s)
        rows.append((int(s["label"]), float(torch.sigmoid(torch.tensor(logit))), contrib))
    with torch.no_grad():
        solo = model(**{k: [test_ds[0][k]] for k in KEYS + ["label"]})["logit"].item()
    assert abs(solo - torch.logit(torch.tensor(rows[0][1])).item()) < 1e-3

    name = describer()
    label = lambda t: f"{t[0]} | {t[1]} | {name(*t)}"
    md = [f"# Occlusion attribution: mortality, {cfg['name']}, seed {args.seed}", "",
          f"Test split: {len(rows)} admissions, {sum(r[0] for r in rows)} deaths. "
          "The contribution of a code is the drop in the mortality logit when that one code is removed from the admission "
          "(positive = the code raises predicted risk). It includes the code's pairwise interactions with the rest of the admission. "
          f"Codes that are the only code of their type in an admission are not removed. Only codes in at least {MIN_COUNT} test admissions are ranked.", ""]

    share = defaultdict(float)
    for _, _, c in rows:
        for (k, _), v in c.items():
            share[k] += abs(v)
    tot = sum(share.values())
    md += ["## Share of total absolute contribution by code type", "", "| type | share |", "|---|---|"]
    md += [f"| {k} | {share[k] / tot:.1%} |" for k in KEYS] + [""]

    for title, grp, sign in (("Deaths: codes that raise predicted risk most", 1, -1), ("Survivors: codes that lower predicted risk most", 0, 1)):
        acc = defaultdict(list)
        for lab, _, c in rows:
            if lab == grp:
                for t, v in c.items():
                    acc[t].append(v)
        top = sorted(((t, sum(v) / len(v), len(v)) for t, v in acc.items() if len(v) >= MIN_COUNT), key=lambda r: sign * r[1])[:TOP]
        md += [f"## {title} (top {TOP})", "", "| rank | type | code | description | mean contribution (logit) | admissions |", "|---|---|---|---|---|---|"]
        md += [f"| {i} | {label(t)} | {m:+.3f} | {n} |" for i, (t, m, n) in enumerate(top, 1)] + [""]

    cases = [("False positive", r) for r in sorted((r for r in rows if r[0] == 0), key=lambda r: -r[1])[:3]]
    cases += [("False negative", r) for r in sorted((r for r in rows if r[0] == 1), key=lambda r: r[1])[:3]]
    md += ["## Confident errors", ""]
    for kind, (lab, prob, c) in cases:
        top = sorted(c.items(), key=lambda kv: -abs(kv[1]))[:5]
        md.append(f"- {kind}: true label {lab}, predicted probability {prob:.4f}. Largest contributions: "
                  + "; ".join(f"{k}:{code} {name(k, code) or ''} ({v:+.2f})".replace("  ", " ") for (k, code), v in top))
    text = "\n".join(md) + "\n"
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "interpret.md"), "w", encoding="utf-8") as f:
        f.write(text)
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
