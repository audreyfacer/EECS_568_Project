import argparse
import glob
import json
import os
import re
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
MODELS = [("rnn", "Baseline (RNN)"), ("rnn_wd", "RNN + weight decay"), ("fm", "FM (ours)")]
ABL = [("fm", "FM (full)"), ("fm_no_interactions", "w/o interactions"), ("fm_no_counts", "w/o log counts")]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
                     "grid.color": GRID, "axes.axisbelow": True})


def load(out):
    runs = {}
    for p in glob.glob(os.path.join(out, "result_*.json")):
        r = json.load(open(p))
        runs.setdefault((r["task"], r["model"]), []).append(r)
    return runs


def bars(ax, labels, means, sds, title, lo, colors=SERIES):
    xs = range(len(labels))
    ax.bar(xs, means, 0.62, yerr=sds, color=colors[:len(labels)], edgecolor="white", linewidth=2,
           error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3})
    for x, m, s in zip(xs, means, sds):
        ax.text(x, m + s + 0.002, f"{m:.3f}", ha="center", va="bottom", color=INK, fontsize=8)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title(title, color=INK, fontsize=9)
    top = max(m + s for m, s in zip(means, sds))
    ax.set_ylim(lo, top + (top - lo) * 0.18)


def stat(runs, task, model, key):
    v = [r[key] for r in runs.get((task, model), [])]
    assert len(v) == 3, (task, model, key, len(v))
    return statistics.mean(v), statistics.stdev(v)


def curves(path):
    train, val, phase = [], [], None
    for line in open(path, encoding="utf-8"):
        if "--- Train epoch" in line:
            phase = "train"
        elif "--- Eval epoch" in line:
            phase = "eval"
        m = re.search(r" loss: ([0-9.]+)", line)
        if m and phase:
            (train if phase == "train" else val).append(float(m.group(1)))
            phase = None
    return train[-10:], val[-10:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="./output")
    ap.add_argument("--out", default="./report/figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    runs = load(args.output)

    fig, axs = plt.subplots(1, 4, figsize=(11, 2.8))
    panels = [("mortality", "test_auprc", "Mortality AUPRC", 0.35), ("mortality", "test_auroc", "Mortality AUROC", 0.84),
              ("los", "test_auprc", "Prolonged stay AUPRC", 0.27), ("los", "test_auroc", "Prolonged stay AUROC", 0.58)]
    for ax, (task, key, title, lo) in zip(axs, panels):
        st = [stat(runs, task, m, key) for m, _ in MODELS]
        bars(ax, ["RNN", "RNN+wd", "FM"], [s[0] for s in st], [s[1] for s in st], title, lo)
    fig.text(0.5, -0.02, "Test split, mean ± std over seeds 42, 43, 44. RNN = course baseline; RNN+wd = baseline with weight decay 1e-3; FM = our method. Y axes do not start at 0.",
             ha="center", color=INK2, fontsize=8)
    fig.tight_layout()
    save(fig, args.out, "main_results")

    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.8))
    for ax, (key, title, lo) in zip(axs, [("test_auprc", "Mortality AUPRC", 0.40), ("test_auroc", "Mortality AUROC", 0.86)]):
        st = [stat(runs, "mortality", m, key) for m, _ in ABL]
        bars(ax, [l for _, l in ABL], [s[0] for s in st], [s[1] for s in st], title, lo, [SERIES[2], "#8a8a8a", "#b5b5b5"])
    fig.tight_layout()
    save(fig, args.out, "ablation")

    fig, axs = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True)
    for ax, (m, title) in zip(axs, MODELS):
        tr, va = curves(os.path.join(args.output, f"mortality_{m}_seed42", "log.txt"))
        assert len(tr) == len(va) == 10, (m, len(tr), len(va))
        ep = list(range(len(tr)))
        ax.plot(ep, tr, color=SERIES[0], linewidth=2, linestyle="--")
        ax.plot(ep, va, color=SERIES[1], linewidth=2, marker="o", markersize=4)
        gap = max(0.0, 0.008 - abs(tr[-1] - va[-1])) / 2
        up = 1 if tr[-1] >= va[-1] else -1
        ax.text(ep[-1] + 0.25, tr[-1] + up * gap, "train", color=INK, va="center", fontsize=8)
        ax.text(ep[-1] + 0.25, va[-1] - up * gap, "val", color=INK, va="center", fontsize=8)
        ax.set_xlim(-0.3, 10.8)
        ax.set_title(title, color=INK, fontsize=9)
        ax.set_xlabel("epoch")
    axs[0].set_ylabel("BCE loss")
    fig.tight_layout()
    save(fig, args.out, "loss_curves")


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(out, name))


if __name__ == "__main__":
    main()
