import argparse
import glob
import json
import os
import statistics
import sys
from collections import defaultdict

ABL = [("FM (full)", "fm"), ("FM w/o pairwise interactions", "fm_no_interactions"), ("FM w/o log counts", "fm_no_counts")]


def load(out):
    runs = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(out, "result_*.json"))):
        with open(p) as f:
            r = json.load(f)
        if r.get("test_auroc") is None or r.get("test_auprc") is None:
            continue
        runs[(r["task"], r.get("name") or r["model"])].append(r)
    return runs


def vals(runs, task, name, key):
    return [r[key] for r in runs.get((task, name), []) if isinstance(r.get(key), (int, float))]


def ms(v):
    if not v:
        return "-"
    sd = f"{statistics.stdev(v):.3f}" if len(v) > 1 else "-"
    return f"{statistics.mean(v):.3f} ± {sd} (n={len(v)})"


def mean(v, fmt):
    return fmt.format(statistics.mean(v)) if v else "-"


def delta(runs, a, b, task, key):
    x, y = vals(runs, task, a, key), vals(runs, task, b, key)
    return f"{statistics.mean(y) - statistics.mean(x):+.3f}" if x and y else "-"


def emit(title, header, rows):
    print(f"\n### {title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print(f"\n% {title}")
    print(r"\begin{tabular}{l" + "c" * (len(header) - 1) + "}")
    print(r"\hline")
    tex = lambda r: " & ".join(c.replace("±", r"$\pm$").replace("Δ", r"$\Delta$").replace("_", r"\_") for c in r) + r" \\"
    print(tex(header))
    print(r"\hline")
    for r in rows:
        print(tex(r))
    print(r"\hline")
    print(r"\end{tabular}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="./output")
    runs = load(ap.parse_args().output)
    cols = [(t, k) for t in ("mortality", "los") for k in ("test_auprc", "test_auroc")]

    rows = [[lab] + [ms(vals(runs, t, n, k)) for t, k in cols] for lab, n in (("Baseline (RNN)", "rnn"), ("RNN + weight decay", "rnn_wd"), ("Our method (FM)", "fm"))]
    rows.append(["Δ (Method − Baseline)"] + [delta(runs, "rnn", "fm", t, k) for t, k in cols])
    rows.append(["Δ (Method − RNN + weight decay)"] + [delta(runs, "rnn_wd", "fm", t, k) for t, k in cols])
    emit("Table 1", ["Model", "Mortality AUPRC", "Mortality AUROC", "Prolonged stay AUPRC", "Prolonged stay AUROC"], rows)

    rows = [[lab, ms(vals(runs, "mortality", n, "test_auprc")), ms(vals(runs, "mortality", n, "test_auroc"))] for lab, n in ABL]
    emit("Table 2 (mortality ablations)", ["Model variant", "AUPRC", "AUROC"], rows)

    rows = []
    for t, n in sorted(runs):
        cpu = sorted({r["cpu"] for r in runs[(t, n)] if r.get("cpu")})
        rows.append([t, n, mean(vals(runs, t, n, "params"), "{:.0f}"), mean(vals(runs, t, n, "param_mb"), "{:.2f}"),
                     mean(vals(runs, t, n, "train_seconds"), "{:.1f}"), mean(vals(runs, t, n, "infer_seconds"), "{:.2f}"),
                     ", ".join(cpu) or "-"])
    emit("Cost", ["Task", "Model", "Params", "Param MB", "Train s", "Infer s", "CPU"], rows)


main()
