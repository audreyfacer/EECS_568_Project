import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FULL = ["rnn", "rnn_wd", "fm"]
ABLATIONS = ["fm_no_interactions", "fm_no_counts"]
JOBS = [(c, t) for c in FULL for t in ("mortality", "los")] + [(c, "mortality") for c in ABLATIONS]
SEEDS = (42, 43, 44)

ap = argparse.ArgumentParser()
ap.add_argument("--output", default="./output")
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("configs", nargs="*", help="only run these config names, e.g. rnn or fm fm_no_interactions fm_no_counts")
args = ap.parse_args()

runs = []
for cfg, task in JOBS:
    if args.configs and cfg not in args.configs:
        continue
    path = ROOT / "configs" / f"{cfg}.json"
    name = json.loads(path.read_text())["name"]
    for seed in SEEDS:
        cmd = [sys.executable, str(ROOT / "baseline_synthetic_mimic3_rnn.py"), "--config", str(path),
               "--task", task, "--seed", str(seed), "--output", args.output]
        runs.append((f"{task}_{name}_seed{seed}", cmd))

if args.dry_run:
    for _, cmd in runs:
        print(subprocess.list2cmdline(cmd))
    sys.exit(0)

out = ROOT / args.output
for exp, cmd in runs:
    if (out / f"result_{exp}.json").exists():
        print(f"skipping {exp}", flush=True)
        continue
    print(f"running {exp}", flush=True)
    (out / exp).mkdir(parents=True, exist_ok=True)
    with open(out / exp / "stdout.txt", "w", encoding="utf-8") as f:
        code = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    if code:
        sys.exit(f"run {exp} failed with exit code {code}; see {out / exp / 'stdout.txt'}")

agg = subprocess.run([sys.executable, str(ROOT / "scripts" / "aggregate.py"), "--output", args.output],
                     cwd=ROOT, capture_output=True)
if agg.returncode:
    sys.exit(f"aggregate.py failed with exit code {agg.returncode}\n{agg.stderr.decode(errors='replace')}")
(out / "tables.md").write_bytes(agg.stdout)
sys.stdout.buffer.write(agg.stdout)
