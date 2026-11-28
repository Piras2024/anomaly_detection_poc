"""Report for a night_run.py session: every run with its go/no-go verdict,
plus the runs that failed or were skipped.

Usage (from the repo, or any folder below the one holding dataset/):
    python night_report.py                                   # most recent night
    python night_report.py poc_output/night_<ts>_summary.csv # a specific night
    python night_report.py poc_output/night_<ts>.log         # same, from its log

poc_output/ is looked up the same way runner.find_root() does it (walk up
from the current folder to the one holding dataset/). When the night has no
summary CSV (night_run.py stopped or crashed before its last step), the table
is rebuilt from poc_output/runs/ for the runs started since that night's log.
"""
import json
import sys
from pathlib import Path

import pandas as pd

AUROC_MIN, RECALL_MIN, FPR_MAX = 0.95, 0.90, 0.02  # go/no-go (GLOSSARY.md)
POC_KEYS = ("coreset_size", "coreset_epochs", "augmentation", "aug_seed", "gray_split",
            "score_sigma")


def find_out():
    p = Path.cwd().resolve()
    for d in (p, *p.parents):
        if (d / "dataset").exists() and (d / "poc_output").exists():
            return d / "poc_output"
    for d in (p, *p.parents):
        if (d / "poc_output").exists():
            return d / "poc_output"
    sys.exit(f"no poc_output/ folder found in {p} or any parent — "
             "run from the repo on the machine that ran night_run.py")


def rebuild_from_runs(out, night):
    """Same table night_run.py writes at the end, from runs/*/metrics.json."""
    rows = []
    for mf in sorted((out / "runs").glob("*/metrics.json")):
        run = mf.parent.name
        if run < night:
            continue
        m = json.loads(mf.read_text())
        m["run"] = run
        cfg = mf.parent / "config.json"
        if cfg.exists():
            poc = json.loads(cfg.read_text()).get("poc", {})
            m.update({k: poc.get(k) for k in POC_KEYS})
        rows.append(m)
    return pd.DataFrame(rows)


out = find_out()
arg = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if arg is not None:
    if not arg.exists():
        sys.exit(f"{arg} not found")
    night = arg.name.removeprefix("night_").removesuffix("_summary.csv").removesuffix(".log")
else:
    nights = sorted({p.name.removeprefix("night_").removesuffix("_summary.csv").removesuffix(".log")
                     for p in out.glob("night_*") if p.name != "night_console.log"})
    if not nights:
        sys.exit(f"no night_*.log or night_*_summary.csv in {out}")
    night = nights[-1]

summary = out / f"night_{night}_summary.csv"
log = out / f"night_{night}.log"
print(f"{out}  |  night {night}")
if summary.exists():
    df = pd.read_csv(summary)
    print(f"source: {summary.name}")
else:
    df = rebuild_from_runs(out, night)
    print(f"source: {summary.name} missing (night_run.py did not reach its last step) "
          f"-> rebuilt from runs/ started since {night}")

if df.empty:
    print("no finished runs (no metrics.json) for this night")
else:
    rec = [c for c in df.columns if c.startswith("recall_")]
    df["min_recall"] = df[rec].min(axis=1)
    df["GO"] = (df.auroc >= AUROC_MIN) & (df.min_recall >= RECALL_MIN) & (df.fpr <= FPR_MAX)
    cols = ["condition", "config", *POC_KEYS,
            "auroc", "fpr", "min_recall", "GO", "median_ms", "p95_ms",
            "train_good_p95", "train_good_p99", "train_good_max",
            "val_good_p95", "val_good_p99", "val_good_max"] + rec
    cols = [c for c in cols if c in df.columns]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    print(df[cols].sort_values(["condition", "GO", "auroc"], ascending=[True, False, False])
          .to_string(index=False))
    print(f"\nGO: {int(df.GO.sum())}/{len(df)} runs")

if log.exists():
    lines = log.read_text().splitlines()
    bad = [l.rstrip() for l in lines if "| FAILED" in l or "| SKIPPED" in l]
    print(f"\n{log.name}: {len(bad)} failed/skipped")
    for l in bad:
        print("  " + l)
    if not any("| fine |" in l for l in lines):
        print(f"\nnote: the log has no final 'fine' line — night_run.py was stopped or crashed. "
              f"Last line:\n  {lines[-1] if lines else '(empty log)'}")
