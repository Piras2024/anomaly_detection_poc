"""Report for a night_run.py session: every run with its go/no-go verdict,
plus the runs that failed or were skipped.

Usage (from the repo root):
    python night_report.py                                   # most recent night
    python night_report.py poc_output/night_<ts>_summary.csv # a specific night
"""
import sys
from pathlib import Path

import pandas as pd

AUROC_MIN, RECALL_MIN, FPR_MAX = 0.95, 0.90, 0.02  # go/no-go (GLOSSARY.md)

OUT = Path("poc_output")
if len(sys.argv) > 1:
    summary = Path(sys.argv[1])
else:
    found = sorted(OUT.glob("night_*_summary.csv"))
    if not found:
        sys.exit("no poc_output/night_*_summary.csv found — run from the repo root after night_run.py")
    summary = found[-1]

print(summary.name)
df = pd.read_csv(summary)
if df.empty:
    print("no finished runs in this summary")
else:
    rec = [c for c in df.columns if c.startswith("recall_")]
    df["min_recall"] = df[rec].min(axis=1)
    df["GO"] = (df.auroc >= AUROC_MIN) & (df.min_recall >= RECALL_MIN) & (df.fpr <= FPR_MAX)
    cols = ["condition", "config", "coreset_mode", "coreset_size", "coreset_epochs", "score_sigma",
            "auroc", "fpr", "min_recall", "GO", "median_ms", "p95_ms"] + rec
    cols = [c for c in cols if c in df.columns]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    print(df[cols].sort_values(["condition", "GO", "auroc"], ascending=[True, False, False])
          .to_string(index=False))
    print(f"\nGO: {int(df.GO.sum())}/{len(df)} runs")

log = summary.with_name(summary.name.replace("_summary.csv", ".log"))
if log.exists():
    bad = [l.rstrip() for l in log.read_text().splitlines() if "| FAILED" in l or "| SKIPPED" in l]
    print(f"\n{log.name}: {len(bad)} failed/skipped")
    for l in bad:
        print("  " + l)
