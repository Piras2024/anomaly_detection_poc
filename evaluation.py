#!/usr/bin/env python3
"""Evaluation for the PatchCore POC (study §4 go/no-go criteria).

Owns the operating threshold on validation-good scores under both rules —
quantile (default) or rank = k-th highest score with k = floor(fpr_target ·
n), see threshold() — and the go/no-go verdicts. Metrics per run: image
AUROC (validation-good as negatives, scraps as positives), F1-max,
per-defect-family recall at the threshold, empirical FPR, latency
(median/p95 over warm scoring passes).

Runs live in poc_output/runs/{timestamp}_{condition}_{config}/ with
scores.csv + metrics.json; `summary_table` rebuilds the cross-run summary
from those files.

Import-safe: no module-level side effects.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def threshold(val_scores, fpr_target, rule="quantile"):
    """Operating threshold on validation-good scores: the (1 - fpr_target)
    quantile (default) or the k-th highest score with k = floor(fpr_target * n).
    Returns the unrounded value; rounding stays at the metric-dict edges."""
    val = np.asarray(val_scores)
    if val.size == 0:
        raise ValueError("empty validation-good scores: threshold would be a silent NaN")
    if rule == "quantile":
        return float(np.quantile(val, 1 - fpr_target))
    if rule == "rank":
        k = int(np.floor(fpr_target * val.size))
        if k < 1:
            raise ValueError(f"rank rule with k < 1 (k = floor({fpr_target} * {val.size}) = {k}) "
                             "rejects nothing; raise fpr_target")
        return float(np.sort(val)[val.size - k])
    raise ValueError(f"unknown rule {rule!r}; use 'quantile' or 'rank'")


def f1max_threshold(neg_scores, pos_scores):
    """Operating threshold maximizing F1 on the candidate grid the run metrics
    use: the 1-99% quantiles of the pooled scores (negatives + positives),
    deduplicated — the same construction as evaluate_run's internal grid.
    Negatives are the validation-good scores, positives the val anomalies as
    one generic class; an image is rejected at s >= t. Returns the unrounded
    argmax threshold; rounding stays at the metric-dict edges. Zero positives
    or empty inputs raise loudly: a threshold calibrated on a vacuous pool
    must never look like a number."""
    neg = np.asarray(neg_scores)
    pos = np.asarray(pos_scores)
    if neg.size == 0:
        raise ValueError("empty validation-good scores: F1-max threshold would be a silent NaN")
    if pos.size == 0:
        raise ValueError("no positive (val-anomaly) scores: F1 on a zero-positive pool is vacuous")
    s = np.r_[neg, pos]
    y = np.r_[np.zeros(neg.size), np.ones(pos.size)]
    cands = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 99)))
    prec = np.array([(s >= t)[y == 1].sum() / max(1, (s >= t).sum()) for t in cands])
    rec = np.array([(s >= t)[y == 1].sum() / max(1, (y == 1).sum()) for t in cands])
    f1 = 2 * prec * rec / np.maximum(1e-9, prec + rec)
    return float(cands[np.argmax(f1)])


def recalibrate_f1max(res):
    """Gate metrics for one run's scores DataFrame recalibrated under the
    F1-max operating rule (merged-spec: the per-condition baselines re-judged
    on the same rule as the merged run, no rerun). Negatives are the
    validation-good scores, positives ALL scraps as one generic class — defect
    tags are ignored, so the gate answers good-vs-anything-abnormal. The
    threshold comes from f1max_threshold on the same candidate grid as the
    run metrics; an image is rejected at s >= t. Returns threshold, empirical
    FPR on val-good, generic scrap recall and image AUROC at that threshold,
    rounded like the run metrics dicts (4 decimals, recall 3). Pure: a scores
    frame in, a dict out, no file I/O; a run without val-good or without
    scraps raises through f1max_threshold instead of returning vacuous
    numbers."""
    val = val_good_scores(res)
    scrap = res[res.subset == "scrap"]
    thr = f1max_threshold(val, scrap.score)
    y = np.r_[np.zeros(len(val)), np.ones(len(scrap))]
    s = np.r_[val, scrap.score]
    return dict(threshold=round(thr, 4), fpr=round(float((val >= thr).mean()), 4),
                recall=round(float((scrap.score >= thr).mean()), 3),
                auroc=round(float(roc_auc_score(y, s)), 4))


def val_good_scores(res):
    """Score Series of one run's validation-good images (glossary: validation-good)."""
    return res[(res.bucket == "val") & (res.subset == "good")].score


def evaluate_run(res, fpr_target=0.02, rule="quantile"):
    """Metrics dict for one run's scores DataFrame (as written by runner.run).
    Operating threshold via threshold() — rule 'quantile' (default) or 'rank';
    rounding stays at the metric-dict edges."""
    val = val_good_scores(res)
    scrap = res[res.subset == "scrap"]
    thr = threshold(val, fpr_target, rule)
    fpr = float((val >= thr).mean())
    y = np.r_[np.zeros(len(val)), np.ones(len(scrap))]
    s = np.r_[val, scrap.score]
    recall = scrap.groupby("defect").score.apply(lambda x: float((x >= thr).mean())).to_dict()
    cands = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 99)))
    prec = np.array([(s >= t)[y == 1].sum() / max(1, (s >= t).sum()) for t in cands])
    rec = np.array([(s >= t)[y == 1].sum() / max(1, (y == 1).sum()) for t in cands])
    f1 = 2 * prec * rec / np.maximum(1e-9, prec + rec)
    lat = res.latency_ms.dropna()
    return dict(threshold=round(thr, 4), fpr=round(fpr, 4),
                auroc=round(float(roc_auc_score(y, s)), 4),
                f1_max=round(float(f1.max()), 4),
                median_ms=round(float(lat.median()), 1) if len(lat) else None,
                p95_ms=round(float(lat.quantile(0.95)), 1) if len(lat) else None,
                **{f"recall_{k}": round(v, 3) for k, v in sorted(recall.items())})


def go_no_go(metrics, auroc_min=0.95, recall_min=0.90, fpr_max=0.02):
    """Per-criterion go/no-go verdicts for one metrics dict (study §4).

    PASS/FAIL per criterion — image AUROC at auroc_min, recall per defect
    family (every recall_* key except recall_untagged) at recall_min, and
    empirical FPR at fpr_max — each with its observed value alongside, so an
    audit shows which criterion failed instead of a single opaque pass/fail.
    Zero recall families raises loudly: a metric-key rename must never
    produce a vacuous PASS."""
    families = [k for k in metrics if k.startswith("recall_") and k != "recall_untagged"]
    if not families:
        raise ValueError(f"no recall families in metrics (recall_* keys besides "
                         f"recall_untagged): {sorted(metrics)}")

    def verdict(observed, ok):
        return {"verdict": "PASS" if ok else "FAIL", "observed": observed}

    verdicts = {"auroc": verdict(metrics["auroc"], metrics["auroc"] >= auroc_min)}
    for k in sorted(families):
        verdicts[k] = verdict(metrics[k], metrics[k] >= recall_min)
    verdicts["fpr"] = verdict(metrics["fpr"], metrics["fpr"] <= fpr_max)
    return verdicts


def summary_table(runs_dir):
    """Rebuild the cross-run summary from runs/*/metrics.json."""
    rows = []
    for mf in sorted(Path(runs_dir).glob("*/metrics.json")):
        with open(mf) as f:
            m = json.load(f)
        m["run"] = mf.parent.name
        rows.append(m)
    df = pd.DataFrame(rows)
    if len(df):
        first = ["condition", "config", "run"]
        df = df[first + [c for c in df.columns if c not in first]]
        df = df.sort_values(["condition", "config"]).reset_index(drop=True)
    return df


def resb_sensitivity(res, fpr_target=0.02, manifest=None):
    """Threshold/recall recomputed with ResB-coded validation-good images
    excluded (they may be real rejects mislabeled as good — QA question §7.4).
    Headline metrics stay unchanged until QA reconciles the codes."""
    val = res[(res.bucket == "val") & (res.subset == "good")].copy()
    scrap = res[res.subset == "scrap"]
    rc = manifest.set_index("rel_path").res_code.astype(str)
    val["resb"] = val.rel_path.map(rc).str.upper().str.startswith("B", na=False)
    thr_all = threshold(val.score, fpr_target)
    val_clean = val[~val.resb]
    thr_clean = threshold(val_clean.score, fpr_target)
    return {"n_resb": int(val.resb.sum()),
            "thr_all": thr_all, "thr_clean": thr_clean,
            "fpr_all": float((val.score >= thr_all).mean()),
            "fpr_clean": float((val_clean.score >= thr_clean).mean()),
            "recall": {d: (float((s >= thr_all).mean()), float((s >= thr_clean).mean()))
                       for d, s in scrap.groupby("defect").score}}


def gray_zone_report(res, fpr_target=0.02):
    """Borderline/gray-zone images above the good threshold for one run.
    Returns None when the run has no gray bucket."""
    gray = res[res.split == "gray"]
    if len(gray) == 0:
        return None
    val = val_good_scores(res)
    thr = threshold(val, fpr_target)
    flagged = gray[gray.score >= thr]
    return {"total": len(gray), "flagged": len(flagged), "threshold": thr,
            "paths": [Path(p).name for p in flagged.rel_path]}
