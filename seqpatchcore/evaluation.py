#!/usr/bin/env python3
"""Evaluation for the PatchCore POC (study §4 go/no-go criteria).

Owns the operating threshold on validation-good scores under both rules —
quantile (default) or rank = k-th highest score with k = floor(fpr_target ·
n), see threshold() — and the go/no-go verdicts. Metrics per run: image
AUROC (validation-good as negatives, scraps as positives), F1-max,
per-defect-family recall at the threshold, empirical FPR, latency
(median/p95 over warm scoring passes), plus the good-score tail
(p95/p99/max via tail_metrics — the runner composes it into metrics.json for
train-good and validation-good). The notebook-side operating-point readings
live here too as pure helpers — operating_metrics (the gen_metrics twin),
family_f1, group_labels and the FP/FN overlay selectors
false_positives/false_negatives — one tested definition instead of six
notebook kernels.

Runs live in poc_output/runs/{timestamp}_{condition}_{config}/ with
scores.csv + metrics.json; `latest_run_dir` picks a run dir by anchored
{condition}_{config} match and `summary_table` rebuilds the cross-run summary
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


# gray_zone_report exposes a `threshold` parameter of its own, so the quantile
# rule it defaults to must keep a shadow-free name.
_quantile_rule_threshold = threshold


def _pool(neg_scores, pos_scores):
    """Pooled (y, s) arrays for one good-vs-anomaly question: y = 0 for the
    negatives and 1 for the positives, s the scores concatenated in the same
    order — the one place the metric code pools neg/pos score arrays."""
    neg, pos = np.asarray(neg_scores), np.asarray(pos_scores)
    return np.r_[np.zeros(neg.size), np.ones(pos.size)], np.r_[neg, pos]


def _f1_curve(y, s):
    """F1 over the candidate grid the run metrics use: the deduplicated 1-99%
    quantiles of the pooled scores s, precision/recall at each candidate under
    the reject-at-s >= t rule. Returns (candidates, f1) — f1max_threshold and
    evaluate_run share the grid and the F1 arithmetic through this one place."""
    cands = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 99)))
    prec = np.array([(s >= t)[y == 1].sum() / max(1, (s >= t).sum()) for t in cands])
    rec = np.array([(s >= t)[y == 1].sum() / max(1, (y == 1).sum()) for t in cands])
    return cands, 2 * prec * rec / np.maximum(1e-9, prec + rec)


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
    y, s = _pool(neg, pos)
    cands, f1 = _f1_curve(y, s)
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
    y, s = _pool(val, scrap.score)
    return dict(threshold=round(thr, 4), fpr=round(float((val >= thr).mean()), 4),
                recall=round(float((scrap.score >= thr).mean()), 3),
                auroc=round(float(roc_auc_score(y, s)), 4))


def operating_metrics(scrap_scores, val_scores, threshold):
    """Operating-point metrics for the notebook tables (the gen_metrics twin):
    recall over ALL scrap scores — defect families together, untagged included
    — plus precision and F1 at one Operating threshold (glossary). The pooled
    negative pool is the validation-good scores: fp = val-good at or above the
    threshold, rejection at s >= t (the study's rule). rec is NaN on an empty
    scrap pool; F1 is 0.0 — never NaN — at zero alarms (tp = 0) or zero
    rejects (tp + fp = 0). Values rounded to 3 decimals like the run metrics.
    Pure array-level read (scores or arrays in, dict out): no frame, no I/O,
    no verdict — the operator's eyeball reading stays the only decision."""
    scrap = np.asarray(scrap_scores, dtype=float)
    val = np.asarray(val_scores, dtype=float)
    tp, fp = int((scrap >= threshold).sum()), int((val >= threshold).sum())
    rec = tp / scrap.size if scrap.size else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    # zero alarms (tp = 0) or zero rejects (tp + fp = 0): F1 = 0, never NaN
    f1 = 2 * prec * rec / (prec + rec) if tp and tp + fp else 0.0
    return {"rec_scrap": round(rec, 3), "prec": round(prec, 3), "f1": round(f1, 3)}


def family_f1(defect_scores, val_scores, threshold):
    """F1 of one defect family against validation-good at one Operating
    threshold (the f1_family twin): fp = the val-good scores at or above the
    threshold — shared by every family of the operating point, the pooled
    negative pool — tp = the family's defect scores at or above it, rejection
    at s >= t. F1 = 0.0 at zero alarms or zero rejects (never NaN), the
    operating_metrics convention; rounded to 3 decimals. Array-level: the
    caller slices the family (scrap[scrap.defect == d].score), the frame stays
    caller-side."""
    d = np.asarray(defect_scores, dtype=float)
    val = np.asarray(val_scores, dtype=float)
    tp, fp = int((d >= threshold).sum()), int((val >= threshold).sum())
    rec = tp / d.size if d.size else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    return round(2 * prec * rec / (prec + rec), 3) if tp and tp + fp else 0.0


def group_labels(res):
    """Reading-group labels for a scores frame (glossary: Gray-zone,
    validation-good): scrap rows carry their defect tag, every other
    validation-bucket row is good(val), everything else — test-good and the
    gray bucket — is gray. Aligned to the frame's index so the caller assigns
    it straight back: res["group"] = evaluation.group_labels(res)."""
    return pd.Series(np.where(res.subset == "scrap", res.defect,
                              np.where(res.bucket == "val", "good(val)", "gray")),
                     index=res.index)


def false_positives(res, score, threshold):
    """False-positive overlay picks: the validation-good rows (bucket val,
    subset good — the pooled negatives) scoring at or above the Operating
    threshold, loudest first (score descending). `score` is the score column's
    name (the variant: masked_max, ...) — the selectors know nothing of
    variants; the rows are exactly the fp operating_metrics counts, in
    reading order."""
    good = res[(res.bucket == "val") & (res.subset == "good")]
    return good[good[score] >= threshold].sort_values(score, ascending=False)


def false_negatives(res, score, threshold):
    """False-negative overlay picks: the test scrap rows (bucket test, subset
    scrap — real defects, no alarm) scoring below the Operating threshold,
    most severe miss first (score ascending). `score` is the score column's
    name (the variant: masked_max, ...); the rows are the missed rejects of
    the operating point, in reading order."""
    scrap = res[(res.bucket == "test") & (res.subset == "scrap")]
    return scrap[scrap[score] < threshold].sort_values(score)


def val_good_scores(res):
    """Score Series of one run's validation-good images (glossary: validation-good)."""
    return res[(res.bucket == "val") & (res.subset == "good")].score


def tail_metrics(scores):
    """Good-score tail of one score set — p95/p99/max anomaly score, rounded
    like the metric dicts (4 decimals). Empty input raises loudly: a vacuous
    tail must never look like a number (the threshold() convention)."""
    s = np.asarray(list(scores), dtype=float)
    if s.size == 0:
        raise ValueError("empty good-score set: tail metrics would be a silent NaN")
    return {"p95": round(float(np.quantile(s, 0.95)), 4),
            "p99": round(float(np.quantile(s, 0.99)), 4),
            "max": round(float(np.max(s)), 4)}


def evaluate_run(res, fpr_target=0.02, rule="quantile"):
    """Metrics dict for one run's scores DataFrame (as written by runner.run).
    Operating threshold via threshold() — rule 'quantile' (default) or 'rank';
    rounding stays at the metric-dict edges."""
    val = val_good_scores(res)
    scrap = res[res.subset == "scrap"]
    thr = threshold(val, fpr_target, rule)
    fpr = float((val >= thr).mean())
    y, s = _pool(val, scrap.score)
    recall = scrap.groupby("defect").score.apply(lambda x: float((x >= thr).mean())).to_dict()
    cands, f1 = _f1_curve(y, s)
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


# The good-score tail keys the acceptance verdict compares arm vs control on
# (the runner writes them into every metrics.json — spec "Tail metrics").
# One definition for every tail-key string: tail_metrics computes the
# TAIL_STATS, the runner keys train-good/validation-good tails by the two
# prefixed tuples, and the night report's columns quote the same constants.
TAIL_STATS = ("p95", "p99", "max")
TRAIN_GOOD_TAILS = tuple(f"train_good_{stat}" for stat in TAIL_STATS)
VAL_GOOD_TAILS = tuple(f"val_good_{stat}" for stat in TAIL_STATS)
ACCEPTANCE_TAILS = ("train_good_p99", "train_good_max", "val_good_p99", "val_good_max")


def acceptance_verdict(metrics, control, auroc_min=0.95, recall_min=0.90, fpr_max=0.02):
    """Acceptance verdict for one experiment-matrix arm against its
    same-training-set control (spec "Acceptance and default flip"): go/no-go
    non-inferiority — go_no_go on the arm's own metrics (AUROC at auroc_min,
    recall per defect family at recall_min, FPR at fpr_max on validation-good)
    — AND a demonstrated lower good-score tail, p99 AND max on train-good AND
    validation-good, each strictly below the control's value. Returns the
    per-criterion verdicts (each with its observed value; the tail ones also
    with the control's, so an audit shows the margin) plus the overall
    "accepted" flag: a passing arm is eligible to become its condition's
    default recipe; failing arms change nothing. Missing tail keys raise
    loudly: a metrics dict without the good-score tails is not an arm run."""
    missing = sorted({k for m in (metrics, control) for k in ACCEPTANCE_TAILS if k not in m})
    if missing:
        raise ValueError(f"missing good-score tail keys in metrics: {', '.join(missing)}")
    non_inferiority = go_no_go(metrics, auroc_min, recall_min, fpr_max)
    tail = {k: {"verdict": "PASS" if metrics[k] < control[k] else "FAIL",
                "observed": metrics[k], "control": control[k]}
            for k in ACCEPTANCE_TAILS}
    accepted = (all(v["verdict"] == "PASS" for v in non_inferiority.values())
                and all(v["verdict"] == "PASS" for v in tail.values()))
    return {"non_inferiority": non_inferiority, "tail": tail, "accepted": accepted}


def condition_winner(verdicts):
    """Per-condition winner among the experiment-matrix arms (spec story 29):
    the first accepted arm in the caller's mapping order — the plan order the
    verdicts were built in — or None when no arm passes. Failing arms change
    nothing, and an empty mapping has no winner by the same rule."""
    for label, verdict in verdicts.items():
        if verdict["accepted"]:
            return label
    return None


def merged_go_no_go(res, merged_threshold, baselines, auroc_tol=0.02):
    """Go/no-go verdicts for the merged run against the recalibrated
    per-condition baselines (merged spec: one bank judged at one F1-max
    operating threshold).

    res is the merged run's scores DataFrame carrying the source_condition
    column the notebook keeps; merged_threshold is the merged F1-max operating
    threshold (f1max_threshold on the merged val pool); baselines maps source
    condition to its recalibrate_f1max dict. Per condition: FPR on that
    condition's merged val-good and generic recall over that condition's
    scraps — all scraps as one generic class, no per-defect recall anywhere —
    judged not worse than the baseline, each verdict carrying its observed
    value and the baseline alongside so an audit shows what failed. The
    explicit success criterion compares the merged image AUROC — val-good
    negatives vs all-scraps positives, the same definition as the baselines' —
    against the best per-condition baseline AUROC within auroc_tol. The
    overall verdict is "GO" only when every per-condition verdict and the
    success criterion pass, else "NO-GO" (the plan is to keep two models).
    Observed values are rounded like the metric dicts (FPR 4, recall 3, AUROC
    4); verdicts compare unrounded. No baselines, or an empty val-good/scrap
    pool for a baseline condition, raises loudly instead of passing vacuously."""
    if not baselines:
        raise ValueError("no baselines to judge the merged run against")
    y, s = _pool(val_good_scores(res), res[res.subset == "scrap"].score)
    auroc = float(roc_auc_score(y, s))
    per_condition, not_worse = {}, True
    for cond, base in baselines.items():
        per_cond = res[res.source_condition == cond]
        neg = per_cond[(per_cond.bucket == "val") & (per_cond.subset == "good")].score
        pos = per_cond[per_cond.subset == "scrap"].score
        if len(neg) == 0 or len(pos) == 0:
            raise ValueError(f"empty merged pool for source condition {cond}: "
                             "FPR/recall at the merged threshold would be vacuous")
        fpr = float((neg >= merged_threshold).mean())
        recall = float((pos >= merged_threshold).mean())
        fpr_ok, recall_ok = fpr <= base["fpr"], recall >= base["recall"]
        not_worse = not_worse and fpr_ok and recall_ok
        per_condition[cond] = {
            "fpr": {"verdict": "PASS" if fpr_ok else "FAIL",
                    "observed": round(fpr, 4), "baseline": base["fpr"]},
            "recall": {"verdict": "PASS" if recall_ok else "FAIL",
                       "observed": round(recall, 3), "baseline": base["recall"]}}
    best = max(b["auroc"] for b in baselines.values())
    success_ok = auroc >= best - auroc_tol
    return {"per_condition": per_condition,
            "success": {"verdict": "PASS" if success_ok else "FAIL",
                        "observed": round(auroc, 4), "baseline": best},
            "verdict": "GO" if not_worse and success_ok else "NO-GO"}


def latest_run_dir(runs_dir, condition, config, score_pool=None, patch_num_neighbors=None):
    """Newest run dir under runs_dir for one (condition, config) pair,
    anchored: run dirs are named {stamp}_{condition}_{config}
    (runner.new_run_dir, stamp YYYYMMDD_HHMMSS), so the leading stamp is
    stripped and the remainder must equal {condition}_{config} exactly, to the
    end of the name — a later-stamped non_forate_c6 dir can never be picked
    when the forate c6 baseline is asked for, and config names keep their
    underscores (c4notiled_nonforate). With score_pool / patch_num_neighbors
    set, only run dirs whose config.json records those poc scoring knobs
    match — a later rescoring run of the same config under a different pool
    or patch-kNN count (the night's toppct / toppct+9nn blocks share the
    judged config names) can never shadow the judged run; a run dir without
    a config.json, without the keys, or unreadable counts as the study
    defaults ("max" pool, 1-NN patch score). Returns the max-stamp match;
    files, non-run dirs and nothing matching at all raise loudly instead of
    silently picking a wrong run. Read-only."""
    wanted = f"{condition}_{config}"
    matches = []
    for p in Path(runs_dir).iterdir():
        stamp_date, stamp_time, rest = p.name.split("_", 2)
        if (p.is_dir() and len(stamp_date) == 8 and stamp_date.isdigit()
                and len(stamp_time) == 6 and stamp_time.isdigit()
                and rest == wanted):
            matches.append(p)
    if score_pool is not None or patch_num_neighbors is not None:
        scoring = {p: run_scoring_knobs(p) for p in matches}
        if score_pool is not None:
            matches = [p for p in matches if scoring[p]["score_pool"] == score_pool]
        if patch_num_neighbors is not None:
            matches = [p for p in matches
                       if scoring[p]["patch_num_neighbors"] == patch_num_neighbors]
    if not matches:
        raise ValueError(f"no run dir for {condition}/{config} under {runs_dir}")
    return max(matches, key=lambda p: p.name)


def run_scoring_knobs(run_dir):
    """The poc scoring knobs a run dir was scored with, from its config.json —
    the study defaults ("max" pool, 1-NN patch score) whenever the file is
    absent, unreadable, or lacks the keys (every runner-written run dir
    carries them)."""
    knobs = {"score_pool": "max", "patch_num_neighbors": 1}
    try:
        with open(Path(run_dir) / "config.json") as f:
            poc = json.load(f).get("poc", {})
        for key in knobs:
            if key in poc:
                knobs[key] = poc[key]
    except (OSError, ValueError):
        pass
    return knobs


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


def gray_zone_report(res, fpr_target=0.02, threshold=None):
    """Borderline/gray-zone images above the good threshold for one run: by
    default the validation-good quantile threshold at fpr_target, or — when an
    operating threshold is passed as threshold (e.g. the merged F1-max one) —
    that value used directly, skipping the quantile rule. Returns None when
    the run has no gray bucket."""
    gray = res[res.split == "gray"]
    if len(gray) == 0:
        return None
    thr = (_quantile_rule_threshold(val_good_scores(res), fpr_target)
           if threshold is None else float(threshold))
    flagged = gray[gray.score >= thr]
    return {"total": len(gray), "flagged": len(flagged), "threshold": thr,
            "paths": [Path(p).name for p in flagged.rel_path]}


def gray_contamination(arm, control):
    """Read-at-a-glance contamination verdict for a gray-split arm's held-out
    gray scores versus its control bank (spec story 23): held-out gray scores
    RISING versus the control mean the bank learned gray-zone appearance it
    should not have. arm/control are the two runs' gray_holdout summary
    sections (n + p95/p99/max, as written under gray_split="tag"); the p99
    and max tails are compared, a metric flagged rising when the arm's value
    exceeds the control's, and the overall verdict is RISING when either
    tail rises — a contamination signal is surfaced, not buried. Diagnostic
    only: never an acceptance criterion, never inside go/no-go. Missing or
    unscored sections raise loudly: the control of a gray-split arm must have
    scored the same holdout in-run (a gray_split="none" run scores its gray
    bucket into scores.csv only — no section to compare against)."""
    for side, section in (("arm", arm), ("control", control)):
        if not section or section.get("p99") is None or section.get("max") is None:
            raise ValueError(f"no gray_holdout scores on the {side} run: a contamination "
                             "comparison needs both runs' held-out gray sections")
    p99_rising = arm["p99"] > control["p99"]
    max_rising = arm["max"] > control["max"]
    return {"p99": {"arm": arm["p99"], "control": control["p99"], "rising": p99_rising},
            "max": {"arm": arm["max"], "control": control["max"], "rising": max_rising},
            "verdict": "RISING" if (p99_rising or max_rising) else "FLAT"}
