#!/usr/bin/env python3
"""Manifest intake: the read-side owner of the manifest-reading ritual, of
the study's bucket selection and of the merged pseudo-condition builder —
resplit_good_by_tray + distinct_resplits own the split-consistency resplit
seam: the whole-tray greedy resplit of a condition's good split at a
variable seed, with the distinct-draws collision advance.
resplit_good_per_image(manifest, condition, seed, val_frac) is the per-image
twin of the resplit: one seeded permutation of a condition's good rows
(rel_path-sorted first, so the draw is order-independent), the first
round(n_good * val_frac) to val — no tray constraint, one tray's images may
straddle train and val.

load_manifest(root) reads {root}/poc_output/manifest.csv with the
sentinel-preserving flag (keep_default_na=False), re-parses the in-POC column
into real booleans (a "False" string from the CSV round-trip must never act as
truthy) and validates the dataset-preparation schema: a missing or renamed
column raises at load, naming the missing columns.

split_rows(manifest, condition, crop_rects=None) returns the study's buckets
under the keys train/val/test/gray, transcribing the runner's selection
exactly — training-good excluding frame-clipped images, validation-good plus
scraps explicitly marked split=val, every other scrap (default test) and the
gray zone, all restricted to the condition's in-POC rows.
Returned rows are copies, safe to mutate downstream. When crop rects are
passed, unmeasured rows (crop_w NaN) receive the condition-fixed rectangle
(mode "fixed" only) in every bucket — the defensive assert guarantees no NaN
crop_w survives — and a FallbackCropWarning names, by rel_path and per
condition, exactly the affected images that will be scored on the fallback
(the scored buckets val/test/gray; train rows are fit on, never scored); with
crop_rects=None rows pass through untouched.

split_gray_by_tag(gray) partitions the gray bucket into (train_additions,
holdout, excluded) for the gray-zone tag-split arm: rows are classified by
the verdict suffixes re-parsed from their filename stem — buono/buona/
accettabile join training-good, dubbio/dubbia/sporco and rows without a
verdict token hold out, and real-defect rows (the ammaccatura find) join
neither side as the data-QA finding. The classification reads the filenames,
never the canonical all_tags column: canon_tag collapses buono/buona AND
dubbia into "dubbio", so the column cannot separate the two halves.
Deterministic from the rows alone — no seed, no randomness, no dataset tree,
no I/O.

build_merged_manifest(manifest, seed=42) builds the merged pseudo-condition
(spec: one study out of forate + non_forate) purely in memory: in-POC rows of
both conditions copied with condition 'merged' and rewritten split fields —
val-good by explicit tray names, every other good to train (frame-clipped
exclusion stays with split_rows' prep-time rule), scraps stratified 50/50
between val and test by source condition x defect tag, borderline unchanged —
ending in the loud bucket-count asserts so a routing mistake fails at build
time instead of silently skewing the experiment.

resplit_good_by_tray(manifest, condition, seed) redraws one condition's
good in-POC train/val split for the split-consistency study: whole trays
reshuffled with the original greedy-20% protocol — the read-side copy of the
write-side assign_split (prepare_dataset.py:66), the seed the only
difference — while scrap, gray, excluded rows and every column pass through
untouched; distinct_resplits(manifest, condition, seeds, anchor) draws the
requested seeds and advances a colliding seed by 1 until every val-tray
assignment is pairwise distinct and distinct from the anchor's.

Read-side only: the two manifest writers stay frozen and keep their own
column lists by design."""
import random
import re
import warnings
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["filename", "rel_path", "orig_rel_path", "condition", "subset",
                    "defect", "all_tags", "tray", "pos", "area", "res_code", "scc",
                    "timestamp", "qa_flags", "in_poc", "split"]

CROP_COLS = ["crop_x", "crop_y", "crop_w"]


class FallbackCropWarning(UserWarning):
    """An image will be scored on the condition-fixed fallback crop instead of
    its own measured rectangle."""


def load_manifest(root):
    """Read {root}/poc_output/manifest.csv, rituals applied: sentinel-preserving
    read, in_poc re-parsed to real booleans, required columns validated (a
    missing or renamed column raises naming the missing ones)."""
    path = Path(root) / "poc_output" / "manifest.csv"
    manifest = pd.read_csv(path, keep_default_na=False)
    missing = [c for c in REQUIRED_COLUMNS if c not in manifest.columns]
    if missing:
        raise ValueError(f"manifest {path} is missing required columns: {', '.join(missing)}")
    manifest["in_poc"] = manifest.in_poc.astype(str).str.lower() == "true"
    return manifest


def split_rows(manifest, condition, crop_rects=None):
    """The study's bucket selection for one condition, transcribed from the
    runner: same rows in, same buckets out. manifest is the framing-augmented
    one (framing.ensure output). Returns {"train", "val", "test", "gray"}
    DataFrames of copies. Val holds the validation-good plus scraps explicitly
    marked split=val; every other scrap (split=test or any mark) keeps
    flowing to test, so manifests written before the extension produce the
    same buckets as before. With crop_rects, unmeasured rows get the
    condition-fixed rect in every bucket (the assert guarantees no NaN
    survives) and a FallbackCropWarning names the unmeasured rows of the
    scored buckets val/test/gray — train is fit on, never scored; with
    crop_rects=None rows pass through untouched."""
    sub = manifest[(manifest.condition == condition) & manifest.in_poc].copy()
    buckets = {
        "train": sub[(sub.subset == "good") & (sub.split == "train") & ~sub.frame_clipped].copy(),
        "val": sub[((sub.subset == "good") | (sub.subset == "scrap")) & (sub.split == "val")].copy(),
        "test": sub[(sub.subset == "scrap") & (sub.split != "val")].copy(),
        "gray": sub[sub.split == "gray"].copy(),
    }
    if crop_rects is not None:
        rect = crop_rects.get(condition)
        scored = ("val", "test", "gray")
        fallback = []
        for name, df_ in buckets.items():
            unmeasured = df_.crop_w.isna()
            if rect is not None and rect["mode"] == "fixed":
                df_.loc[unmeasured, CROP_COLS] = [rect["x"], rect["y"], rect["w"]]
                if name in scored:
                    fallback.extend(df_.loc[unmeasured, "rel_path"])
            assert not df_.crop_w.isna().any(), "missing crop rects — rerun framing.ensure"
        if fallback:
            named = list(dict.fromkeys(fallback))
            warnings.warn(f"condition '{condition}': {len(named)} image(s) will be scored on "
                          f"the condition-fixed fallback crop: {', '.join(named)}",
                          FallbackCropWarning, stacklevel=2)
    return buckets


# Read-side copy of the write-side verdict grammar (prepare_dataset.py,
# duplicated by restore_manifest.py for the same reason): canon_tag collapses
# buono/buona AND dubbia into "dubbio", so the canonical all_tags column
# cannot distinguish acceptable from doubtful and the gray split re-parses
# the verdict suffixes from the filename stem instead.
FNAME_RE = re.compile(
    r"^ADRC_AUTO_Tray(?P<tray>\w+?)_Pos(?P<pos>\w+)_Area(?P<area>\w+)_Res(?P<res>\w+?)_Scc(?P<scc>\d+)_(?P<ts>\d+)(?P<rest>.*)$",
    re.IGNORECASE,
)
REAL_DEFECTS = ["bave", "ammaccatura", "graffio", "scalino", "centrali"]


def canon_tag(tag):
    t = tag.strip().lower()
    if t.startswith("bav"):
        return "bave"
    if t.startswith("ammacca"):
        return "ammaccatura"
    if t.startswith("graffi"):
        return "graffio"
    if t.startswith(("dubb", "buon")):
        return "dubbio"
    return t


def _gray_verdict(rel_path):
    """One gray row's verdict class re-parsed from its filename stem, the way
    parse_rows reads the write-side grammar: 'defect' (a real-defect token —
    the ammaccatura find), 'acceptable' (buono/buona/accettabile), 'doubtful'
    (dubbio/dubbia/sporco) or 'untagged' (no verdict token). The tokens go
    through the read-side canon_tag instead of a parallel startswith
    encoding; acceptable is decided before doubtful because canon_tag
    collapses buono/buona into 'dubbio' — the collapse the gray split exists
    to undo — so the raw 'buon' prefix is the one verdict knowledge canon_tag
    throws away and must keep here, documented."""
    stem = Path(rel_path).stem
    m = FNAME_RE.match(stem)
    raw = re.split(r"[_\s]+", m.group("rest") if m else stem)
    tokens = [t.strip().lower() for t in raw if t.strip()]
    if any(canon_tag(t) in REAL_DEFECTS for t in tokens):
        return "defect"
    if any(t.startswith("buon") or canon_tag(t) == "accettabile" for t in tokens):
        return "acceptable"
    if any(canon_tag(t) in ("dubbio", "sporco") for t in tokens):
        return "doubtful"
    return "untagged"


def split_gray_by_tag(gray):
    """The gray-zone tag split: the gray bucket partitioned into
    (train_additions, holdout, excluded) by the verdict suffixes re-parsed
    from each row's filename — buono/buona/accettabile join training-good,
    dubbio/dubbia/sporco and rows without a verdict token hold out, and the
    real-defect rows join neither side. The excluded partition is the
    data-QA finding (the ammaccatura rows tagged inside the good folders):
    count and identities stay reportable — defect and qa_flags travel with
    the rows — and a manifest whose defect column or defect_tagged_in_good
    qa flag names a real defect is excluded even where the filename parse
    alone would miss it. gray is the "gray" bucket as split_rows produces
    it; the three results are disjoint copies in manifest order, together
    covering every input row, safe to mutate downstream. Deterministic from
    the rows alone: no seed, no randomness, no dataset tree, no I/O."""
    verdicts = gray.rel_path.map(_gray_verdict)
    defect_column = gray.defect.astype(str).str.strip().str.lower().isin(REAL_DEFECTS)
    defect_flag = gray.qa_flags.astype(str).str.split(";").apply(
        lambda flags: "defect_tagged_in_good" in flags)
    excluded = (verdicts == "defect") | defect_column | defect_flag
    train = (verdicts == "acceptable") & ~excluded
    holdout = (verdicts == "doubtful") | (verdicts == "untagged")
    return gray[train].copy(), gray[holdout & ~excluded].copy(), gray[excluded].copy()


MERGED_CONDITION = "merged"

# Explicit val-good tray names per source condition (spec, seed-independent):
# a val tray goes to val whole, every other good goes to train.
MERGED_VAL_TRAYS = {"forate": ("AR230524155335", "AR230505145703"),
                    "non_forate": ("AR230524155335", "AR230613095134",
                                   "AR231025104259", "AR231025122859",
                                   "AR230524153008")}

# Loud-assert pins (spec, verified on the real data): val-good per condition
# and the merged bucket counts the notebook must see — a routing mistake or a
# drifted dataset fails here, loudly, instead of silently skewing the metrics.
MERGED_VAL_GOOD = {"forate": 263, "non_forate": 397}
MERGED_EXPECTED_COUNTS = {"train_good": 989, "val_good": 660, "val_anomaly": 151,
                          "test_anomaly": 151, "gray": 41}


def bucket_counts(buckets):
    """The merged spec's bucket-count dict for one split_rows result: training
    rows, val-good vs val-anomaly, test anomalies and the gray zone — built in
    one place so the builder's loud assert and the notebook's spec check
    compare the very same counts against MERGED_EXPECTED_COUNTS."""
    return {"train_good": len(buckets["train"]),
            "val_good": int((buckets["val"].subset == "good").sum()),
            "val_anomaly": int((buckets["val"].subset == "scrap").sum()),
            "test_anomaly": len(buckets["test"]),
            "gray": len(buckets["gray"])}


def build_merged_manifest(manifest, seed=42):
    """The merged pseudo-condition manifest: the in-POC rows of both studies
    copied in memory with condition 'merged' — no file moved, nothing written
    to disk, the input manifest never mutated. Good images of the explicit
    MERGED_VAL_TRAYS (selected per source condition — the tray name
    AR230524155335 exists in both studies) go to val whole, every other good
    to train. Scraps are split per-image 50/50 between val and test,
    stratified by source condition x defect tag (groupby + sample with
    random_state=seed — the tag drives the stratification only, the metrics
    read one generic anomaly class); odd-sized groups alternate ceil/floor
    val shares in sorted (condition, defect) order, so every group's val
    share stays within half an image of a true 50/50 while the pooled split
    lands exactly on 151/151 for the study's scrap counts. Deterministic at
    seed 42. Crop/framing columns are copied through unchanged (merged rows
    score with their source condition's measured crop).

    Ends with the loud asserts: val-good per condition (MERGED_VAL_GOOD) and
    the MERGED_EXPECTED_COUNTS bucket counts — evaluated through split_rows,
    the same selection the notebook scores with — so a routing mistake or a
    drifted dataset fails at build time instead of skewing the experiment."""
    sub = manifest[manifest.in_poc & manifest.condition.isin(set(MERGED_VAL_TRAYS))].copy()
    is_val_good = pd.Series(False, index=sub.index)
    for cond, trays in MERGED_VAL_TRAYS.items():
        is_val_good |= (sub.condition == cond) & (sub.subset == "good") & sub.tray.isin(trays)
    sub.loc[is_val_good, "split"] = "val"
    sub.loc[(sub.subset == "good") & ~is_val_good, "split"] = "train"
    for cond, n_expected in MERGED_VAL_GOOD.items():
        observed = int(is_val_good[sub.condition == cond].sum())
        assert observed == n_expected, (
            f"merged val-good for {cond}: observed {observed}, expected {n_expected} "
            f"(explicit val trays: {', '.join(MERGED_VAL_TRAYS[cond])})")

    is_scrap = sub.subset == "scrap"
    val_idx, odd_seen = [], 0
    for _, group in sub[is_scrap].groupby(["condition", "defect"], sort=True):
        n = len(group)
        n_val = n // 2
        if n % 2:
            n_val += 1 - odd_seen % 2  # odd groups alternate ceil, floor
            odd_seen += 1
        val_idx.extend(group.sample(n=n_val, random_state=seed).index)
    in_val = pd.Series(sub.index.isin(val_idx), index=sub.index)
    sub.loc[is_scrap & in_val, "split"] = "val"
    sub.loc[is_scrap & ~in_val, "split"] = "test"
    sub["condition"] = MERGED_CONDITION
    merged = sub.reset_index(drop=True)

    buckets = split_rows(merged, MERGED_CONDITION)
    observed_counts = bucket_counts(buckets)
    assert observed_counts == MERGED_EXPECTED_COUNTS, (
        f"merged bucket counts off spec: observed {observed_counts}, "
        f"expected {MERGED_EXPECTED_COUNTS}")
    return merged


# Loud-assert pins for the resplit (spec, verified on the real manifest): the
# in-POC good rows per real condition the greedy must find (the
# MERGED_VAL_GOOD precedent — a drifted dataset fails here, loudly) and the
# val-good floor under which the 5% quantile degenerates (the guard applies
# to every condition, pinned or not).
# Re-pinned 2026-11-30 (operator decision, ticket 04) after the fp/fn
# reclassification pass settled: it demoted val-good rows only — forate
# 686 -> 664 (val 213 -> 191, train 473 untouched), non_forate 963 -> 926
# (val 362 -> 325, train 601 untouched). Verified manifest/disk consistent
# (every rel_path resolves, no duplicates) and count-stable over ~5 hours.
# Re-pinned again 2026-11-30 after the image-split twin's FP pass (§7,
# bank masked8192 · masked_toppct @ p95): 10 good demoted to borderline —
# drawn-val rows the on-disk split marks train — forate 664 -> 654 (train
# 473 -> 463, val 191 unchanged), non_forate untouched.
# Re-pinned 2026-12-01 after the second §7 FP pass (same variant on the
# re-executed notebook): 10 more drawn-val / on-disk-train good demoted to
# borderline — forate 654 -> 644 (train 463 -> 453, val 191 unchanged),
# non_forate untouched. Verified manifest/disk consistent (0 rel_path
# missing, no duplicates).
# Re-pinned 2026-12-01 (fourth §7 FP pass, read off the saved notebook's §7
# overlays — fp_pick masked8192 · masked_toppct, soglia 15.29 @ p95): 10 more
# good demoted to borderline — forate 634 -> 624 (train 443 -> 434, val 191
# -> 190: for the first time one FP was on-disk-val), non_forate untouched.
# Verified manifest/disk consistent (0 rel_path missing, no duplicates).
# Re-pinned 2026-12-01 (§7 FP pass on the non_forate twin, read off the
# executed notebook's kernel — fp_pick masked8192 · masked_toppct, soglia
# 18.9799 @ p95): 17 good demoted to borderline — drawn-val rows, 13
# on-disk-train and 4 on-disk-val — non_forate 926 -> 909 (train 601 -> 588,
# val 325 -> 321). Verified manifest/disk consistent (0 rel_path missing,
# no duplicates, framing re-keyed in place).
# Re-pinned 2026-12-01 (fifth §7-series FP pass, bak_20261201d_reclass_fp —
# 2 more on-disk-train good demoted to borderline, both in tray
# AR230907153245, re-keyed into dataset/forate/borderline in place —
# forate 624 -> 622 (train 434 -> 432, val 190 unchanged), non_forate
# untouched. Verified manifest/disk consistent (0 rel_path missing,
# no duplicates, 2005 rows).
# Re-pinned 2026-12-01 (§7-series FP pass on the non_forate twin —
# fp_pick masked8192 · masked_toppct, the §28/§29 rescore-only masked_toppct
# listing, soglia 18.1389 @ p95): 17 good demoted to borderline — 12
# on-disk-train and 5 on-disk-val — non_forate 909 -> 892 (train 588 ->
# 576, val 321 -> 316), re-keyed into dataset/non_forate/borderline in
# place. Verified manifest/disk consistent (0 rel_path missing, no
# duplicates, framing re-keyed in place).
# Re-pinned 2026-12-01 (sixth §7-series FP pass, first FP only of the saved
# forate notebook's §7 overlays — fp_pick masked8192 · masked_toppct, soglia
# 15.17 @ p95, score 16.6): 1 more on-disk-train good demoted to borderline,
# tray AR230907153245 (Pos175), re-keyed into dataset/forate/borderline in
# place — forate 622 -> 621 (train 432 -> 431, val 190 unchanged), non_forate
# untouched. Verified manifest/disk consistent (0 rel_path missing, no
# duplicates, framing re-keyed in place).
# Re-pinned 2026-12-01 (§7 FP pass on the saved non_forate masked_only twin —
# fp_pick masked8192 · masked_toppct, soglia 18.18 @ p95, read off the saved
# notebook's §7 overlays): 16 good demoted to borderline — 12 on-disk-train
# and 4 on-disk-val, 7 of them in tray AR230524145022 — re-keyed into
# dataset/non_forate/borderline in place — non_forate 892 -> 876 (train 576
# -> 564, val 316 -> 312). Verified manifest/disk consistent (0 rel_path
# missing, no duplicates, 2005 rows, framing re-keyed in place).
# Re-pinned 2026-12-01 (§7 FP pass on the saved forate masked_only twin, first
# two FPs only — fp_pick masked8192 · masked_toppct, soglia 15.30 @ p95, read
# off the saved notebook's §7 overlays): 2 more on-disk-train good demoted to
# borderline, trays AR230523154946 (Pos225, score 17.9) and AR230907153245
# (Pos101, score 16.9), re-keyed into dataset/forate/borderline in place —
# forate 621 -> 619 (train 431 -> 429, val 190 unchanged), non_forate
# untouched. Verified manifest/disk consistent (0 rel_path missing, no
# duplicates, 2005 rows, framing re-keyed in place).
# Re-pinned 2026-12-01 (§7 FP pass on the saved non_forate masked_only twin —
# fp_pick masked8192 · masked_toppct, soglia 17.71 @ p95, read off the saved
# notebook's §7 overlays): 16 good demoted to borderline — 15 on-disk-train
# and 1 on-disk-val, 6 of them in tray AR231025101947 — re-keyed into
# dataset/non_forate/borderline in place — non_forate 876 -> 860 (train 564
# -> 549, val 312 -> 311), forate untouched. Verified manifest/disk
# consistent (0 rel_path missing, no duplicates, 2005 rows, framing re-keyed
# in place).
# Re-pinned 2026-12-01 (second §7 FP pass on the re-executed non_forate
# masked_only twin — fp_pick masked8192 · masked_toppct, soglia 17.68 @ p95,
# read off the saved notebook's §7 overlays): 16 more good demoted to
# borderline — 13 on-disk-train and 3 on-disk-val, 6 of them in tray
# AR230524145022 — re-keyed into dataset/non_forate/borderline in place —
# non_forate 860 -> 844 (train 549 -> 536, val 311 -> 308), forate
# untouched. Verified manifest/disk consistent (0 rel_path missing, no
# duplicates, 2005 rows, framing re-keyed in place).
# Re-pinned 2026-12-01 (third §7 FP pass on the re-executed non_forate
# masked_only twin — fp_pick masked8192 · masked_toppct, soglia 17.40 @ p95,
# read off the saved notebook's §7 overlays): 3 good demoted — the first FP
# (score 25.1) is a ring severely out of position, re-keyed to
# dataset/qa_excluded/out_of_position/non_forate and out of the in-POC pool
# (qa_flags out_of_position, split excluded), the second (22.8) and third
# (22.7) demoted to borderline, re-keyed into
# dataset/non_forate/borderline in place — all three on-disk-train —
# non_forate 844 -> 841 (train 536 -> 533, val 308 unchanged), forate
# untouched. Verified manifest/disk consistent (0 rel_path missing, no
# duplicates, 2005 rows, framing re-keyed in place).
# Re-pinned 2026-12-01 (fourth §7 FP pass on the re-executed non_forate
# masked_only twin — fp_pick masked8192 · masked_max, soglia 16.22 @ p95,
# read off the saved notebook's §7 overlays): 2 more on-disk-train good
# demoted to borderline (scores 18.5 and 17.3), re-keyed into
# dataset/non_forate/borderline in place — non_forate 841 -> 839 (train 533
# -> 531, val 308 unchanged), forate untouched. Verified manifest/disk
# consistent (0 rel_path missing, no duplicates, 2005 rows, framing
# re-keyed in place).
# Re-pinned 2026-12-01 (fifth §7 FP pass on the re-executed non_forate
# masked_only twin, first two FPs only — fp_pick masked8192 · masked_toppct,
# soglia 18.71 @ FPR 2%, read off the saved notebook's §7 overlays): 2 more
# on-disk-train good demoted to borderline (scores 19.7 and 19.2), both in
# tray AR230505134204 (Pos103 and Pos102), re-keyed into
# dataset/non_forate/borderline in place — non_forate 839 -> 837 (train 531
# -> 529, val 308 unchanged), forate untouched. Verified manifest/disk
# consistent (0 rel_path missing, no duplicates, 2005 rows, framing
# re-keyed in place).
# Re-pinned 2026-12-01 (§7 FN pass on the re-executed non_forate masked_only
# twin, first two FNs only — the top rows of cell 21's ascending-score
# listing, soglia 18.71 @ FPR 2%, read off the saved notebook's §7
# overlays): 2 scrap demoted to borderline (scores 17.2 and 17.4, both
# graffio in tray AR230524153008 — Pos3 the dubbio-tagged one, Pos12),
# re-keyed into dataset/non_forate/borderline in place — non_forate scrap
# 125 -> 123 (graffio 6 -> 4), good 837 untouched, forate untouched.
# Verified manifest/disk consistent (0 rel_path missing, no duplicates,
# 2005 rows, framing re-keyed in place).
# Re-pinned 2026-12-01 (§7 pass on the re-executed non_forate masked_only
# twin — first FP of cell 20's printed list plus fifth FN of cell 21's,
# soglia 18.84 @ FPR 2%): the FP (score 19.2, on-disk-train good in tray
# AR230505134204, Pos166) demoted to borderline — non_forate 837 -> 836
# (train 529 -> 528, val 308 unchanged); the FN (score 18.4, graffio scrap
# in tray AR230524145022, Pos92) demoted to borderline — non_forate scrap
# 123 -> 122 (graffio 4 -> 3). Verified manifest/disk consistent (0
# rel_path missing, no duplicates, 2005 rows, framing re-keyed in place).
# Re-pinned 2026-12-01 (§7 FP pass on the re-executed non_forate masked_only
# twin, first and fourth FPs of cell 20's printed list — soglia 18.79 @ FPR
# 2%): 2 good demoted to borderline (scores 20.9 and 19.1) — both
# on-disk-val, the first on this twin, trays AR230613095134 (Pos150) and
# AR231025122859 (Pos153) — re-keyed into dataset/non_forate/borderline in
# place — non_forate 836 -> 834 (train 528 unchanged, val 308 -> 306).
# Verified manifest/disk consistent (0 rel_path missing, no duplicates, 2005
# rows, framing re-keyed in place).
RESPLIT_GOOD_COUNTS = {"forate": 619, "non_forate": 834}

RESPLIT_MIN_VAL_GOOD = 50

_RESPLIT_MAX_SEED_ADVANCE = 1000


def resplit_good_by_tray(manifest, condition, seed):
    """The split-consistency study's resplit: the good in-POC rows of ONE
    condition redrawn between train and val by reshuffling whole trays with
    the original greedy-20% protocol — the read-side copy of the write-side
    assign_split (prepare_dataset.py:66, frozen), the seed the only
    difference. Trays in first-appearance order are shuffled with
    random.Random(seed) and join val while the accumulated good count is
    below int(n_good * 0.2) at the moment the tray is considered (val may
    overshoot; frame-clipped good participate in the count exactly as prep
    counted them — split_rows re-excludes them from train at read time, that
    exclusion stays intact downstream). Everything else passes through
    untouched: no scrap is ever moved to val (scrap stays in test under every
    seed), gray and qa-excluded rows and every column are copied through
    unmodified.

    Pure and deterministic from (rows, seed): no I/O, no globals, the input
    manifest never mutated; returns a full manifest COPY with the split
    column rewritten on the condition's good rows only. Ends with the loud
    asserts (merged-builder style): row count preserved (nothing created,
    nothing lost), per-condition good count conserved at the pinned
    RESPLIT_GOOD_COUNTS for the two real conditions, only good rows changed
    (every non-good split value identical), and the guard — the resplit's
    val-good count must reach RESPLIT_MIN_VAL_GOOD or the function raises
    (below it the 5% quantile degenerates)."""
    resplit = manifest.copy()
    is_good = (resplit.condition == condition) & resplit.in_poc & (resplit.subset == "good")
    good = resplit[is_good]
    trays = good.tray.unique().tolist()  # first-appearance order, the write side's order
    rnd = random.Random(seed)
    rnd.shuffle(trays)
    target = int(len(good) * 0.2)
    val_trays, acc = set(), 0
    for t in trays:
        if acc < target:
            val_trays.add(t)
            acc += int((good.tray == t).sum())
    resplit.loc[is_good, "split"] = ["val" if t in val_trays else "train" for t in good.tray]

    assert len(resplit) == len(manifest), (
        f"resplit changed the row count for {condition}: {len(resplit)} vs {len(manifest)}")
    if condition in RESPLIT_GOOD_COUNTS:
        n_good = int(is_good.sum())
        expected = RESPLIT_GOOD_COUNTS[condition]
        assert n_good == expected, (
            f"resplit good count for {condition}: observed {n_good}, expected {expected} "
            f"(pinned per-condition good counts: {RESPLIT_GOOD_COUNTS})")
    untouched = ~is_good
    assert (resplit.loc[untouched, "split"].to_numpy()
            == manifest.loc[untouched, "split"].to_numpy()).all(), (
        f"resplit changed a non-good row's split for {condition}")
    val_good = int(good.tray.isin(val_trays).sum())
    assert val_good >= RESPLIT_MIN_VAL_GOOD, (
        f"resplit val-good for {condition}: observed {val_good}, minimum "
        f"{RESPLIT_MIN_VAL_GOOD} — below it the 5% quantile degenerates")
    return resplit


def _val_tray_set(resplit, condition):
    """A resplit's assignment identity for one condition: the set of trays
    holding that condition's val good."""
    good = resplit[(resplit.condition == condition) & (resplit.subset == "good")]
    return set(good[good.split == "val"].tray)


def distinct_resplits(manifest, condition, seeds=(1, 2, 3), anchor=42):
    """The study's resplit draws, made pairwise distinct: per requested seed,
    the seed actually used and its resplit manifest, as tuples in requested
    order (what the notebook needs without re-deriving). The val-tray
    assignments must be pairwise distinct AND distinct from the anchor seed's
    (the notebook checks the three new draws against the seed-42 original —
    a parity of greedy can hand different seeds the same val-tray set); on
    collision the colliding seed advances by 1 and recomputes until distinct —
    deterministic and documented. A degenerate tray structure (e.g. a single
    good tray, where every seed draws the same val tray) exhausts the search
    and fails loudly after _RESPLIT_MAX_SEED_ADVANCE advances instead of
    hanging."""
    anchor_trays = _val_tray_set(resplit_good_by_tray(manifest, condition, anchor), condition)
    seen, out = [anchor_trays], []
    for requested in seeds:
        seed = requested
        for _ in range(_RESPLIT_MAX_SEED_ADVANCE):
            resplit = resplit_good_by_tray(manifest, condition, seed)
            trays = _val_tray_set(resplit, condition)
            if trays not in seen:
                break
            seed += 1
        else:
            raise AssertionError(
                f"distinct_resplits for {condition}: no distinct val-tray assignment "
                f"within {_RESPLIT_MAX_SEED_ADVANCE} seed advances (requested seeds "
                f"{tuple(seeds)}, anchor {anchor})")
        seen.append(trays)
        out.append((seed, resplit))
    return out


def resplit_good_per_image(manifest, condition, seed, val_frac):
    """The image draw (the twin experiment's per-image seam): the good in-POC
    rows of ONE condition redrawn between train and val by one seeded
    permutation of the rows — resplit_good_by_tray's twin with the tray
    constraint dropped, so images of the same tray may straddle train and val
    (the broken invariant is the feature). Order-independent by construction: the drawable rows
    (in-POC good currently marked train/val — on the real manifest every
    good row, prep assigns them all) are sorted by rel_path before
    random.Random(seed) shuffles them, the first round(n_good * val_frac)
    join val and the rest stay train;     val_frac is derived, not pinned — the
    notebook computes it from the on-disk ratio (today 190/621, re-pinned
    after the reclassification passes) and the split sizes stay the current
    ones without constants that age.
    Frame-clipped good participate in the count and the draw exactly as prep
    counted them (split_rows re-excludes them from train at read time, that
    exclusion stays intact downstream). Everything else passes through
    untouched: no scrap is ever moved to val (scrap stays in test under
    every seed), gray and excluded rows and every column are copied through
    unmodified.

    Pure and deterministic from (rows, seed, val_frac): no I/O, no globals,
    the input manifest never mutated; returns a full manifest COPY with the
    split column rewritten on the condition's good rows only. Ends with the
    loud asserts (merged-builder style, the resplit_good_by_tray register):
    row count preserved (nothing created, nothing lost), per-condition good
    count conserved at the pinned RESPLIT_GOOD_COUNTS for the two real
    conditions, only the drawn rows changed (every undrawn row
    split-identical), and the guard — the draw's val-good count must reach
    RESPLIT_MIN_VAL_GOOD or the function raises (below it the 5% quantile
    degenerates)."""
    resplit = manifest.copy()
    is_good = (resplit.condition == condition) & resplit.in_poc & (resplit.subset == "good")
    drawable = is_good & resplit.split.isin(("train", "val"))
    good = resplit[drawable]
    order = good.sort_values("rel_path", kind="stable").index.tolist()
    rnd = random.Random(seed)
    rnd.shuffle(order)
    val_idx = set(order[:round(len(good) * val_frac)])
    resplit.loc[drawable, "split"] = ["val" if i in val_idx else "train" for i in good.index]

    assert len(resplit) == len(manifest), (
        f"image draw changed the row count for {condition}: {len(resplit)} vs {len(manifest)}")
    if condition in RESPLIT_GOOD_COUNTS:
        n_good = int(is_good.sum())
        expected = RESPLIT_GOOD_COUNTS[condition]
        assert n_good == expected, (
            f"image draw good count for {condition}: observed {n_good}, expected {expected} "
            f"(pinned per-condition good counts: {RESPLIT_GOOD_COUNTS})")
    untouched = ~drawable
    assert (resplit.loc[untouched, "split"].to_numpy()
            == manifest.loc[untouched, "split"].to_numpy()).all(), (
        f"image draw changed an undrawn row's split for {condition}")
    val_good = int((resplit.loc[drawable, "split"] == "val").sum())
    assert val_good >= RESPLIT_MIN_VAL_GOOD, (
        f"image draw val-good for {condition}: observed {val_good}, minimum "
        f"{RESPLIT_MIN_VAL_GOOD} — below it the 5% quantile degenerates")
    return resplit
