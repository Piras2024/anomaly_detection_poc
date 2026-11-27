#!/usr/bin/env python3
"""Manifest intake: the read-side owner of the manifest-reading ritual and of
the study's bucket selection.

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

Read-side only: the two manifest writers stay frozen and keep their own
column lists by design."""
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
