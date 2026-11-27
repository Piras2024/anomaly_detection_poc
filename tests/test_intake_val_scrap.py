#!/usr/bin/env python3
"""Bucket-selection extension tests: CPU only, a synthetic manifest CSV in a
temp dir.

Black-box through the split_rows seam only: the backward-compatible routing
extension under which a scrap explicitly marked split=val lands in the val
bucket (next to the validation-good), every scrap without that mark keeps
flowing to test, and a manifest shaped like the existing study manifests
produces the same buckets as before the extension. The fixture reproduces the
framing-augmented dtype shape split_rows' documented input has (frame_clipped
bool, crop columns float/NaN); no GPU, no dataset tree, no inspection of
internals."""
import tempfile
import warnings
from pathlib import Path

import pandas as pd

import intake

# The manifest schema as written by dataset preparation (intake owns this
# list) plus the framing-augmented columns the selection reads on disk.
HEADER = ["filename", "rel_path", "orig_rel_path", "condition", "subset", "defect",
          "all_tags", "tray", "pos", "area", "res_code", "scc", "timestamp",
          "qa_flags", "in_poc", "split", "frame_clipped", "crop_x", "crop_y", "crop_w"]

# A condition-fixed crop rect as compute_crop_rects emits it.
RECT = {"mode": "fixed", "x": 10, "y": 20, "w": 512}


def man_row(rel_path, condition="forate", subset="good", split="train", in_poc="True",
            frame_clipped="False", defect="untagged", crop=()):
    """One manifest row; in_poc/frame_clipped as the CSV round-trip writes
    them ("True"/"False" strings); crop () = unmeasured (empty cells)."""
    crop = [str(v) for v in crop] + [""] * (3 - len(crop))
    return {"filename": Path(rel_path).name, "rel_path": rel_path,
            "orig_rel_path": f"orig/{rel_path}", "condition": condition, "subset": subset,
            "defect": defect, "all_tags": defect, "tray": "T1", "pos": "1", "area": "1",
            "res_code": "OK", "scc": "SC1", "timestamp": "2026-11-26T00:00:00",
            "qa_flags": "" if in_poc == "True" else "area_not_1", "in_poc": in_poc,
            "split": split, "frame_clipped": frame_clipped,
            "crop_x": crop[0], "crop_y": crop[1], "crop_w": crop[2]}


def write_manifest(root, rows):
    out = Path(root) / "poc_output"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(list(rows), columns=HEADER).to_csv(out / "manifest.csv", index=False)


def load_augmented(root):
    """load_manifest plus the framing.ensure dtype shape (frame_clipped bool,
    crop columns float with NaN): split_rows' documented input is the
    framing-augmented manifest, so the fixture reproduces it black-box."""
    man = intake.load_manifest(root)
    man["frame_clipped"] = man.frame_clipped.astype(str).str.lower() == "true"
    for col in ("crop_x", "crop_y", "crop_w"):
        man[col] = pd.to_numeric(man[col], errors="coerce")
    return man


def test_val_marked_scrap_joins_val_good_in_val_bucket():
    rows = [man_row("good_train.png"),
            man_row("good_val.png", split="val"),
            man_row("scrap_val.png", subset="scrap", split="val"),
            man_row("scrap_test.png", subset="scrap", split="test")]
    with tempfile.TemporaryDirectory() as d:
        write_manifest(d, rows)
        man = load_augmented(d)
        buckets = intake.split_rows(man, "forate")
    assert set(buckets["val"].rel_path) == {"good_val.png", "scrap_val.png"}
    assert list(buckets["test"].rel_path) == ["scrap_test.png"]
    assert list(buckets["train"].rel_path) == ["good_train.png"]
    assert list(buckets["gray"].rel_path) == []


def test_scraps_without_val_mark_keep_flowing_to_test():
    rows = [man_row("scrap_test.png", subset="scrap", split="test"),
            man_row("scrap_train_mark.png", subset="scrap", split="train"),
            man_row("scrap_unmarked.png", subset="scrap", split="")]
    with tempfile.TemporaryDirectory() as d:
        write_manifest(d, rows)
        man = load_augmented(d)
        buckets = intake.split_rows(man, "forate")
    assert set(buckets["test"].rel_path) == {"scrap_test.png", "scrap_train_mark.png",
                                             "scrap_unmarked.png"}
    assert list(buckets["val"].rel_path) == []  # only an explicit val mark reroutes


def test_existing_study_manifest_produces_pre_extension_buckets():
    rows = [man_row("good_train.png"),
            man_row("good_train_clipped.png", frame_clipped="True"),
            man_row("good_val.png", split="val"),
            man_row("good_val_clipped.png", split="val", frame_clipped="True"),
            man_row("scrap.png", subset="scrap", split="test"),
            man_row("gray.png", subset="dubbio", split="gray"),
            man_row("qa_excluded.png", in_poc="False"),
            man_row("other_cond.png", condition="non_forate")]
    with tempfile.TemporaryDirectory() as d:
        write_manifest(d, rows)
        man = load_augmented(d)
        buckets = intake.split_rows(man, "forate")
    assert list(buckets["train"].rel_path) == ["good_train.png"]
    assert set(buckets["val"].rel_path) == {"good_val.png", "good_val_clipped.png"}
    assert list(buckets["test"].rel_path) == ["scrap.png"]
    assert list(buckets["gray"].rel_path) == ["gray.png"]
    everywhere = {r for b in buckets.values() for r in b.rel_path}
    assert "good_train_clipped.png" not in everywhere  # frame-clipped: no training-good
    assert "qa_excluded.png" not in everywhere  # in_poc "False" on disk never leaks
    assert "other_cond.png" not in everywhere  # other condition stays out


def test_val_marked_scrap_scored_on_fallback_like_any_val_row():
    rows = [man_row("scrap_val_measured.png", subset="scrap", split="val",
                    crop=(100, 200, 512)),
            man_row("scrap_val_unmeasured.png", subset="scrap", split="val")]
    with tempfile.TemporaryDirectory() as d:
        write_manifest(d, rows)
        man = load_augmented(d)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            buckets = intake.split_rows(man, "forate", crop_rects={"forate": dict(RECT)})
    val_rows = buckets["val"].set_index("rel_path")
    assert val_rows.loc["scrap_val_unmeasured.png", "crop_w"] == RECT["w"]
    assert val_rows.loc["scrap_val_measured.png", "crop_x"] == 100  # own rect untouched
    assert len(caught) == 1
    assert caught[0].category is intake.FallbackCropWarning
    assert "scrap_val_unmeasured.png" in str(caught[0].message)  # val stays scored
