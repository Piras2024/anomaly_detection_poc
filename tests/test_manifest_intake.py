#!/usr/bin/env python3
"""Manifest-intake tests: CPU only, a synthetic manifest CSV in a temp dir.

Black-box through the two intake seams only: load_manifest (sentinel-
preserving read, in_poc re-parse, schema validation) and split_rows (the
study's train/val/test/gray selection plus the condition-fixed fallback crop
with its named warning). The fixture reproduces the framing-augmented dtype
shape split_rows' documented input has (frame_clipped bool, crop columns
float/NaN); no GPU, no dataset tree, no inspection of internals."""
import tempfile
import warnings
from pathlib import Path

import pandas as pd

import intake

try:
    from pytest import raises
except ModuleNotFoundError:
    from mini_pytest import raises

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


def write_manifest(root, rows, drop=()):
    out = Path(root) / "poc_output"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(list(rows), columns=HEADER)
    if drop:
        df = df.drop(columns=list(drop))
    df.to_csv(out / "manifest.csv", index=False)


def load_augmented(root):
    """load_manifest plus the framing.ensure dtype shape (frame_clipped bool,
    crop columns float with NaN): split_rows' documented input is the
    framing-augmented manifest, so the fixture reproduces it black-box."""
    man = intake.load_manifest(root)
    man["frame_clipped"] = man.frame_clipped.astype(str).str.lower() == "true"
    for col in ("crop_x", "crop_y", "crop_w"):
        man[col] = pd.to_numeric(man[col], errors="coerce")
    return man


def test_in_poc_loads_as_real_booleans():
    with tempfile.TemporaryDirectory() as d:
        write_manifest(d, [man_row("good_train.png", in_poc="True"),
                           man_row("qa_excluded.png", subset="good", split="train",
                                   in_poc="False")])
        man = load_augmented(d)
    assert man.in_poc.dtype == bool
    by_path = man.set_index("rel_path").in_poc
    assert by_path["good_train.png"].item() is True
    assert by_path["qa_excluded.png"].item() is False  # "False" never truthy


def test_bucket_membership_exact_including_frame_clipped_exclusion():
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
    assert set(buckets) == {"train", "val", "test", "gray"}
    assert list(buckets["train"].rel_path) == ["good_train.png"]
    assert set(buckets["val"].rel_path) == {"good_val.png", "good_val_clipped.png"}
    assert list(buckets["test"].rel_path) == ["scrap.png"]
    assert list(buckets["gray"].rel_path) == ["gray.png"]
    everywhere = {r for b in buckets.values() for r in b.rel_path}
    assert "good_train_clipped.png" not in everywhere  # frame-clipped: no training-good
    assert "qa_excluded.png" not in everywhere  # in_poc "False" on disk never leaks
    assert "other_cond.png" not in everywhere  # other condition stays out


def test_missing_required_column_raises_naming_it():
    with tempfile.TemporaryDirectory() as d:
        write_manifest(d, [man_row("good_train.png")], drop=("subset", "res_code"))
        with raises(ValueError, match="subset") as e:
            intake.load_manifest(d)
        assert "res_code" in str(e.value)


def test_fallback_fills_unmeasured_row_from_condition_rect_and_warns():
    rows = [man_row("measured.png", subset="scrap", split="test", crop=(100, 200, 512)),
            man_row("unmeasured.png", subset="scrap", split="test")]
    with tempfile.TemporaryDirectory() as d:
        write_manifest(d, rows)
        man = load_augmented(d)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            buckets = intake.split_rows(man, "forate", crop_rects={"forate": dict(RECT)})
    test_rows = buckets["test"].set_index("rel_path")
    assert test_rows.loc["unmeasured.png", "crop_x"] == RECT["x"]
    assert test_rows.loc["unmeasured.png", "crop_y"] == RECT["y"]
    assert test_rows.loc["unmeasured.png", "crop_w"] == RECT["w"]
    assert test_rows.loc["measured.png", "crop_x"] == 100  # own rect untouched
    for b in buckets.values():
        assert not b.crop_w.isna().any()  # the defensive assert holds
    assert len(caught) == 1
    assert caught[0].category is intake.FallbackCropWarning
    assert issubclass(intake.FallbackCropWarning, UserWarning)
    assert "unmeasured.png" in str(caught[0].message)  # the warning names the image
    assert "forate" in str(caught[0].message)  # labeled per condition
    assert "will be scored on the condition-fixed fallback crop" in str(caught[0].message)


def test_fallback_warning_names_scored_rows_not_train_rows():
    rows = [man_row("unmeasured_train.png"),
            man_row("unmeasured_val.png", split="val"),
            man_row("unmeasured_test.png", subset="scrap", split="test"),
            man_row("unmeasured_gray.png", subset="dubbio", split="gray"),
            man_row("measured_test.png", subset="scrap", split="test", crop=(100, 200, 512))]
    with tempfile.TemporaryDirectory() as d:
        write_manifest(d, rows)
        man = load_augmented(d)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            buckets = intake.split_rows(man, "forate", crop_rects={"forate": dict(RECT)})
    assert len(caught) == 1
    assert caught[0].category is intake.FallbackCropWarning
    message = str(caught[0].message)
    assert "unmeasured_val.png" in message  # scored buckets: named
    assert "unmeasured_test.png" in message
    assert "unmeasured_gray.png" in message
    assert "unmeasured_train.png" not in message  # train is fit on, never scored
    train_rows = buckets["train"].set_index("rel_path")
    assert train_rows.loc["unmeasured_train.png", "crop_w"] == RECT["w"]  # fill still covers train
    for b in buckets.values():
        assert not b.crop_w.isna().any()  # the defensive assert keeps covering every bucket


def test_fallback_warning_silent_when_only_train_rows_unmeasured():
    with tempfile.TemporaryDirectory() as d:
        write_manifest(d, [man_row("unmeasured_train.png"),
                           man_row("measured_val.png", split="val", crop=(1, 2, 3))])
        man = load_augmented(d)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            buckets = intake.split_rows(man, "forate", crop_rects={"forate": dict(RECT)})
    assert not caught  # nothing scored on the fallback: no warning
    train_rows = buckets["train"].set_index("rel_path")
    assert train_rows.loc["unmeasured_train.png", "crop_w"] == RECT["w"]  # fill unchanged


def test_no_rects_rows_pass_through_untouched():
    rows = [man_row("unmeasured.png", subset="scrap", split="test"),
            man_row("good_train.png")]
    with tempfile.TemporaryDirectory() as d:
        write_manifest(d, rows)
        man = load_augmented(d)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            buckets = intake.split_rows(man, "forate")  # crop_rects=None
    test_rows = buckets["test"].set_index("rel_path")
    assert pd.isna(test_rows.loc["unmeasured.png", "crop_x"])
    assert pd.isna(test_rows.loc["unmeasured.png", "crop_w"])  # no fill, no assert
    assert list(buckets["train"].rel_path) == ["good_train.png"]
    assert not caught  # no warning


def test_returned_rows_are_copies_safe_to_mutate():
    with tempfile.TemporaryDirectory() as d:
        write_manifest(d, [man_row("good_train.png")])
        man = load_augmented(d)
        buckets = intake.split_rows(man, "forate")
        buckets["train"].loc[buckets["train"].index[0], "subset"] = "mutated"
    assert man.loc[man.rel_path == "good_train.png", "subset"].item() == "good"
