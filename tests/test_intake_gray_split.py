#!/usr/bin/env python3
"""Gray-zone tag-split tests: CPU only, a synthetic manifest CSV in a temp
dir.

Black-box through the split_gray_by_tag seam only: the gray bucket rows are
partitioned into (train_additions, holdout, excluded) by the verdict
suffixes re-parsed from the filename stem. The load-bearing nuance is the
write-side canonicalization: canon_tag collapses buono/buona AND dubbia into
"dubbio", so the acceptable rows arrive wearing a doubtful all_tags and the
split must read the filenames, never the canonical column. Deterministic
from the rows alone — no seed, no dataset tree, no GPU, no inspection of
internals."""
import tempfile
from pathlib import Path

import pandas as pd

import intake

# The manifest schema as written by dataset preparation (intake owns this
# list) plus the framing-augmented columns the selection reads on disk.
HEADER = ["filename", "rel_path", "orig_rel_path", "condition", "subset", "defect",
          "all_tags", "tray", "pos", "area", "res_code", "scc", "timestamp",
          "qa_flags", "in_poc", "split", "frame_clipped", "crop_x", "crop_y", "crop_w"]

STEM = "ADRC_AUTO_TrayAR230524155335_Pos7_Area1_ResOK_Scc1_20230524155335"


def rel_of(tag=None):
    """The prepared-tree rel_path of a borderline image with the given
    verdict suffix (None = no verdict token, the scarti-leggeri shape)."""
    name = STEM + (f"_{tag}" if tag else "")
    return f"forate/borderline/{name}.png"


def gray_row(tag=None, defect="untagged", all_tags="untagged", qa_flags=""):
    """One gray-bucket manifest row shaped as dataset preparation writes it:
    the verdict tag rides the filename suffix, all_tags carries its
    canonicalized form (buono/buona AND dubbia all collapse to "dubbio")."""
    rel_path = rel_of(tag)
    return {"filename": Path(rel_path).name, "rel_path": rel_path,
            "orig_rel_path": f"orig/{rel_path}", "condition": "forate",
            "subset": "borderline", "defect": defect, "all_tags": all_tags,
            "tray": "AR230524155335", "pos": "7", "area": "1", "res_code": "OK",
            "scc": "SC1", "timestamp": "2026-11-26T00:00:00", "qa_flags": qa_flags,
            "in_poc": "True", "split": "gray", "frame_clipped": "False",
            "crop_x": "", "crop_y": "", "crop_w": ""}


def gray_bucket(rows):
    """The gray bucket exactly as split_rows produces it from a synthetic
    manifest: load_manifest plus the framing.ensure dtype shape the bucket
    selection reads (frame_clipped bool, crop columns float/NaN)."""
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "poc_output"
        out.mkdir(parents=True)
        pd.DataFrame(list(rows), columns=HEADER).to_csv(out / "manifest.csv", index=False)
        man = intake.load_manifest(d)
        man["frame_clipped"] = man.frame_clipped.astype(str).str.lower() == "true"
        for col in ("crop_x", "crop_y", "crop_w"):
            man[col] = pd.to_numeric(man[col], errors="coerce")
        return intake.split_rows(man, "forate")["gray"]


def test_acceptable_verdicts_join_train_even_when_all_tags_says_dubbio():
    gray = gray_bucket([
        gray_row("buono", all_tags="dubbio", qa_flags="gray_tag"),
        gray_row("buona", all_tags="dubbio", qa_flags="gray_tag"),
        gray_row("accettabile", all_tags="accettabile", qa_flags="gray_tag"),
    ])
    train, holdout, excluded = intake.split_gray_by_tag(gray)
    assert list(train.rel_path) == [rel_of("buono"), rel_of("buona"), rel_of("accettabile")]
    assert list(holdout.rel_path) == []
    assert list(excluded.rel_path) == []


def test_ammaccatura_rows_join_neither_side_and_stay_reportable():
    gray = gray_bucket([
        gray_row("ammaccatura", defect="ammaccatura", all_tags="ammaccatura",
                 qa_flags="defect_tagged_in_good"),
        gray_row("buono", all_tags="dubbio", qa_flags="gray_tag"),
        gray_row(None, defect="ammaccatura", all_tags="ammaccatura"),
        gray_row("dubbio", all_tags="dubbio", qa_flags="gray_tag"),
    ])
    train, holdout, excluded = intake.split_gray_by_tag(gray)
    assert list(train.rel_path) == [rel_of("buono")]
    assert list(holdout.rel_path) == [rel_of("dubbio")]
    assert list(excluded.rel_path) == [rel_of("ammaccatura"), rel_of(None)]
    assert list(excluded.defect) == ["ammaccatura", "ammaccatura"]  # QA finding: identities
    assert "defect_tagged_in_good" in next(iter(excluded.qa_flags))
    everywhere = list(train.rel_path) + list(holdout.rel_path) + list(excluded.rel_path)
    assert sorted(everywhere) == sorted(gray.rel_path)  # partition covers every row


def test_expected_partition_asserted_as_data_for_every_verdict_class():
    gray = gray_bucket([
        gray_row("buono", all_tags="dubbio", qa_flags="gray_tag"),
        gray_row("buona", all_tags="dubbio", qa_flags="gray_tag"),
        gray_row("accettabile", all_tags="accettabile", qa_flags="gray_tag"),
        gray_row("dubbio", all_tags="dubbio", qa_flags="gray_tag"),
        gray_row("dubbia", all_tags="dubbio", qa_flags="gray_tag"),
        gray_row("sporco", all_tags="sporco", qa_flags="gray_tag"),
        gray_row(None),
        gray_row("ammaccatura", defect="ammaccatura", all_tags="ammaccatura",
                 qa_flags="defect_tagged_in_good"),
    ])
    train, holdout, excluded = intake.split_gray_by_tag(gray)
    assert list(train.rel_path) == [rel_of("buono"), rel_of("buona"), rel_of("accettabile")]
    assert list(holdout.rel_path) == [rel_of("dubbio"), rel_of("dubbia"), rel_of("sporco"),
                                      rel_of(None)]
    assert list(excluded.rel_path) == [rel_of("ammaccatura")]


def test_split_is_deterministic_and_leaves_the_input_untouched():
    gray = gray_bucket([
        gray_row("buono", all_tags="dubbio", qa_flags="gray_tag"),
        gray_row("dubbio", all_tags="dubbio", qa_flags="gray_tag"),
        gray_row("ammaccatura", defect="ammaccatura", all_tags="ammaccatura",
                 qa_flags="defect_tagged_in_good"),
    ])
    before = gray.copy()
    first = intake.split_gray_by_tag(gray)
    second = intake.split_gray_by_tag(gray)
    for a, b in zip(first, second):
        assert list(a.rel_path) == list(b.rel_path)  # same rows, same partition
    assert list(gray.rel_path) == list(before.rel_path)  # input row set unchanged
    assert (gray.all_tags == before.all_tags).all()  # input columns unchanged
    assert list(first[0].rel_path) == [rel_of("buono")]
    first[0].loc[first[0].index[0], "all_tags"] = "mutated"  # copies, safe to mutate
    assert gray.loc[gray.rel_path == rel_of("buono"), "all_tags"].item() == "dubbio"


def test_verdict_prefix_variants_read_the_canonical_grammar():
    # the verdict classes go through the read-side canon_tag, not a parallel
    # startswith encoding: a prefix form of the same verdict classifies alike
    gray = gray_bucket([
        gray_row("ammacca", defect="ammaccatura", all_tags="ammaccatura"),
        gray_row("dubbia", all_tags="dubbio", qa_flags="gray_tag"),
        gray_row("buona", all_tags="dubbio", qa_flags="gray_tag"),
    ])
    train, holdout, excluded = intake.split_gray_by_tag(gray)
    assert list(excluded.rel_path) == [rel_of("ammacca")]
    assert list(train.rel_path) == [rel_of("buona")]
    assert list(holdout.rel_path) == [rel_of("dubbia")]


def test_empty_gray_bucket_partitions_into_three_empty_frames():
    gray = gray_bucket([])
    train, holdout, excluded = intake.split_gray_by_tag(gray)
    for frame in (train, holdout, excluded):
        assert list(frame.rel_path) == []
        assert list(frame.columns) == list(gray.columns)
