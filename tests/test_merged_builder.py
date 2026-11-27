#!/usr/bin/env python3
"""Merged-manifest builder tests: CPU only, synthetic framing-augmented
DataFrames built directly in the intake-test row style (no files, no GPU).

Black-box through the builder seam build_merged_manifest(manifest, seed=42)
and the existing split_rows selection that defines its bucket contract. The
fixture is a spec-shaped replica of the verified in-POC data: val-good 263 +
397 in the explicit spec trays, 989 other good (plus one frame-clipped good
per condition that the prep-time rule must keep out of the training bucket),
scraps 177 + 125 in the real condition x defect group sizes, gray 17 + 24;
rel_path carries the source condition (files are never moved). Determinism,
stratification, invariants and the loud count asserts are all exercised;
no internals inspected."""
from pathlib import Path

import pandas as pd

import intake

HEADER = ["filename", "rel_path", "orig_rel_path", "condition", "subset", "defect",
          "all_tags", "tray", "pos", "area", "res_code", "scc", "timestamp",
          "qa_flags", "in_poc", "split", "frame_clipped", "crop_x", "crop_y", "crop_w"]

# The verified in-POC composition the builder's loud asserts pin (map + spec):
# per-condition val-good counts and the condition x defect scrap group sizes.
FORATE_VAL_TRAYS = {"AR230524155335": 150, "AR230505145703": 113}
NON_FORATE_VAL_TRAYS = {"AR230524155335": 80, "AR230613095134": 79, "AR231025104259": 79,
                        "AR231025122859": 79, "AR230524153008": 80}
FORATE_SCRAPS = {"ammaccatura": 59, "bave": 91, "graffio": 27}
NON_FORATE_SCRAPS = {"untagged": 100, "ammaccatura": 18, "graffio": 6, "bave": 1}


def row(rel_path, condition, subset, split, tray, defect="untagged",
        in_poc=True, frame_clipped=False):
    """One framing-augmented manifest row (load_manifest + framing.ensure
    dtype shape: booleans real, crop columns floats, every row measured)."""
    return {"filename": Path(rel_path).name, "rel_path": rel_path,
            "orig_rel_path": f"orig/{rel_path}", "condition": condition,
            "subset": subset, "defect": defect, "all_tags": defect, "tray": tray,
            "pos": "1", "area": "1", "res_code": "OK", "scc": "SC1",
            "timestamp": "2026-11-27T00:00:00", "qa_flags": "", "in_poc": in_poc,
            "split": split, "frame_clipped": frame_clipped,
            "crop_x": 438.0, "crop_y": 174.0, "crop_w": 1696.0}


def replica_manifest():
    """Spec-shaped replica: val-good 263+397 in the explicit trays, 989 other
    good (423 forate + 566 non_forate, plus one frame-clipped good per
    condition), scraps in the real condition x defect group sizes, gray 17+24.
    rel_path carries the source condition; source split marks are the old
    per-condition ones (an old val tray now bound for train included)."""
    rows, n = [], 0

    def add(condition, tray, subset, split, defect="untagged", k=1, clipped=False):
        nonlocal n
        for _ in range(k):
            rows.append(row(f"{condition}/{tray}/{n:05d}.png", condition, subset,
                            split, tray, defect=defect, frame_clipped=clipped))
            n += 1

    for tray, k in FORATE_VAL_TRAYS.items():
        add("forate", tray, "good", "train", k=k)
    add("forate", "TF_OLDVAL", "good", "val", k=25)
    add("forate", "TF_T", "good", "train", k=398)
    add("forate", "TF_CLIP", "good", "train", k=1, clipped=True)
    for defect, k in FORATE_SCRAPS.items():
        add("forate", "TF_S", "scrap", "test", defect=defect, k=k)
    add("forate", "TF_G", "dubbio", "gray", k=17)
    rows.append(row("forate/qa/00001.png", "forate", "good", "train", "TF_QA",
                    in_poc=False))

    for tray, k in NON_FORATE_VAL_TRAYS.items():
        add("non_forate", tray, "good", "train", k=k)
    add("non_forate", "TN_OLDVAL", "good", "val", k=25)
    add("non_forate", "TN_T", "good", "train", k=541)
    add("non_forate", "TN_CLIP", "good", "train", k=1, clipped=True)
    for defect, k in NON_FORATE_SCRAPS.items():
        add("non_forate", "TN_S", "scrap", "test", defect=defect, k=k)
    add("non_forate", "TN_G", "dubbio", "gray", k=24)
    return pd.DataFrame(rows, columns=HEADER)


def test_in_poc_rows_of_both_conditions_copied_as_merged():
    man = replica_manifest()
    snapshot = man.copy()
    merged = intake.build_merged_manifest(man)
    pd.testing.assert_frame_equal(man, snapshot)  # pure: input untouched
    assert len(merged) == 1994  # 989+660 good + 302 scraps + 41 gray + 2 clipped
    assert (merged.condition == "merged").all()
    assert merged.in_poc.all()
    assert set(merged.rel_path) == set(man[man.in_poc].rel_path)  # nothing lost, nothing extra


def test_val_good_is_exactly_the_explicit_trays_others_train():
    merged = intake.build_merged_manifest(replica_manifest())
    good = merged[merged.subset == "good"]
    val_good = good[good.split == "val"]
    per_tray = val_good.tray.value_counts().to_dict()
    assert per_tray == {"AR230524155335": 230,  # 150 forate + 80 non_forate: same tray name,
                        "AR230505145703": 113,  # two studies — selection must be per condition
                        "AR230613095134": 79, "AR231025104259": 79,
                        "AR231025122859": 79, "AR230524153008": 80}
    assert len(val_good) == 660
    in_val_trays = good.tray.isin(set(per_tray))
    assert (good[in_val_trays].split == "val").all()  # a val tray goes to val whole
    assert (good[~in_val_trays].split == "train").all()  # old val marks rewritten too


# The odd-sized-group convention on the real group sizes, worked out by hand
# from the docstring rule (odd groups alternate ceil/floor val shares in
# sorted (condition, defect) order): expected val/test parts per group.
SCRAP_SPLITS = {("forate", "ammaccatura"): (30, 29), ("forate", "bave"): (45, 46),
                ("forate", "graffio"): (14, 13), ("non_forate", "untagged"): (50, 50),
                ("non_forate", "ammaccatura"): (9, 9), ("non_forate", "graffio"): (3, 3),
                ("non_forate", "bave"): (0, 1)}


def test_scraps_split_50_50_stratified_by_condition_and_defect():
    merged = intake.build_merged_manifest(replica_manifest())
    scrap = merged[merged.subset == "scrap"]
    assert len(scrap) == 302
    src_cond = scrap.rel_path.str.split("/").str[0]  # source condition rides in rel_path
    val_total = test_total = 0
    for (cond, defect), (n_val, n_test) in SCRAP_SPLITS.items():
        group = scrap[(src_cond == cond) & (scrap.defect == defect)]
        n = len(group)
        got_val = int((group.split == "val").sum())
        got_test = int((group.split == "test").sum())
        assert got_val == n_val and got_test == n_test  # hand-derived convention
        assert abs(got_val - n / 2) <= 0.5  # each group within half an image of 50/50
        assert got_val + got_test == n  # no scrap lost between the two sets
        if n > 1:
            assert got_val > 0 and got_test > 0  # both sets keep the proportional mix
        val_total, test_total = val_total + got_val, test_total + got_test
    assert val_total == 151 and test_total == 151


def test_borderline_rows_keep_their_gray_mark():
    merged = intake.build_merged_manifest(replica_manifest())
    gray = merged[merged.split == "gray"]
    assert len(gray) == 41
    assert (gray.subset == "dubbio").all()
    assert set(gray.rel_path) == {r for r in replica_manifest().rel_path
                                  if r.split("/")[1].endswith("_G")}  # untouched, both studies


def test_spec_shaped_manifest_yields_spec_bucket_counts():
    merged = intake.build_merged_manifest(replica_manifest())
    buckets = intake.split_rows(merged, "merged")
    assert len(buckets["train"]) == 989  # frame-clipped good excluded, rule unchanged
    val_good = buckets["val"][buckets["val"].subset == "good"]
    val_scrap = buckets["val"][buckets["val"].subset == "scrap"]
    assert len(val_good) == 660 and len(val_scrap) == 151
    assert len(buckets["test"]) == 151 and len(buckets["gray"]) == 41
    clipped = set(replica_manifest()[replica_manifest().frame_clipped].rel_path)
    everywhere = {r for b in buckets.values() for r in b.rel_path}
    assert not clipped & everywhere  # a routing mistake must not hide the clipped rows


def test_off_spec_counts_trip_the_loud_assert():
    man = replica_manifest()
    man = pd.concat([man, pd.DataFrame([row("forate/extra/00001.png", "forate", "good",
                                            "train", "TF_EXTRA")])], ignore_index=True)
    raised = None
    try:
        intake.build_merged_manifest(man)
    except AssertionError as e:  # explicit: mini_pytest.raises can't see a no-raise block
        raised = str(e)
    assert raised is not None, "builder completed on an off-spec manifest"
    assert "counts off spec" in raised
    assert "990" in raised  # the observed count is named, loud


def test_deterministic_at_seed_42_and_seed_drives_the_draw():
    man = replica_manifest()
    a = intake.build_merged_manifest(man)
    b = intake.build_merged_manifest(man)
    pd.testing.assert_frame_equal(a, b)  # same manifest in, same rows out, every time
    pd.testing.assert_frame_equal(a, intake.build_merged_manifest(man, seed=42))
    other = intake.build_merged_manifest(man, seed=7)
    scrap = lambda df: df[df.subset == "scrap"]
    val_a = set(scrap(a)[scrap(a).split == "val"].rel_path)
    val_other = set(scrap(other)[scrap(other).split == "val"].rel_path)
    assert val_a != val_other  # the seed really drives the draw, not the docs
    assert len(val_a) == len(val_other) == 151  # same counts under any seed


def test_framing_columns_pass_through_and_outsiders_stay_out():
    man = pd.concat([replica_manifest(), pd.DataFrame([
        row("altro/good/00001.png", "altro", "good", "train", "TA_1"),  # not one of the studies
        row("non_forate/qa/00001.png", "non_forate", "good", "train", "TN_QA", in_poc=False),
    ])], ignore_index=True)
    merged = intake.build_merged_manifest(man)
    assert list(merged.columns) == HEADER  # column list preserved exactly
    assert not merged.rel_path.str.startswith(("altro/", "non_forate/qa/")).any()
    framing = ["frame_clipped", "crop_x", "crop_y", "crop_w"]
    out = merged.set_index("rel_path")
    src = man.set_index("rel_path")
    pd.testing.assert_frame_equal(out[framing], src.loc[out.index, framing])  # measured crop kept


def test_good_never_straddle_trays_scraps_may():
    merged = intake.build_merged_manifest(replica_manifest())
    good = merged[merged.subset == "good"]
    train_trays = set(good[good.split == "train"].tray)
    val_trays = set(good[good.split == "val"].tray)
    assert not train_trays & val_trays  # no near-duplicate leak train -> val among good
    scrap = merged[merged.subset == "scrap"]
    val_trays_scrap = set(scrap[scrap.split == "val"].tray)
    test_trays = set(scrap[scrap.split == "test"].tray)
    assert val_trays_scrap & test_trays  # scraps straddle: the bank never sees them


def test_bucket_counts_reads_one_split_rows_result():
    buckets = {"train": pd.DataFrame([{"x": 1}, {"x": 2}]),
               "val": pd.DataFrame([{"subset": "good"}, {"subset": "scrap"},
                                    {"subset": "good"}]),
               "test": pd.DataFrame([{"subset": "scrap"}]),
               "gray": pd.DataFrame([{"subset": "dubbio"}])}
    assert intake.bucket_counts(buckets) == {"train_good": 2, "val_good": 2,
                                             "val_anomaly": 1, "test_anomaly": 1,
                                             "gray": 1}


def test_bucket_counts_on_the_builder_output_match_the_spec_pins():
    merged = intake.build_merged_manifest(replica_manifest())
    counts = intake.bucket_counts(intake.split_rows(merged, "merged"))
    assert counts == intake.MERGED_EXPECTED_COUNTS
