#!/usr/bin/env python3
"""Image draw tests: CPU only, synthetic framing-augmented DataFrames
in the test_split_resplit fixture style (no files, no GPU) — the direct twin
of that module, the unit of randomization the only difference.

Black-box through the per-image seam resplit_good_per_image(manifest,
condition, seed, val_frac), verified through the split_rows selection the
runner consumes. The fixture is the same spec-shaped replica of the verified
in-POC data at the real pinned counts — forate 4 good trays 50/187/213/236
= 686, non_forate 9 good trays 2/3/35/51/70/138/208/217/239 = 963, one
frame-clipped good per condition counted in exactly as prep counted them;
scraps forate ammaccatura 59 / bave 91 / graffio 27 = 177, non_forate
untagged 100 / ammaccatura 18 / graffio 6 / bave 1 = 125, all split=test;
gray 17 + 24; one qa-excluded row per condition. The draw under test is one
seeded permutation of the condition's good rows (sorted by rel_path first,
so the input's row order cannot leak into it), the first round(n_good *
val_frac) marked val at VAL_FRAC = 213/686 — the on-disk ratio the notebook
derives, 473 train / 213 val marks. Trays may straddle train and val: the
broken whole-tray invariant is the feature. No internals inspected."""
from pathlib import Path

import pandas as pd

import intake

VAL_FRAC = 213 / 686  # n_val_good_on_disk / n_good_on_disk for forate

HEADER = ["filename", "rel_path", "orig_rel_path", "condition", "subset", "defect",
          "all_tags", "tray", "pos", "area", "res_code", "scc", "timestamp",
          "qa_flags", "in_poc", "split", "frame_clipped", "crop_x", "crop_y", "crop_w"]

# The verified good-tray structure per condition (sizes = the pinned counts),
# in the replica's first-appearance order, plus today's historical val trays.
FORATE_GOOD = {"F_A": 50, "F_B": 187, "AR230524155335": 213, "F_D": 236}
FORATE_HIST_VAL = {"AR230524155335"}
NON_FORATE_GOOD = {"N_A": 2, "N_B": 3, "N_C": 35, "N_D": 51, "N_E": 70,
                   "N_F": 138, "N_G": 208, "N_H": 217, "N_I": 239}
NON_FORATE_HIST_VAL = {"N_A", "N_D", "N_E", "N_I"}  # 2+51+70+239 = 362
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
    """Spec-shaped replica of the two real conditions at the pinned counts;
    good split marks are today's assignment (historical val trays marked val,
    every other good train). The frame-clipped good rides in forate F_D and
    non_forate N_H."""
    rows, n = [], 0

    def add(condition, tray, subset, split, defect="untagged", k=1, clipped=0):
        nonlocal n
        for i in range(k):
            rows.append(row(f"{condition}/{tray}/{n:05d}.png", condition, subset,
                            split, tray, defect=defect, frame_clipped=i < clipped))
            n += 1

    for tray, k in FORATE_GOOD.items():
        split = "val" if tray in FORATE_HIST_VAL else "train"
        add("forate", tray, "good", split, k=k, clipped=1 if tray == "F_D" else 0)
    for defect, k in FORATE_SCRAPS.items():
        add("forate", "F_SCRAP", "scrap", "test", defect=defect, k=k)
    add("forate", "F_GRAY", "dubbio", "gray", k=17)
    rows.append(row("forate/qa/00001.png", "forate", "good", "excluded", "F_QA",
                    in_poc=False))

    for tray, k in NON_FORATE_GOOD.items():
        split = "val" if tray in NON_FORATE_HIST_VAL else "train"
        add("non_forate", tray, "good", split, k=k, clipped=1 if tray == "N_H" else 0)
    for defect, k in NON_FORATE_SCRAPS.items():
        add("non_forate", "N_SCRAP", "scrap", "test", defect=defect, k=k)
    add("non_forate", "N_GRAY", "dubbio", "gray", k=24)
    rows.append(row("non_forate/qa/00001.png", "non_forate", "good", "excluded",
                    "N_QA", in_poc=False))
    return pd.DataFrame(rows, columns=HEADER)


def tiny_good_manifest(condition, tray_sizes):
    """A minimal single-condition manifest, good rows only: for the guard
    case, where the pinned counts must not bind."""
    rows, n = [], 0
    for tray, k in tray_sizes.items():
        for _ in range(k):
            rows.append(row(f"{condition}/{tray}/{n:05d}.png", condition,
                            "good", "train", tray))
            n += 1
    return pd.DataFrame(rows, columns=HEADER)


def good_marks(manifest, condition):
    """A manifest's split marks for one condition's good rows, indexed by
    rel_path: the per-image assignment identity (the twin's val-tray set has
    no per-image meaning)."""
    good = manifest[(manifest.condition == condition) & (manifest.subset == "good")]
    return good.set_index("rel_path").split.sort_index()


def clipped_good(manifest, condition):
    """The frame-clipped good rows of one condition (exactly one per
    condition in the replica)."""
    return manifest[manifest.frame_clipped & (manifest.condition == condition)]


def test_same_seed_same_split_and_input_untouched():
    man = replica_manifest()
    snapshot = man.copy()
    a = intake.resplit_good_per_image(man, "forate", 1, VAL_FRAC)
    b = intake.resplit_good_per_image(man, "forate", 1, VAL_FRAC)
    pd.testing.assert_frame_equal(a, b)  # same manifest in, same rows out
    pd.testing.assert_frame_equal(man, snapshot)  # pure: input untouched
    assert a is not man  # a copy, not the input object
    other = intake.resplit_good_per_image(man, "non_forate", 1, VAL_FRAC)
    pd.testing.assert_frame_equal(other,
                                  intake.resplit_good_per_image(man, "non_forate", 1, VAL_FRAC))


def test_per_image_unit_rows_of_one_tray_straddle():
    man = replica_manifest()
    for cond in ("forate", "non_forate"):
        resplit = intake.resplit_good_per_image(man, cond, 1, VAL_FRAC)
        good = resplit[(resplit.condition == cond) & resplit.in_poc
                       & (resplit.subset == "good")]
        assert (good.groupby("tray").split.nunique() > 1).any()  # one mark per tray is gone
        buckets = intake.split_rows(resplit, cond)  # the runner's selection
        assert set(buckets["train"].tray) & set(buckets["val"].tray)  # both sides, same tray


def test_size_conservation_at_the_on_disk_ratio():
    man = replica_manifest()
    for seed in (1, 42):
        resplit = intake.resplit_good_per_image(man, "forate", seed, 213 / 686)
        good = resplit[(resplit.condition == "forate") & resplit.in_poc
                       & (resplit.subset == "good")]
        assert len(good) == 686  # the frame-clipped good counted in, as prep counted it
        assert (good.split == "val").sum() == 213  # round(686 * 213/686), exact at the ratio
        assert (good.split == "train").sum() == 473


def test_no_scrap_ever_moves_to_val():
    man = replica_manifest()
    scrap = man.subset == "scrap"
    for cond in ("forate", "non_forate"):
        for seed in (1, 2, 3, 42):
            resplit = intake.resplit_good_per_image(man, cond, seed, VAL_FRAC)
            assert (resplit.loc[scrap, "split"].to_numpy()
                    == man.loc[scrap, "split"].to_numpy()).all()  # marks identical
            buckets = intake.split_rows(resplit, cond)
            assert not (buckets["val"].subset == "scrap").any()


def test_gray_and_excluded_rows_untouched():
    man = replica_manifest()
    passthrough = (man.split == "gray") | (man.split == "excluded")
    for cond in ("forate", "non_forate"):
        for seed in (1, 2, 3, 42):
            resplit = intake.resplit_good_per_image(man, cond, seed, VAL_FRAC)
            pd.testing.assert_frame_equal(resplit[passthrough], man[passthrough])  # every column


def test_in_poc_good_outside_train_val_passes_through_undrawn():
    man = tiny_good_manifest("piccola", {"G_A": 30, "G_B": 30})
    straggler = row("piccola/G_QA/00060.png", "piccola", "good", "excluded", "G_QA")
    man = pd.concat([man, pd.DataFrame([straggler])], ignore_index=True)
    resplit = intake.resplit_good_per_image(man, "piccola", 1, 0.9)
    picked = resplit[resplit.rel_path == "piccola/G_QA/00060.png"]
    pd.testing.assert_frame_equal(
        picked, man[man.rel_path == "piccola/G_QA/00060.png"])  # every column, untouched
    good = resplit[resplit.in_poc & (resplit.subset == "good")]
    assert (good.split == "val").sum() == 54  # round(60 * 0.9): the straggler not counted


def test_conservation_rows_columns_and_only_condition_good_changed():
    man = replica_manifest()
    for cond, pinned in (("forate", 686), ("non_forate", 963)):
        resplit = intake.resplit_good_per_image(man, cond, 1, VAL_FRAC)
        assert len(resplit) == len(man)  # nothing created, nothing lost
        assert list(resplit.columns) == HEADER  # column list preserved exactly
        assert set(resplit.rel_path) == set(man.rel_path)
        good = resplit[(resplit.condition == cond) & resplit.in_poc
                       & (resplit.subset == "good")]
        assert len(good) == pinned == intake.RESPLIT_GOOD_COUNTS[cond]
        assert set(good.split) <= {"val", "train"}  # good rewritten to val/train
        assert (good.split == "val").sum() > 0 and (good.split == "train").sum() > 0
        untouched = ~((resplit.condition == cond) & resplit.in_poc
                      & (resplit.subset == "good"))
        assert (resplit.loc[untouched, "split"].to_numpy()
                == man.loc[untouched, "split"].to_numpy()).all()
    # the other condition's rows — its good included — pass through untouched
    resplit = intake.resplit_good_per_image(man, "forate", 1, VAL_FRAC)
    other = resplit.condition == "non_forate"
    assert (resplit.loc[other, "split"].to_numpy()
            == man.loc[other, "split"].to_numpy()).all()


def test_frame_clipped_good_ride_the_draw_and_never_reach_training():
    man = replica_manifest()
    for cond in ("forate", "non_forate"):
        for seed in (1, 2, 3, 42):
            resplit = intake.resplit_good_per_image(man, cond, seed, VAL_FRAC)
            buckets = intake.split_rows(resplit, cond)
            assert not buckets["train"].frame_clipped.any()  # exclusion survives downstream
            assert clipped_good(resplit, cond).split.isin(("train", "val")).all()  # drawn like the rest
    # the clipped good is a drawable row: some seed draws it to val (split_rows
    # keeps it there), some seed leaves it on train (dropped from every bucket)
    val_seed = next(s for s in range(1, 21)
                    if (clipped_good(intake.resplit_good_per_image(man, "forate", s, VAL_FRAC),
                                     "forate").split == "val").any())
    buckets = intake.split_rows(
        intake.resplit_good_per_image(man, "forate", val_seed, VAL_FRAC), "forate")
    assert len(buckets["val"][buckets["val"].frame_clipped]) == 1
    train_seed = next(s for s in range(1, 21)
                      if (clipped_good(intake.resplit_good_per_image(man, "forate", s, VAL_FRAC),
                                       "forate").split == "train").all())
    resplit = intake.resplit_good_per_image(man, "forate", train_seed, VAL_FRAC)
    buckets = intake.split_rows(resplit, "forate")
    everywhere = {r for b in buckets.values() for r in b.rel_path}
    assert set(clipped_good(resplit, "forate").rel_path).isdisjoint(everywhere)


def test_val_good_below_50_raises():
    man = tiny_good_manifest("piccola", {"G_A": 30, "G_B": 30})
    # val_frac 0.1: round(60 * 0.1) = 6 val-good, under the floor
    raised = None
    try:
        intake.resplit_good_per_image(man, "piccola", 1, 0.1)
    except AssertionError as e:  # explicit: mini_pytest.raises can't see a no-raise block
        raised = str(e)
    assert raised is not None, "image draw completed below the val-good floor"
    assert "6" in raised and "50" in raised  # observed count and minimum, loud
    intake.resplit_good_per_image(man, "piccola", 1, 0.9)  # round(54): above the floor, no raise


def test_off_spec_good_count_trips_the_pinned_assert():
    man = pd.concat([replica_manifest(), pd.DataFrame([
        row("forate/F_X/99999.png", "forate", "good", "train", "F_X")])],
        ignore_index=True)
    raised = None
    try:
        intake.resplit_good_per_image(man, "forate", 1, VAL_FRAC)
    except AssertionError as e:  # explicit: mini_pytest.raises can't see a no-raise block
        raised = str(e)
    assert raised is not None, "image draw completed on an off-spec manifest"
    assert "687" in raised  # the observed count is named, loud
    intake.resplit_good_per_image(man, "non_forate", 1, VAL_FRAC)  # the pin is per condition


def test_shuffled_input_rows_draw_identically():
    man = replica_manifest()
    shuffled = man.sample(frac=1, random_state=7).reset_index(drop=True)
    for cond in ("forate", "non_forate"):
        a = intake.resplit_good_per_image(man, cond, 42, VAL_FRAC)
        b = intake.resplit_good_per_image(shuffled, cond, 42, VAL_FRAC)
        pd.testing.assert_series_equal(good_marks(a, cond), good_marks(b, cond))
