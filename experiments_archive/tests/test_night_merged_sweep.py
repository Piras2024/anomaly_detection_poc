#!/usr/bin/env python3
"""Merged-sweep plan tests (block M): CPU only, pure plan helpers, no runs,
no GPU (prior art: test_night_block_filter, test_night_factorial).

The merged pseudo-condition is a derived manifest (intake.build_merged_manifest),
not a twin condition: block M runs only as merged:M, its entries never enter
the factorial machinery (no twin -> no verdict), and every design keeps the
merged notebook's contract (rotation off, no tiling, crop on)."""
import intake
import night_run
from night_run import AUG_SEED, L23


def test_merged_plan_is_a_small_frozen_knob_sweep():
    entries = night_run.merged_plan()
    assert [night_run.block_of(label) for label, _, _ in entries] == ["M"] * 6
    labels = [label for label, _, _ in entries]
    assert labels == ["M seq4k e10", "M seq8k", "M seq8k L23",
                      "M seq8k 1696", "M seq8k geo", "M seq8k geo_photo"]
    for _, poc, design in entries:
        # frozen night knobs everywhere else (the merged notebook's discipline
        # answer: one seeded process, sequential 8192x5 unless the arm sweeps
        # it — sequential-only by construction since the FPS retirement)
        assert poc.crop_margin_px == night_run.POC.crop_margin_px
        assert poc.coreset_epochs in (5, 10)
        assert design[0]["rotation"] is False and design[0]["tiling"] is False
        assert design[0]["crop"] is True


def test_merged_plan_sweeps_one_knob_at_a_time():
    entries = night_run.merged_plan()
    base = entries[1]  # M seq8k: the 1024/L12 reference at the study knobs
    assert (entries[0][1].coreset_size, entries[0][1].coreset_epochs) == (4096, 10)
    assert entries[0][2] == base[2]
    # layers arm: same knobs, L23 design renamed
    assert entries[2][1] == base[1]
    assert entries[2][2][0]["layers"] == L23 and entries[2][2][0]["name"] != base[2][0]["name"]
    # resolution arm: same knobs, the notebook's 1696 design
    assert entries[3][1] == base[1]
    assert entries[3][2][0]["input_size"] == 1696
    # augmentation arms: the only policy drift, the study's fixed seed, the
    # full aug pair (symmetric with the H block)
    for i, augmentation in ((4, "geo"), (5, "geo_photo")):
        assert (entries[i][1].augmentation, entries[i][1].aug_seed) == (
            augmentation, AUG_SEED)
        assert entries[i][1].gray_split == "none"
        assert entries[i][2] == base[2]


def test_select_plan_merged_block_demands_the_merged_condition():
    assert (night_run.select_plan(night_run.PLAN, "M", intake.MERGED_CONDITION)
            == night_run.merged_plan())
    for cond in (None, "forate", "non_forate"):
        try:
            night_run.select_plan(night_run.PLAN, "M", cond)
        except SystemExit as err:
            assert f"{intake.MERGED_CONDITION}:M" in str(err)
        else:
            raise AssertionError("block M must run on the merged condition only")


def test_merged_condition_has_no_factorial_and_no_default_plan():
    # no twin -> no factorial arms; the bare condition must point at merged:M
    try:
        night_run.select_plan(night_run.PLAN, None, intake.MERGED_CONDITION)
    except SystemExit as err:
        assert "merged" in str(err)
    else:
        raise AssertionError("the merged condition must not run the twin plan")


def test_merged_block_never_enters_the_verdict_machinery():
    # the acceptance verdict is the twins' factorial: block M on the merged
    # condition must be skipped by main()'s verdict gate
    verdict_blocks = (None, night_run.FACTORIAL_BLOCK, night_run.FACTORIAL_TOPPCT_BLOCK)
    assert night_run.MERGED_BLOCK not in verdict_blocks
