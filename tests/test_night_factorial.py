#!/usr/bin/env python3
"""Night-plan factorial tests (spec "Experiment matrix"): pure unit tests on
the plan-entry helpers, no runs, no GPU (prior art: test_night_block_filter).

The factorial {baseline | gray-split} × {none | geo | geo_photo} runs per
condition at the twins' frozen knobs (sequential 8192×5, no sweep); the
baseline-none cells are the existing night twins (forate c6, non_forate
c4g1024), reused as controls, never re-run. The pins: 5 arms per condition,
10 distinct arm configs in total, one fixed aug_seed feeding every augmented
arm, designs that are the condition's twin config renamed per arm, and the
same-training-set control pairing (augmented arms vs the none arm on their
own training set, the gray none arm vs the twin)."""
import dataclasses

import night_run
from night_run import AUG_SEED, L12, L23

TWIN_DESIGN = {"forate": (768, L12), "non_forate": (1024, L23)}

ARMS = ["H geo", "H geo_photo", "H gray none", "H gray geo", "H gray geo_photo"]


def study_knobs(poc):
    """The three policy knobs an arm is allowed to drift (spec story 30)."""
    return {"augmentation": poc.augmentation, "aug_seed": poc.aug_seed,
            "gray_split": poc.gray_split}


def test_five_arms_per_condition_in_plan_order():
    for cond in ("forate", "non_forate"):
        entries = night_run.factorial_plan(cond)
        assert [label for label, _, _ in entries] == ARMS
        assert all(night_run.block_of(label) == "H" for label, _, _ in entries)


def test_ten_distinct_arm_configs_across_conditions():
    names = [entry["name"] for cond in ("forate", "non_forate")
             for _, _, design in night_run.factorial_plan(cond) for entry in design]
    assert len(names) == 10
    assert len(set(names)) == 10


def test_twins_are_reused_as_controls_not_rerun():
    # the none-baseline cell is the existing night twin: no arm carries the
    # twin's own config name, and the twins' configs are the baseline arms' controls
    arm_names = {entry["name"] for cond in ("forate", "non_forate")
                 for _, _, design in night_run.factorial_plan(cond) for entry in design}
    assert "c6" not in arm_names and "c4g1024" not in arm_names
    controls = night_run.factorial_controls("forate")
    assert set(controls.values()) == {"c6", "c6gray"}


def test_arms_are_frozen_at_the_twin_knobs_8192x5():
    twin_free = {k: v for k, v in dataclasses.asdict(night_run.seq(8192)).items()
                 if k not in study_knobs(night_run.BASE)}
    for cond in ("forate", "non_forate"):
        for _, poc, _ in night_run.factorial_plan(cond):
            assert poc.coreset_size == 8192
            assert poc.coreset_epochs == 5
            assert {k: v for k, v in dataclasses.asdict(poc).items()
                    if k not in study_knobs(poc)} == twin_free


def test_one_fixed_aug_seed_feeds_every_augmented_arm():
    for cond in ("forate", "non_forate"):
        for label, poc, _ in night_run.factorial_plan(cond):
            if poc.augmentation == "none":
                assert poc.aug_seed == 0
            else:
                assert poc.aug_seed == AUG_SEED


def test_arm_pocs_carry_the_label_policy():
    for cond in ("forate", "non_forate"):
        by_label = {label: poc for label, poc, _ in night_run.factorial_plan(cond)}
        assert study_knobs(by_label["H geo"]) == {
            "augmentation": "geo", "aug_seed": AUG_SEED, "gray_split": "none"}
        assert study_knobs(by_label["H geo_photo"]) == {
            "augmentation": "geo_photo", "aug_seed": AUG_SEED, "gray_split": "none"}
        assert study_knobs(by_label["H gray none"]) == {
            "augmentation": "none", "aug_seed": 0, "gray_split": "tag"}
        assert study_knobs(by_label["H gray geo"]) == {
            "augmentation": "geo", "aug_seed": AUG_SEED, "gray_split": "tag"}
        assert study_knobs(by_label["H gray geo_photo"]) == {
            "augmentation": "geo_photo", "aug_seed": AUG_SEED, "gray_split": "tag"}


def test_arm_designs_are_the_condition_twin_renamed_per_arm():
    for cond, (size, layers) in TWIN_DESIGN.items():
        for label, _, design in night_run.factorial_plan(cond):
            assert len(design) == 1
            entry = design[0]
            assert entry["input_size"] == size
            assert tuple(entry["layers"]) == layers
            assert entry["crop"] is True and entry["rotation"] is False
            assert entry["tiling"] is False
            assert entry["name"].startswith({"forate": "c6", "non_forate": "c4g1024"}[cond])


def test_control_pairing_same_training_set_same_knobs():
    assert night_run.factorial_controls("forate") == {
        "c6geo": "c6", "c6geophoto": "c6", "c6gray": "c6",
        "c6graygeo": "c6gray", "c6graygeophoto": "c6gray"}
    assert night_run.factorial_controls("non_forate") == {
        "c4g1024geo": "c4g1024", "c4g1024geophoto": "c4g1024",
        "c4g1024gray": "c4g1024", "c4g1024graygeo": "c4g1024gray",
        "c4g1024graygeophoto": "c4g1024gray"}


def test_select_plan_h_block_needs_the_condition():
    for cond in ("forate", "non_forate"):
        assert night_run.select_plan(night_run.PLAN, "H", cond) == night_run.factorial_plan(cond)
    try:
        night_run.select_plan(night_run.PLAN, "H")
    except SystemExit:
        pass
    else:
        raise AssertionError("the factorial block is per-condition: bare 'H' must be rejected")


def test_select_plan_whole_plan_appends_the_condition_arms():
    for cond in ("forate", "non_forate"):
        assert (night_run.select_plan(night_run.PLAN, None, cond)
                == list(night_run.PLAN) + night_run.factorial_plan(cond))
    # without a condition the whole-plan selection is unchanged
    assert night_run.select_plan(night_run.PLAN, None) == list(night_run.PLAN)


def test_select_plan_existing_blocks_unchanged_by_the_condition_arg():
    assert night_run.select_plan(night_run.PLAN, "G", "forate") == night_run.select_plan(
        night_run.PLAN, "G")
    try:
        night_run.select_plan(night_run.PLAN, "Z", "forate")
    except SystemExit:
        pass
    else:
        raise AssertionError("unknown blocks must still be rejected")
