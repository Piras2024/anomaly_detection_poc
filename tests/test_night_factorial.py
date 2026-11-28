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
import json
import tempfile
from pathlib import Path

from test_acceptance_verdict import control, metrics

import night_run
from night_run import AUG_SEED, L12, L23

TWIN_DESIGN = {"forate": (768, L12), "non_forate": (1024, L23)}

ARMS = ["H geo", "H geo_photo", "H gray none", "H gray geo", "H gray geo_photo"]


def study_knobs(poc):
    """The three policy knobs an arm is allowed to drift (spec story 30)."""
    return {"augmentation": poc.augmentation, "aug_seed": poc.aug_seed,
            "gray_split": poc.gray_split}


def pair_metrics():
    """Metrics for the six forate runs a verdict judges, in the runner's
    metrics.json shape: the reused twin (c6), the gray none arm (c6gray) and
    the four augmented arms — 'H geo' the only passing one (the twin's tails
    are strictly above metrics()'s; the other arms fail a gate or a tail)."""
    return {"c6": control(),                          # the reused twin: control of the baseline arms
            "c6gray": control(auroc=0.93),            # gray none: fails the AUROC gate vs the twin
            "c6geo": metrics(),                       # the passer
            "c6geophoto": control(val_good_p99=16.5),  # tail not below the twin
            "c6graygeo": control(val_good_max=22.5),   # tail not below c6gray
            "c6graygeophoto": control(auroc=0.5)}      # fails the gate vs c6gray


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
                == list(night_run.PLAN) + night_run.factorial_plan(cond)
                + night_run.factorial_toppct_plan(cond)
                + night_run.factorial_9nn_plan(cond))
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


def test_condition_verdict_judges_each_arm_against_its_control():
    m = pair_metrics()
    v = night_run.condition_verdict("forate", m)
    assert list(v["verdicts"]) == ARMS
    geo = v["verdicts"]["H geo"]
    assert geo["accepted"] is True
    assert geo["study"] == {"augmentation": "geo", "aug_seed": AUG_SEED,
                            "gray_split": "none"}
    # the gray augmented arms are judged against the gray none arm, not the twin
    assert (v["verdicts"]["H gray geo"]["tail"]["val_good_p99"]["control"]
            == m["c6gray"]["val_good_p99"])
    assert v["condition"] == "forate"
    assert v["winner"] == "H geo"


def test_condition_verdict_with_no_passing_arm_has_no_winner():
    m = pair_metrics()
    m["c6geo"] = control(auroc=0.5)  # the only passer now fails the gate
    v = night_run.condition_verdict("forate", m)
    assert v["winner"] is None
    assert all(not verdict["accepted"] for verdict in v["verdicts"].values())


def test_condition_verdict_names_missing_run_metrics():
    m = pair_metrics()
    del m["c6graygeophoto"]
    try:
        night_run.condition_verdict("forate", m)
    except ValueError as err:
        assert "c6graygeophoto" in str(err)
    else:
        raise AssertionError("missing arm metrics must raise loudly")


def test_policy_knobs_is_the_one_named_triple():
    # the (augmentation, aug_seed, gray_split) triple has a single name: the
    # verdict's per-arm study dict and the night summary key list quote it
    assert night_run.POLICY_KNOBS == ("augmentation", "aug_seed", "gray_split")


def test_flip_config_is_one_step_from_the_verdict():
    v = night_run.condition_verdict("forate", pair_metrics())
    flipped = night_run.flip_config(v)
    assert isinstance(flipped, night_run.PocConfig)
    assert (flipped.augmentation, flipped.aug_seed, flipped.gray_split) == (
        "geo", AUG_SEED, "none")
    # exactly the three policy knobs flip; the night knobs stand
    assert flipped.crop_margin_px == night_run.BASE.crop_margin_px
    assert flipped.coreset_size == night_run.BASE.coreset_size


def test_flip_config_on_a_custom_base_flips_only_the_policy():
    v = night_run.condition_verdict("forate", pair_metrics())
    day = dataclasses.replace(night_run.BASE, crop_margin_px=220)
    flipped = night_run.flip_config(v, base=day)
    assert flipped.crop_margin_px == 220
    assert flipped.augmentation == "geo"


def test_no_passing_arm_changes_nothing():
    m = pair_metrics()
    m["c6geo"] = control(auroc=0.5)
    v = night_run.condition_verdict("forate", m)
    assert night_run.flip_config(v) == night_run.BASE
    day = dataclasses.replace(night_run.BASE, crop_margin_px=220)
    assert night_run.flip_config(v, base=day) == day


def test_gray_split_winner_flips_gray_split_too():
    m = pair_metrics()
    m["c6geo"] = control(auroc=0.5)          # the baseline geo arm fails its gate
    m["c6graygeo"] = metrics(auroc=0.951)    # the gray geo arm beats c6gray on every tail
    v = night_run.condition_verdict("forate", m)
    assert v["winner"] == "H gray geo"
    flipped = night_run.flip_config(v)
    assert (flipped.augmentation, flipped.aug_seed, flipped.gray_split) == (
        "geo", AUG_SEED, "tag")


def test_format_flip_reports_the_winning_arm_and_knobs():
    v = night_run.condition_verdict("forate", pair_metrics())
    line = night_run.format_flip("forate", v)
    assert "H geo" in line
    assert str(AUG_SEED) in line and "geo" in line


def test_format_flip_without_winner_reports_unchanged_defaults():
    m = pair_metrics()
    m["c6geo"] = control(auroc=0.5)
    line = night_run.format_flip("forate", night_run.condition_verdict("forate", m))
    assert "unchanged" in line


def write_run(runs_dir, stamp, condition, config, metrics_dict, score_pool=None,
              patch_num_neighbors=None):
    d = Path(runs_dir) / f"{stamp}_{condition}_{config}"
    d.mkdir(parents=True)
    with open(d / "metrics.json", "w") as f:
        json.dump(metrics_dict, f)
    poc = {}
    if score_pool is not None:
        poc["score_pool"] = score_pool
    if patch_num_neighbors is not None:
        poc["patch_num_neighbors"] = patch_num_neighbors
    if poc:
        with open(d / "config.json", "w") as f:
            json.dump({"poc": poc}, f)


def test_run_metrics_reads_the_newest_run_dir():
    with tempfile.TemporaryDirectory() as d:
        write_run(d, "20260101_000001", "forate", "c6geo", {"auroc": 0.9})
        write_run(d, "20260102_000002", "forate", "c6geo", {"auroc": 0.97})
        assert night_run.run_metrics("forate", "c6geo", d)["auroc"] == 0.97


def test_condition_verdict_from_runs_judges_the_runs_on_disk():
    with tempfile.TemporaryDirectory() as d:
        m = pair_metrics()
        for config, metrics_dict in m.items():
            write_run(d, "20260101_000001", "forate", config, metrics_dict)
        v = night_run.condition_verdict_from_runs("forate", d)
        assert v == night_run.condition_verdict("forate", m)
        assert v["winner"] == "H geo"


def test_condition_verdict_from_runs_names_the_stale_run_its_keys_and_the_remedy():
    # a reused twin whose metrics.json predates the tail schema can't be
    # judged: the surfacing must say WHICH run lacks WHICH keys and the
    # remedy (re-run that control once in the matrix) — loud in the night
    # log, not a crash of the whole night (main() logs it and moves on)
    with tempfile.TemporaryDirectory() as d:
        write_run(d, "20260101_000001", "forate", "c6",
                  {"auroc": 0.9, "fpr": 0.01})  # stale twin: no tail keys
        m = pair_metrics()
        for config, metrics_dict in m.items():
            if config != "c6":
                write_run(d, "20260101_000001", "forate", config, metrics_dict)
        try:
            night_run.condition_verdict_from_runs("forate", d)
        except ValueError as err:
            msg = str(err)
            assert "c6" in msg                       # which control
            for key in ("train_good_p99", "train_good_max", "val_good_p99", "val_good_max"):
                assert key in msg                    # which keys
            assert "re-run" in msg                   # the remedy
        else:
            raise AssertionError("a stale control's missing tail keys must be surfaced loudly")


def test_factorial_toppct_block_rescores_the_arms_and_the_control():
    # the toppct view of the matrix mirrors the G precedent: same design names
    # as the H arms (same recipe -> cached bank, only the rescoring is paid)
    # plus one rescoring entry for the reused twin control, so arm and control
    # stay comparable under the toppct pool
    entries = night_run.factorial_toppct_plan("forate")
    assert [night_run.block_of(label) for label, _, _ in entries] == ["I"] * 6
    assert [label for label, _, _ in entries][:5] == [
        "I geo toppct", "I geo_photo toppct", "I gray none toppct",
        "I gray geo toppct", "I gray geo_photo toppct"]
    assert entries[5][0] == "I control toppct"
    h_names = [d["name"] for _, _, ds in night_run.factorial_plan("forate") for d in ds]
    i_names = [d["name"] for _, _, ds in entries for d in ds]
    assert i_names[:5] == h_names
    assert i_names[5] == night_run.TWIN["forate"]["name"]


def test_factorial_toppct_arms_keep_the_arm_policies_and_frozen_knobs():
    arms = night_run.factorial_plan("forate")
    resc = night_run.factorial_toppct_plan("forate")
    for (_, hpoc, hdesign), (_, ipoc, idesign) in zip(arms, resc):
        assert (ipoc.augmentation, ipoc.aug_seed, ipoc.gray_split) == (
            hpoc.augmentation, hpoc.aug_seed, hpoc.gray_split)
        assert idesign == hdesign
        assert ipoc.coreset_size == hpoc.coreset_size == 8192
        assert ipoc.coreset_epochs == hpoc.coreset_epochs == 5
        assert ipoc.score_pool == "toppct" and hpoc.score_pool == "max"


def test_select_plan_toppct_block_needs_the_condition():
    assert (night_run.select_plan(night_run.PLAN, "I", "forate")
            == night_run.factorial_toppct_plan("forate"))
    try:
        night_run.select_plan(night_run.PLAN, "I")
    except SystemExit as err:
        assert "forate:I" in str(err)
    else:
        raise AssertionError("the toppct factorial block must demand a condition")


def test_run_metrics_filters_by_score_pool():
    with tempfile.TemporaryDirectory() as d:
        write_run(d, "20260101_000001", "forate", "c6geo", {"auroc": 0.9}, score_pool="max")
        write_run(d, "20260102_000002", "forate", "c6geo", {"auroc": 0.8}, score_pool="toppct")
        assert night_run.run_metrics("forate", "c6geo", d)["auroc"] == 0.9
        assert night_run.run_metrics("forate", "c6geo", d, score_pool="toppct")["auroc"] == 0.8
        # a later toppct rescoring run must never shadow the max-pool verdict
        write_run(d, "20260103_000003", "forate", "c6geo", {"auroc": 0.7}, score_pool="toppct")
        assert night_run.run_metrics("forate", "c6geo", d)["auroc"] == 0.9


def test_run_metrics_treats_a_missing_config_as_the_study_default_pool():
    with tempfile.TemporaryDirectory() as d:
        write_run(d, "20260101_000001", "forate", "c6geo", {"auroc": 0.9})  # no config.json
        assert night_run.run_metrics("forate", "c6geo", d)["auroc"] == 0.9
        try:
            night_run.run_metrics("forate", "c6geo", d, score_pool="toppct")
        except ValueError as err:
            assert "c6geo" in str(err)
        else:
            raise AssertionError("a pool with no run dirs must raise loudly")


def test_condition_verdict_from_runs_stays_on_max_when_toppct_rescoring_arrives():
    with tempfile.TemporaryDirectory() as d:
        m = pair_metrics()
        for config, metrics_dict in m.items():
            write_run(d, "20260101_000001", "forate", config, metrics_dict, score_pool="max")
        for config, metrics_dict in m.items():
            write_run(d, "20260102_000002", "forate", config, metrics_dict, score_pool="toppct")
        v = night_run.condition_verdict_from_runs("forate", d)
        assert v == night_run.condition_verdict("forate", m)
        assert v["winner"] == "H geo"
        assert night_run.condition_verdict_from_runs("forate", d, score_pool="toppct") == v


def test_factorial_9nn_block_rescores_the_arms_and_the_control():
    # block J: the factorial under toppct + patch 9-NN (anomalib m=9), same
    # designs as H (cached banks, rescoring only) plus the reused twin control
    entries = night_run.factorial_9nn_plan("forate")
    assert [night_run.block_of(label) for label, _, _ in entries] == ["J"] * 6
    assert [label for label, _, _ in entries][:5] == [
        "J geo toppct+9nn", "J geo_photo toppct+9nn", "J gray none toppct+9nn",
        "J gray geo toppct+9nn", "J gray geo_photo toppct+9nn"]
    assert entries[5][0] == "J control toppct+9nn"
    h_names = [d["name"] for _, _, ds in night_run.factorial_plan("forate") for d in ds]
    j_names = [d["name"] for _, _, ds in entries for d in ds]
    assert j_names[:5] == h_names
    assert j_names[5] == night_run.TWIN["forate"]["name"]
    for _, poc, _ in entries:
        assert poc.score_pool == "toppct" and poc.patch_num_neighbors == 9


def test_factorial_9nn_arms_keep_the_arm_policies():
    arms = night_run.factorial_plan("forate")
    resc = night_run.factorial_9nn_plan("forate")
    for (_, hpoc, hdesign), (_, jpoc, jdesign) in zip(arms, resc):
        assert (jpoc.augmentation, jpoc.aug_seed, jpoc.gray_split) == (
            hpoc.augmentation, hpoc.aug_seed, hpoc.gray_split)
        assert jdesign == hdesign
        assert jpoc.coreset_size == hpoc.coreset_size == 8192


def test_select_plan_9nn_block_needs_the_condition():
    assert (night_run.select_plan(night_run.PLAN, "J", "forate")
            == night_run.factorial_9nn_plan("forate"))
    try:
        night_run.select_plan(night_run.PLAN, "J")
    except SystemExit as err:
        assert "forate:J" in str(err)
    else:
        raise AssertionError("the 9nn factorial block must demand a condition")


def test_select_plan_whole_plan_appends_h_then_the_rescoring_views():
    # explicit block-ordering pin for the whole plan: the static blocks, then
    # the factorial H, then the toppct view I, then the 9nn view J
    got = night_run.select_plan(night_run.PLAN, None, "forate")
    blocks = [night_run.block_of(label) for label, _, _ in got]
    static = [b for b in blocks if b not in ("H", "I", "J")]
    assert blocks == static + ["H"] * 5 + ["I"] * 6 + ["J"] * 6


def test_run_metrics_filters_by_patch_num_neighbors():
    with tempfile.TemporaryDirectory() as d:
        write_run(d, "20260101_000001", "forate", "c6geo", {"auroc": 0.9}, score_pool="toppct")
        write_run(d, "20260102_000002", "forate", "c6geo", {"auroc": 0.8}, score_pool="toppct",
                  patch_num_neighbors=9)
        # the later 9nn rescoring shares the toppct pool: only the k-NN count
        # separates them, and each view reads its own run
        assert night_run.run_metrics("forate", "c6geo", d,
                                     score_pool="toppct")["auroc"] == 0.9
        assert night_run.run_metrics("forate", "c6geo", d, score_pool="toppct",
                                     patch_num_neighbors=9)["auroc"] == 0.8
        # the study view (max) has no runs here: loud, never a silent pick
        try:
            night_run.run_metrics("forate", "c6geo", d)
        except ValueError as err:
            assert "c6geo" in str(err)
        else:
            raise AssertionError("the max view must not fall back to a toppct run")


def test_condition_verdict_from_runs_toppct_stays_at_one_nn():
    # the I block's informational verdict must never be shadowed by the J
    # rescoring runs sharing its pool: the view pins both scoring knobs
    with tempfile.TemporaryDirectory() as d:
        m = pair_metrics()
        for config, metrics_dict in m.items():
            write_run(d, "20260101_000001", "forate", config, metrics_dict, score_pool="toppct")
        for config, metrics_dict in m.items():
            write_run(d, "20260102_000002", "forate", config, metrics_dict,
                      score_pool="toppct", patch_num_neighbors=9)
        v = night_run.condition_verdict_from_runs("forate", d, score_pool="toppct")
        assert v == night_run.condition_verdict("forate", m)
        v9 = night_run.condition_verdict_from_runs("forate", d, score_pool="toppct",
                                                   patch_num_neighbors=9)
        assert v9 == v
