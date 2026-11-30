#!/usr/bin/env python3
"""Study-configuration + runner wiring tests for the fit knobs: CPU only,
runner-artifact style (fake block-mean extractor, tiny gray PNGs in temp
dirs, no dataset tree, no GPU). The coreset size and epoch cap are study
constants (PocConfig) that reach the bank recipe, as are the augmentation
policy + seed and the gray split, so a changed constant resolves to a new
bank cache path; a global experiment runs end to end through runner.run()
with the sequential counters in the bank meta; a tiled experiment fails
loudly before any fitting work (the tiled builder was retired with the FPS
coreset), and unknown augmentation/gray_split policies fail the same way.
Observed only through run artifacts and raised errors."""
import json
import tempfile
from pathlib import Path

import runner
from patchcore import load_bank
from test_runner_artifacts import (
    GLOBAL_CFG,
    TILED_CFG,
    assert_artifacts_match_seam,
    run_once,
)

try:
    from pytest import raises
except ModuleNotFoundError:
    from mini_pytest import raises

FAKE = "fake_block_mean"
TRAIN_PATCHES = 8  # 2 train images x (8 px input / 4 px cell)^2 grid cells


def poc(**over):
    return runner.PocConfig(backbone=FAKE, **over)


def saved_config(run_dir):
    with open(Path(run_dir) / "config.json") as f:
        return json.load(f)


def test_study_defaults_keep_the_canonical_sequential_knobs():
    defaults = runner.PocConfig()
    assert defaults.coreset_size == 4096
    assert defaults.coreset_epochs == 5


def test_study_defaults_pin_the_augmentation_and_split_knobs():
    defaults = runner.PocConfig()
    assert defaults.augmentation == "none"
    assert defaults.aug_seed == 0
    assert defaults.gray_split == "none"


def test_study_defaults_pin_the_prep_variant_knob():
    defaults = runner.PocConfig()
    assert defaults.prep_variant == "none"


def test_default_run_fits_a_sequential_bank():
    with tempfile.TemporaryDirectory() as d:
        _, _, banks, run_dir = run_once(d, "global", GLOBAL_CFG)
        cfg_json = saved_config(run_dir)
        recipe = cfg_json["recipe"]
        assert recipe["coreset_size"] == 4096 and recipe["coreset_epochs"] == 5
        meta = load_bank(banks / cfg_json["bank"], expected_recipe=recipe).meta
        assert "patches_seen" in meta and "pool_patches" not in meta


def test_sequential_global_run_end_to_end_with_builder_counters():
    seq = poc(coreset_size=3, coreset_epochs=2)
    with tempfile.TemporaryDirectory() as d:
        root, manifest, banks, run_dir = run_once(d, "global", GLOBAL_CFG, poc=seq)
        assert_artifacts_match_seam(run_dir, banks, root, manifest, GLOBAL_CFG)

        cfg_json = saved_config(run_dir)
        recipe = cfg_json["recipe"]
        assert cfg_json["poc"]["coreset_size"] == 3
        assert (recipe["coreset_size"], recipe["coreset_epochs"]) == (3, 2)

        bank = load_bank(banks / cfg_json["bank"], expected_recipe=recipe)
        meta = bank.meta
        assert "pool_patches" not in meta
        assert meta["bank_patches"] == bank.bank.shape[0] == 3
        assert 1 <= meta["epochs_run"] <= 2
        assert meta["patches_seen"] == TRAIN_PATCHES * meta["epochs_run"]
        assert meta["patches_seen"] >= meta["bank_patches"]
        assert meta["replacements"] >= 0


def test_sequential_run_reuses_its_cached_bank():
    seq = poc(coreset_size=3, coreset_epochs=2)
    with tempfile.TemporaryDirectory() as d:
        _, _, banks, first = run_once(d, "global", GLOBAL_CFG, poc=seq, run_name="r1")
        _, _, _, second = run_once(d, "global", GLOBAL_CFG, poc=seq, run_name="r2")
        assert saved_config(first)["bank"] == saved_config(second)["bank"]
        assert len(list(banks.glob("*.pt"))) == 1


def test_changed_size_or_epochs_resolve_to_new_bank_paths():
    studies = {
        "seq": poc(coreset_size=3, coreset_epochs=2),
        "seq_size": poc(coreset_size=4, coreset_epochs=2),
        "seq_epochs": poc(coreset_size=3, coreset_epochs=1),
    }
    with tempfile.TemporaryDirectory() as d:
        bank_names = {}
        for label, study in studies.items():
            _, _, banks, run_dir = run_once(d, "global", GLOBAL_CFG, poc=study, run_name=label)
            bank_names[label] = saved_config(run_dir)["bank"]
        assert len(set(bank_names.values())) == len(studies), bank_names
        assert len(list(banks.glob("*.pt"))) == len(studies)


def test_tiled_run_fails_loudly_before_any_fitting():
    with tempfile.TemporaryDirectory() as d:
        with raises(NotImplementedError, match="tiled"):
            run_once(d, "tiled", TILED_CFG)
        assert not (Path(d) / "run").exists()
        assert not (Path(d) / "banks").exists()


def test_run_recipe_carries_the_study_augmentation_and_split_keys():
    study = poc(augmentation="geo", aug_seed=7, gray_split="tag")
    with tempfile.TemporaryDirectory() as d:
        _, _, _, run_dir = run_once(d, "global", GLOBAL_CFG, poc=study)
        cfg_json = saved_config(run_dir)
        recipe = cfg_json["recipe"]
        assert recipe["augmentation"] == "geo"
        assert recipe["aug_seed"] == 7
        assert recipe["gray_split"] == "tag"
        assert cfg_json["poc"]["augmentation"] == "geo"
        assert cfg_json["poc"]["gray_split"] == "tag"
    # defaults: no views are drawn, so the recipe stores aug_seed as explicit null
    with tempfile.TemporaryDirectory() as d:
        _, _, _, run_dir = run_once(d, "global", GLOBAL_CFG)
        recipe = saved_config(run_dir)["recipe"]
        assert recipe["augmentation"] == "none"
        assert recipe["aug_seed"] is None
        assert recipe["gray_split"] == "none"


def test_run_recipe_carries_the_study_prep_variant():
    study = poc(prep_variant="flatfield")
    with tempfile.TemporaryDirectory() as d:
        _, _, _, run_dir = run_once(d, "global", GLOBAL_CFG, poc=study)
        cfg_json = saved_config(run_dir)
        recipe = cfg_json["recipe"]
        assert recipe["prep_variant"] == "flatfield"
        assert cfg_json["poc"]["prep_variant"] == "flatfield"
    # default study: the recipe names the plain prep rule
    with tempfile.TemporaryDirectory() as d:
        _, _, _, run_dir = run_once(d, "global", GLOBAL_CFG)
        recipe = saved_config(run_dir)["recipe"]
        assert recipe["prep_variant"] == "none"


def test_changed_prep_variant_resolves_to_a_new_bank_path():
    with tempfile.TemporaryDirectory() as d:
        _, _, banks, none_dir = run_once(d, "global", GLOBAL_CFG, run_name="none")
        _, _, _, variant_dir = run_once(d, "global", GLOBAL_CFG,
                                        poc=poc(prep_variant="flatfield"),
                                        run_name="variant")
        none_bank = saved_config(none_dir)["bank"]
        variant_bank = saved_config(variant_dir)["bank"]
        assert none_bank != variant_bank
        assert len(list(banks.glob("*.pt"))) == 2


def test_unknown_augmentation_or_gray_split_fail_before_any_run_dir():
    design = [{"name": "g", **GLOBAL_CFG}]
    with tempfile.TemporaryDirectory() as d:
        runs_dir = Path(d) / "runs"
        with raises(ValueError, match="unknown augmentation"):
            runner.run_design(design, "forate", None, {}, root=d,
                              banks_dir=Path(d) / "banks", runs_dir=runs_dir,
                              poc=poc(augmentation="sepia"))
        assert not runs_dir.exists()
    with tempfile.TemporaryDirectory() as d:
        runs_dir = Path(d) / "runs"
        with raises(ValueError, match="unknown gray_split"):
            runner.run_design(design, "forate", None, {}, root=d,
                              banks_dir=Path(d) / "banks", runs_dir=runs_dir,
                              poc=poc(gray_split="random"))
        assert not runs_dir.exists()


def test_unknown_prep_variant_fails_before_any_run_dir():
    # the prep-time variant is a study constant like the augmentation policy:
    # an unknown name fails loudly naming the value and listing the allowed
    # ones (from the preprocessing registry), before any run dir exists
    design = [{"name": "g", **GLOBAL_CFG}]
    with tempfile.TemporaryDirectory() as d:
        runs_dir = Path(d) / "runs"
        with raises(ValueError, match="unknown prep_variant") as e:
            runner.run_design(design, "forate", None, {}, root=d,
                              banks_dir=Path(d) / "banks", runs_dir=runs_dir,
                              poc=poc(prep_variant="sepia"))
        assert "flatfield" in str(e.value)  # allowed names from PREP_VARIANTS
        assert not runs_dir.exists()


def test_unknown_study_values_fail_before_run_dir_in_run():
    with tempfile.TemporaryDirectory() as d:
        with raises(ValueError, match="unknown augmentation"):
            run_once(d, "global", GLOBAL_CFG, poc=poc(augmentation="sepia"))
        assert not (Path(d) / "banks").exists()
        assert not (Path(d) / "run").exists()
    with tempfile.TemporaryDirectory() as d:
        with raises(ValueError, match="unknown gray_split"):
            run_once(d, "global", GLOBAL_CFG, poc=poc(gray_split="random"))
        assert not (Path(d) / "banks").exists()
        assert not (Path(d) / "run").exists()
    with tempfile.TemporaryDirectory() as d:
        with raises(ValueError, match="unknown prep_variant") as e:
            run_once(d, "global", GLOBAL_CFG, poc=poc(prep_variant="sepia"))
        # the allowed names come from the preprocessing registry (single source)
        assert "flatfield" in str(e.value)
        assert not (Path(d) / "banks").exists()
        assert not (Path(d) / "run").exists()


def test_augmented_study_without_an_integer_aug_seed_fails_before_any_run_dir():
    # the fit-time views derive their draws from aug_seed: an augmented study
    # without an integer seed (None included — the "forgot to set it" case,
    # and a bool is not a seed) must fail loudly before anything runs
    design = [{"name": "g", **GLOBAL_CFG}]
    for bad_seed in (None, "42", 4.0, True):
        with tempfile.TemporaryDirectory() as d:
            runs_dir = Path(d) / "runs"
            with raises(ValueError, match="aug_seed"):
                runner.run_design(design, "forate", None, {}, root=d,
                                  banks_dir=Path(d) / "banks", runs_dir=runs_dir,
                                  poc=poc(augmentation="geo", aug_seed=bad_seed))
            assert not runs_dir.exists()


def test_retired_fps_study_keys_fail_before_any_run_dir():
    # a study configuration still carrying a retired FPS key must fail loudly
    # naming it (FPS mode was removed, sequential only) — no silent fallback
    study = poc()
    study.coreset_mode = "fps"
    design = [{"name": "g", **GLOBAL_CFG}]
    with tempfile.TemporaryDirectory() as d:
        runs_dir = Path(d) / "runs"
        with raises(ValueError, match="coreset_mode") as e:
            runner.run_design(design, "forate", None, {}, root=d,
                              banks_dir=Path(d) / "banks", runs_dir=runs_dir, poc=study)
        assert "FPS mode was removed" in str(e.value)
        assert not runs_dir.exists()


def test_retired_fps_keys_fail_the_study_mapping_check():
    with raises(ValueError, match="pool_max_gpu") as e:
        runner.check_study_keys({"coreset_size": 8192, "pool_max_gpu": 11,
                                 "coreset_mode": "fps"})
    assert "coreset_mode" in str(e.value)
    assert "FPS mode was removed" in str(e.value)


def test_check_fit_support_requires_the_study_poc():
    # both callers pass the study poc; the old poc=None default is dropped so
    # the check can never silently skip the augmentation policy
    try:
        runner.check_fit_support("g", dict(GLOBAL_CFG))
    except TypeError:
        return
    raise AssertionError("poc=None default is back: check_fit_support must require the study poc")


def test_tiled_design_fails_before_any_run_dir_exists():
    design = [{"name": "g", **GLOBAL_CFG}, {"name": "t", **TILED_CFG}]
    with tempfile.TemporaryDirectory() as d:
        runs_dir = Path(d) / "runs"
        with raises(NotImplementedError, match="t: tiled"):
            runner.run_design(design, "forate", None, {}, root=d, banks_dir=Path(d) / "banks",
                              runs_dir=runs_dir)
        assert not runs_dir.exists()
