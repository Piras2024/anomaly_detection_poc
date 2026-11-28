#!/usr/bin/env python3
"""Study-configuration + runner wiring tests for the coreset knobs: CPU only,
runner-artifact style (fake block-mean extractor, tiny gray PNGs in temp
dirs, no dataset tree, no GPU). The coreset size and epoch cap are study
constants (PocConfig) that reach the bank recipe, so a changed constant
resolves to a new bank cache path; a global experiment runs end to end
through runner.run() with the sequential counters in the bank meta; a tiled
experiment fails loudly before any fitting work (the tiled builder was
retired with the FPS coreset). Observed only through run artifacts and
raised errors."""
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


def test_tiled_design_fails_before_any_run_dir_exists():
    design = [{"name": "g", **GLOBAL_CFG}, {"name": "t", **TILED_CFG}]
    with tempfile.TemporaryDirectory() as d:
        runs_dir = Path(d) / "runs"
        with raises(NotImplementedError, match="t: tiled"):
            runner.run_design(design, "forate", None, {}, root=d, banks_dir=Path(d) / "banks",
                              runs_dir=runs_dir)
        assert not runs_dir.exists()
