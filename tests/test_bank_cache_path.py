#!/usr/bin/env python3
"""Cache-path identity tests through the runner.bank_path seam only: the bank
cache key is hashed from condition, config name, the sorted training file list
and the bank recipe — deterministic for identical inputs, new on any single
change (every recipe field, train list, condition, name)."""
from pathlib import Path

import runner
from patchcore import RECIPE_KEYS, bank_recipe

BANKS = Path("/tmp/kilo/banks_test")
TRAIN = ["good/001.png", "good/002.png", "good/003.png"]

CHANGED = {
    "backbone": {"backbone": "resnet50"},
    "layers": {"layers": ["layer2"]},
    "tiling": {"tiling": True},
    "rotation": {"rotation": True},
    "input_size": {"input_size": 96},
    "tile_size": {"tile_size": 256},
    "tile_stride": {"tile_stride": 128},
    "crop_mode": {"crop_mode": "content"},
    "crop_margin_px": {"crop_margin_px": 180},
    "crop_side": {"crop_side": 900},
    "tile_pad_px": {"tile_pad_px": 50},
    "pipeline_version": {"pipeline_version": 99},
    "coreset_size": {"coreset_size": 2048},
    "coreset_epochs": {"coreset_epochs": 3},
    "stream_cache": {"stream_cache": "fp16"},
    # aug_seed is stored as null while augmentation is "none", so its override
    # must flip the policy for the stored field to change
    "augmentation": {"augmentation": "geo"},
    "aug_seed": {"augmentation": "geo", "aug_seed": 7},
    "gray_split": {"gray_split": "tag"},
    "prep_variant": {"prep_variant": "clahe"},
}


def recipe(**over):
    kwargs = dict(backbone="wide_resnet50_2", layers=["layer2", "layer3"], tiling=False,
                  rotation=False, input_size=64, crop_mode="fixed", crop_margin_px=220,
                  crop_side=512)
    kwargs.update(over)
    return bank_recipe(**kwargs)


def test_cache_path_deterministic_for_identical_inputs():
    p1 = runner.bank_path(BANKS, "forate", "base", TRAIN, recipe())
    p2 = runner.bank_path(BANKS, "forate", "base", TRAIN, recipe())
    assert p1 == p2
    assert p1.name.startswith("bank_forate_base_") and p1.name.endswith(".pt")


def test_cache_path_sorts_the_train_file_list():
    p1 = runner.bank_path(BANKS, "forate", "base", ["good/002.png", "good/001.png"], recipe())
    p2 = runner.bank_path(BANKS, "forate", "base", ["good/001.png", "good/002.png"], recipe())
    assert p1 == p2


def test_cache_path_new_on_any_recipe_field_change():
    assert set(CHANGED) == RECIPE_KEYS
    base = runner.bank_path(BANKS, "forate", "base", TRAIN, recipe())
    for key, over in sorted(CHANGED.items()):
        other = runner.bank_path(BANKS, "forate", "base", TRAIN, recipe(**over))
        assert other != base, f"cache key unchanged after changing recipe field {key}"


def test_cache_path_new_when_a_new_key_changes():
    # the schema growth invalidates every cached bank exactly once (the whole
    # recipe is hashed); within an augmented policy the seed is load-bearing
    base = runner.bank_path(BANKS, "forate", "base", TRAIN, recipe())
    assert runner.bank_path(BANKS, "forate", "base", TRAIN, recipe(gray_split="tag")) != base
    geo = runner.bank_path(BANKS, "forate", "base", TRAIN,
                           recipe(augmentation="geo", aug_seed=7))
    assert geo != base
    assert runner.bank_path(BANKS, "forate", "base", TRAIN,
                            recipe(augmentation="geo", aug_seed=8)) != geo
    # two different prep-time variants of the same inputs never share a bank
    assert runner.bank_path(BANKS, "forate", "base", TRAIN,
                            recipe(prep_variant="flatfield")) != base
    assert runner.bank_path(BANKS, "forate", "base", TRAIN,
                            recipe(prep_variant="lanczos")) \
        != runner.bank_path(BANKS, "forate", "base", TRAIN,
                            recipe(prep_variant="flatfield"))


def test_cache_path_default_none_keyed_apart_from_pre_spec_banks():
    # the default "none" reproduces the pre-spec prep behavior but not the
    # pre-spec cache key: the recipe now carries prep_variant, so new banks
    # (even at "none") hash apart from old banks — while an explicit
    # prep_variant="none" is the identical recipe to the default (no behavior
    # drift, only the key moves)
    assert recipe() == recipe(prep_variant="none")
    base = runner.bank_path(BANKS, "forate", "base", TRAIN, recipe())
    pre_spec = {k: v for k, v in recipe().items() if k != "prep_variant"}
    assert runner.bank_path(BANKS, "forate", "base", TRAIN, pre_spec) != base


def test_cache_path_new_on_train_list_change():
    base = runner.bank_path(BANKS, "forate", "base", TRAIN, recipe())
    other = runner.bank_path(BANKS, "forate", "base", TRAIN[:-1], recipe())
    assert other != base


def test_cache_path_new_on_condition_or_name_change():
    base = runner.bank_path(BANKS, "forate", "base", TRAIN, recipe())
    assert runner.bank_path(BANKS, "non_forate", "base", TRAIN, recipe()) != base
    assert runner.bank_path(BANKS, "forate", "tiled", TRAIN, recipe()) != base
