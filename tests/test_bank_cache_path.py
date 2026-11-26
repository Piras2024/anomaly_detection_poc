#!/usr/bin/env python3
"""Cache-path identity tests through the runner.bank_path seam only: the bank
cache key is hashed from condition, config name, the sorted training file list
and the bank recipe — deterministic for identical inputs, new on any single
change (every recipe field, train list, condition, name). Overrides are full
kwargs dicts because the recipe builder normalizes inapplicable keys to null:
a size/epoch change is only observable with the mode flipped to sequential."""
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
    "coreset_mode": {"coreset_mode": "sequential"},
    "coreset_size": {"coreset_mode": "sequential", "coreset_size": 2048},
    "coreset_epochs": {"coreset_mode": "sequential", "coreset_epochs": 3},
    "coreset_ratio": {"coreset_ratio": 0.25},
    "pool_seed": {"pool_seed": 7},
    "pool_max_gpu": {"pool_max_gpu": 123},
    "pool_max_cpu": {"pool_max_cpu": 456},
    "vram_fraction": {"vram_fraction": 0.6},
}


def recipe(**over):
    kwargs = dict(backbone="wide_resnet50_2", layers=["layer2", "layer3"], tiling=False,
                  rotation=False, input_size=64, crop_mode="fixed", crop_margin_px=220,
                  crop_side=512, coreset_ratio=0.1, pool_seed=0, pool_max_gpu=500_000,
                  pool_max_cpu=100_000)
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


def test_cache_path_new_on_train_list_change():
    base = runner.bank_path(BANKS, "forate", "base", TRAIN, recipe())
    other = runner.bank_path(BANKS, "forate", "base", TRAIN[:-1], recipe())
    assert other != base


def test_cache_path_new_on_condition_or_name_change():
    base = runner.bank_path(BANKS, "forate", "base", TRAIN, recipe())
    assert runner.bank_path(BANKS, "non_forate", "base", TRAIN, recipe()) != base
    assert runner.bank_path(BANKS, "forate", "tiled", TRAIN, recipe()) != base
