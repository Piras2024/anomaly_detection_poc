#!/usr/bin/env python3
"""Bank-recipe identity tests: CPU only, tiny synthetic tensors, fake extractor.

Black-box through the two bank-identity seams only: the bank_recipe builder
and the recipe -> fit -> save -> load -> score interface of the memory bank.
No GPU, no dataset tree; nothing is inspected beyond the public meta/recipe
exposure."""
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import framing
from patchcore import RECIPE_KEYS, MemoryBank, bank_recipe, load_bank, save_bank

try:
    from pytest import raises
except ModuleNotFoundError:
    from mini_pytest import raises

CPU = torch.device("cpu")


class FakeExtractor:
    """Extractor stand-in: .layers/.backbone attributes and a forward that
    returns fixed deterministic (B, D, h, w) features regardless of input."""

    def __init__(self, dim=8, h=4, w=4):
        self.layers = ["layer2", "layer3"]
        self.backbone = "fake_resnet50"
        self.dim, self.h, self.w = dim, h, w

    def __call__(self, x):
        channels = torch.arange(self.dim, dtype=torch.float32).view(1, self.dim, 1, 1)
        grid = torch.arange(self.h * self.w, dtype=torch.float32).view(1, 1, self.h, self.w)
        return (channels + grid).expand(x.shape[0], self.dim, self.h, self.w)


def feature_loader(n=6, batch=2):
    images = torch.linspace(-1.0, 1.0, n * 3 * 8 * 8).reshape(n, 3, 8, 8)
    return DataLoader(TensorDataset(images, torch.arange(n)), batch_size=batch, shuffle=False)


def global_recipe(**over):
    kwargs = dict(backbone="fake_resnet50", layers=["layer2", "layer3"], tiling=False,
                  rotation=False, input_size=64, crop_mode="fixed", crop_margin_px=220,
                  crop_side=512, coreset_ratio=0.5, pool_seed=3, pool_max_gpu=1000,
                  pool_max_cpu=500)
    kwargs.update(over)
    return bank_recipe(**kwargs)


def test_recipe_builder_explicit_values_round_trip():
    r = bank_recipe(backbone="resnet50", layers=("layer2",), tiling=True, rotation=False,
                    tile_size=256, tile_stride=128, tile_pad_px=100, crop_mode="fixed",
                    crop_margin_px=220, crop_side=900, pipeline_version=7, coreset_size=8192,
                    coreset_epochs=2, coreset_ratio=0.25, pool_seed=9, pool_max_gpu=1,
                    pool_max_cpu=2, vram_fraction=0.6)
    assert r == {"backbone": "resnet50", "layers": ["layer2"], "tiling": True,
                 "rotation": False, "input_size": None, "tile_size": 256, "tile_stride": 128,
                 "crop_mode": "fixed", "crop_margin_px": 220, "crop_side": 900,
                 "tile_pad_px": 100, "pipeline_version": 7, "coreset_mode": "fps",
                 "coreset_size": None, "coreset_epochs": None, "coreset_ratio": 0.25,
                 "pool_seed": 9, "pool_max_gpu": 1, "pool_max_cpu": 2, "vram_fraction": 0.6}


def test_recipe_builder_exports_key_set():
    assert isinstance(RECIPE_KEYS, frozenset)
    assert len(RECIPE_KEYS) == 20
    fps = bank_recipe(backbone="b", layers=[], tiling=False, rotation=False)
    seq = bank_recipe(backbone="b", layers=[], tiling=False, rotation=False,
                      coreset_mode="sequential")
    assert set(fps) == set(seq) == RECIPE_KEYS


def test_recipe_builder_sequential_nulls_pool_keys_and_stores_size_epochs():
    r = bank_recipe(backbone="b", layers=[], tiling=False, rotation=False,
                    coreset_mode="sequential", coreset_size=2048, coreset_epochs=3,
                    coreset_ratio=0.3, pool_seed=9, pool_max_gpu=1, pool_max_cpu=2,
                    vram_fraction=0.6)
    assert r["coreset_mode"] == "sequential"
    assert r["coreset_size"] == 2048 and r["coreset_epochs"] == 3
    for key in ("coreset_ratio", "pool_seed", "pool_max_gpu", "pool_max_cpu", "vram_fraction"):
        assert r[key] is None, f"{key} should be null on a sequential recipe"


def test_recipe_builder_defaults_pipeline_version_from_framing():
    assert bank_recipe(backbone="b", layers=[], tiling=False, rotation=False)["pipeline_version"] \
        == framing.PIPELINE_VERSION
    assert global_recipe()["pipeline_version"] == framing.PIPELINE_VERSION


def test_load_bank_rejects_incomplete_saved_meta():
    bank = MemoryBank(device=CPU).fit(FakeExtractor(), feature_loader(), recipe=global_recipe())
    bank.meta = {k: v for k, v in bank.meta.items()
                 if k not in {"rotation", "crop_mode", "crop_side", "tile_pad_px",
                              "pipeline_version", "coreset_mode", "coreset_size",
                              "coreset_epochs", "coreset_ratio"}}
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "partial_bank.pt"
        save_bank(bank, p)
        with raises(ValueError, match="rotation") as e:
            load_bank(p, device=CPU, expected_recipe=global_recipe())
        msg = str(e.value)
    for key in ("crop_mode", "crop_side", "tile_pad_px", "pipeline_version", "coreset_mode",
                "coreset_size", "coreset_epochs", "coreset_ratio"):
        assert key in msg


def test_load_bank_lists_every_mismatched_field():
    recipe = global_recipe()
    bank = MemoryBank(device=CPU).fit(FakeExtractor(), feature_loader(), recipe=recipe)
    other = global_recipe(coreset_mode="sequential", coreset_size=2048, coreset_epochs=3,
                          coreset_ratio=0.25, input_size=96, rotation=True, layers=["layer1"])
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "bank.pt"
        save_bank(bank, p)
        with raises(ValueError, match="coreset_mode") as e:
            load_bank(p, device=CPU, expected_recipe=other)
        msg = str(e.value)
    for key in ("input_size", "rotation", "layers", "coreset_mode", "coreset_size",
                "coreset_epochs"):
        assert key in msg
    assert "got" in msg and "expected" in msg
    assert "refit" in msg


def test_load_bank_accepts_equal_recipe_and_exposes_it():
    recipe = global_recipe(crop_mode="content", crop_side=None)
    bank = MemoryBank(device=CPU).fit(FakeExtractor(), feature_loader(), recipe=recipe)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "bank.pt"
        save_bank(bank, p)
        loaded = load_bank(p, device=CPU, expected_recipe=recipe)
    assert loaded.meta["coreset_ratio"] == recipe["coreset_ratio"]
    assert loaded.meta["pool_seed"] == recipe["pool_seed"]
    assert loaded.meta["coreset_mode"] == recipe["coreset_mode"]
    assert loaded.meta["coreset_size"] is None and loaded.meta["coreset_epochs"] is None
    assert loaded.meta["crop_side"] is None
    assert loaded.meta["pipeline_version"] == recipe["pipeline_version"]
    assert loaded.meta["pool_patches"] > 0 and loaded.meta["bank_patches"] > 0
    assert set(loaded.meta) == RECIPE_KEYS | {"pool_patches", "bank_patches"}


def test_fit_save_load_score_round_trip_identical_scores():
    recipe = global_recipe()
    bank = MemoryBank(device=CPU).fit(FakeExtractor(), feature_loader(), recipe=recipe,
                                      pool_max=4096)
    fmap = FakeExtractor()(torch.zeros(1, 3, 8, 8))[0]
    scores = bank.score_image(fmap)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "bank.pt"
        save_bank(bank, p)
        loaded = load_bank(p, device=CPU, expected_recipe=recipe)
        reloaded_scores = loaded.score_image(fmap)
    assert scores.shape == (FakeExtractor().h, FakeExtractor().w)
    assert np.array_equal(scores, reloaded_scores)


def test_fit_requires_recipe_and_load_has_no_expected_meta():
    with raises(TypeError, match="recipe"):
        MemoryBank(device=CPU).fit(FakeExtractor(), feature_loader())
    bank = MemoryBank(device=CPU).fit(FakeExtractor(), feature_loader(), recipe=global_recipe())
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "bank.pt"
        save_bank(bank, p)
        with raises(TypeError, match="expected_meta"):
            load_bank(p, device=CPU, expected_meta={"backbone": "fake_resnet50"})
