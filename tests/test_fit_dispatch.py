#!/usr/bin/env python3
"""Fit-dispatch seam tests: CPU only, tiny synthetic tensors, fake extractor.

Black-box through the recipe -> fit -> save -> load -> score interface of the
memory bank: the recipe's coreset mode selects between the FPS pool path and
the sequential builder stream, and the bank meta exposes which one ran. No
GPU, no dataset tree; nothing is inspected beyond the public meta/recipe
exposure."""
import tempfile
import weakref
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from patchcore import (RECIPE_KEYS, MemoryBank, bank_recipe, load_bank, save_bank,
                       sequential_coreset)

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


def sequential_recipe(**over):
    kwargs = dict(backbone="fake_resnet50", layers=["layer2", "layer3"], tiling=False,
                  rotation=False, input_size=64, crop_mode="fixed", crop_margin_px=220,
                  crop_side=512, coreset_mode="sequential", coreset_size=32, coreset_epochs=2)
    kwargs.update(over)
    return bank_recipe(**kwargs)


def fps_recipe(**over):
    kwargs = dict(backbone="fake_resnet50", layers=["layer2", "layer3"], tiling=False,
                  rotation=False, input_size=64, crop_mode="fixed", crop_margin_px=220,
                  crop_side=512, coreset_ratio=0.5, pool_seed=3, pool_max_gpu=1000,
                  pool_max_cpu=500)
    kwargs.update(over)
    return bank_recipe(**kwargs)


def test_sequential_fit_streams_builder_and_meta_carries_builder_counters():
    # 6 images x 16 patches = 96 streamed; coreset_size 32 caps the bank, and
    # pool_max=1 must be ignored (no pool-cap arithmetic in this mode). The
    # input-ignoring extractor replays the same 16 patch features per image,
    # so epoch 1 replaces nothing and early-stops: one pass over the stream.
    recipe = sequential_recipe()
    bank = MemoryBank(device=CPU).fit(FakeExtractor(), feature_loader(), recipe=recipe,
                                      pool_max=1)
    assert bank.bank.shape == (32, FakeExtractor().dim)
    assert set(bank.meta) == RECIPE_KEYS | {"bank_patches", "patches_seen",
                                            "replacements", "epochs_run"}
    assert bank.meta["bank_patches"] == 32 and bank.meta["patches_seen"] == 96
    assert bank.meta["replacements"] == 0 and bank.meta["epochs_run"] == 1
    assert "pool_patches" not in bank.meta


def test_two_sequential_fits_are_bit_identical():
    recipe = sequential_recipe()
    b1 = MemoryBank(device=CPU).fit(FakeExtractor(), feature_loader(), recipe=recipe)
    b2 = MemoryBank(device=CPU).fit(FakeExtractor(), feature_loader(), recipe=recipe)
    assert torch.equal(b1.bank, b2.bank)
    assert b1.meta == b2.meta


def test_train_set_smaller_than_coreset_size_becomes_whole_coreset():
    # 2 images x 16 patches = 32 < coreset_size 64: fill-only, one pass, the
    # whole stream is the coreset.
    recipe = sequential_recipe(coreset_size=64)
    bank = MemoryBank(device=CPU).fit(FakeExtractor(), feature_loader(n=2), recipe=recipe)
    assert bank.bank.shape == (32, FakeExtractor().dim)
    assert bank.meta["bank_patches"] == 32 and bank.meta["patches_seen"] == 32
    assert bank.meta["replacements"] == 0 and bank.meta["epochs_run"] == 1


def test_sequential_save_load_round_trip_equal_scores_and_meta():
    recipe = sequential_recipe()
    bank = MemoryBank(device=CPU).fit(FakeExtractor(), feature_loader(), recipe=recipe)
    fmap = FakeExtractor()(torch.zeros(1, 3, 8, 8))[0]
    scores = bank.score_image(fmap)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "bank.pt"
        save_bank(bank, p)
        loaded = load_bank(p, device=CPU, expected_recipe=recipe)
        reloaded_scores = loaded.score_image(fmap)
    assert scores.shape == (FakeExtractor().h, FakeExtractor().w)
    assert np.array_equal(scores, reloaded_scores)
    assert loaded.meta == bank.meta


def test_load_sequential_bank_names_drifted_coreset_knobs_and_instructs_refit():
    recipe = sequential_recipe()
    bank = MemoryBank(device=CPU).fit(FakeExtractor(), feature_loader(), recipe=recipe)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "bank.pt"
        save_bank(bank, p)
        with raises(ValueError, match="coreset_size") as e:
            load_bank(p, device=CPU, expected_recipe=sequential_recipe(coreset_size=64))
        assert "refit" in str(e.value)
        with raises(ValueError, match="coreset_mode") as e:
            load_bank(p, device=CPU, expected_recipe=fps_recipe())
        assert "refit" in str(e.value)


def test_fps_fit_meta_keeps_pool_counters_and_no_builder_counters():
    recipe = fps_recipe()
    bank = MemoryBank(device=CPU).fit(FakeExtractor(), feature_loader(), recipe=recipe,
                                      pool_max=4096)
    assert bank.bank.shape == (48, FakeExtractor().dim)
    assert set(bank.meta) == RECIPE_KEYS | {"pool_patches", "bank_patches"}
    assert bank.meta["pool_patches"] == 96 and bank.meta["bank_patches"] == 48
    assert "patches_seen" not in bank.meta and "replacements" not in bank.meta
    assert "epochs_run" not in bank.meta


class CountingExtractor:
    """Input-dependent extractor stand-in that counts its forward calls: the
    feature grid is the image subsampled 2x (channels = features), so distinct
    images give distinct patches and the sequential builder makes real
    replacements across epochs."""

    def __init__(self):
        self.layers = ["layer2", "layer3"]
        self.backbone = "fake_resnet50"
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return x[:, :, ::2, ::2].contiguous()


def varied_loader(n=8, batch=2):
    g = torch.Generator().manual_seed(7)
    images = torch.rand(n, 3, 8, 8, generator=g)
    return DataLoader(TensorDataset(images, torch.arange(n)), batch_size=batch, shuffle=False)


def test_sequential_fit_reextracts_features_once_per_epoch():
    # 8 images x 16 patches = 128 streamed into a 16-patch coreset: distinct
    # random patches force replacements, so the builder needs >1 epoch. The
    # stream is re-extracted each epoch instead of replayed from memory, so
    # the extractor runs once per loader batch per epoch.
    loader = varied_loader()
    extractor = CountingExtractor()
    bank = MemoryBank(device=CPU).fit(extractor, loader,
                                      recipe=sequential_recipe(coreset_size=16, coreset_epochs=3))
    assert bank.meta["epochs_run"] >= 2
    assert extractor.calls == bank.meta["epochs_run"] * len(loader)
    assert bank.meta["patches_seen"] == bank.meta["epochs_run"] * 8 * 16


def test_reextracting_fit_matches_builder_over_materialized_stream():
    # Streaming the features afresh each epoch must give the bank the builder
    # produces from the same batches held in memory: same decisions, same
    # bank, same counters.
    recipe = sequential_recipe(coreset_size=16, coreset_epochs=3)
    loader = varied_loader()
    extractor = CountingExtractor()
    batches = []
    for x, _ in loader:
        f = extractor(x)
        B, D, h, w = f.shape
        batches.append(f.permute(0, 2, 3, 1).reshape(B * h * w, D))
    want_bank, want_meta = sequential_coreset(batches, recipe, CPU)
    bank = MemoryBank(device=CPU).fit(CountingExtractor(), varied_loader(), recipe=recipe)
    assert torch.equal(bank.bank, want_bank)
    assert bank.meta == want_meta


class LeakCheckingExtractor(CountingExtractor):
    """Fails the fit if any feature map it returned earlier is still alive
    when the next forward starts: on the GPU, a held previous batch stacks
    on top of the next forward's peak (the 1696 OOM)."""

    def __init__(self):
        super().__init__()
        self.returned = []

    def __call__(self, x):
        alive = sum(r() is not None for r in self.returned)
        assert alive == 0, f"{alive} earlier feature map(s) still referenced at forward {self.calls + 1}"
        f = super().__call__(x)
        self.returned.append(weakref.ref(f))
        return f


def test_sequential_fit_releases_each_feature_map_before_the_next_forward():
    loader = varied_loader()
    extractor = LeakCheckingExtractor()
    bank = MemoryBank(device=CPU).fit(extractor, loader,
                                      recipe=sequential_recipe(coreset_size=16, coreset_epochs=3))
    assert extractor.calls == bank.meta["epochs_run"] * len(loader)
