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
                  crop_side=512)
    kwargs.update(over)
    return bank_recipe(**kwargs)


def test_recipe_builder_explicit_values_round_trip():
    r = bank_recipe(backbone="resnet50", layers=("layer2",), tiling=True, rotation=False,
                    tile_size=256, tile_stride=128, tile_pad_px=100, crop_mode="fixed",
                    crop_margin_px=220, crop_side=900, pipeline_version=7, coreset_size=8192,
                    coreset_epochs=2, stream_cache="fp16", augmentation="geo", aug_seed=7,
                    gray_split="tag", prep_variant="clahe")
    assert r == {"backbone": "resnet50", "layers": ["layer2"], "tiling": True,
                 "rotation": False, "input_size": None, "tile_size": 256, "tile_stride": 128,
                 "crop_mode": "fixed", "crop_margin_px": 220, "crop_side": 900,
                 "tile_pad_px": 100, "pipeline_version": 7, "coreset_size": 8192,
                 "coreset_epochs": 2, "stream_cache": "fp16", "augmentation": "geo",
                 "aug_seed": 7, "gray_split": "tag", "prep_variant": "clahe"}


def test_recipe_builder_exports_key_set():
    assert isinstance(RECIPE_KEYS, frozenset)
    assert len(RECIPE_KEYS) == 19
    r = bank_recipe(backbone="b", layers=[], tiling=False, rotation=False)
    assert set(r) == RECIPE_KEYS


def test_recipe_builder_defaults_stream_cache_to_explicit_null():
    # the replay-cache policy joins the recipe next to the fit knobs: None
    # (uncached fp32 stream) or "fp16" (StreamCache), never an implicit value
    r = bank_recipe(backbone="b", layers=[], tiling=False, rotation=False)
    assert r["stream_cache"] is None


def test_recipe_builder_rejects_unknown_stream_cache():
    try:
        bank_recipe(backbone="b", layers=[], tiling=False, rotation=False,
                    stream_cache="fp8")
    except ValueError as err:
        assert "stream_cache" in str(err) and "fp8" in str(err)
    else:
        raise AssertionError("unknown stream_cache policies must be rejected by name")


def test_recipe_builder_rejects_retired_fps_keys_by_name():
    # a recipe still asking for the FPS coreset fails loudly naming the key —
    # FPS mode was removed, sequential is the only fit path, and no silent
    # fallback may masquerade as a result (spec story 16)
    try:
        bank_recipe(backbone="b", layers=[], tiling=False, rotation=False,
                    coreset_mode="fps")
    except ValueError as err:
        assert "coreset_mode" in str(err)
        assert "FPS mode was removed" in str(err)
        assert "sequential" in str(err)
    else:
        raise AssertionError("retired FPS recipe keys must be rejected by name")
    try:
        bank_recipe(backbone="b", layers=[], tiling=False, rotation=False,
                    coreset_ratio=0.1, pool_seed=3, pool_max_gpu=11,
                    pool_max_cpu=8, vram_fraction=0.9)
    except ValueError as err:
        for key in ("coreset_ratio", "pool_seed", "pool_max_gpu", "pool_max_cpu",
                    "vram_fraction"):
            assert key in str(err)
    else:
        raise AssertionError("every retired FPS recipe key must be rejected by name")


def test_recipe_builder_stores_aug_seed_as_explicit_null_when_no_views_are_drawn():
    # aug_seed only carries a value when views are drawn: with augmentation
    # "none" it is an explicit null (the FPS-null precedent); the policy
    # name and the gray split are never null.
    r = bank_recipe(backbone="b", layers=[], tiling=False, rotation=False)
    assert r["augmentation"] == "none"
    assert r["aug_seed"] is None
    assert r["gray_split"] == "none"
    geo = bank_recipe(backbone="b", layers=[], tiling=False, rotation=False,
                      augmentation="geo", aug_seed=7)
    assert geo["augmentation"] == "geo"
    assert geo["aug_seed"] == 7
    assert geo["gray_split"] == "none"
    photo = bank_recipe(backbone="b", layers=[], tiling=False, rotation=False,
                        augmentation="geo_photo", aug_seed=7)
    assert photo["augmentation"] == "geo_photo"
    assert photo["aug_seed"] == 7


def test_recipe_builder_stores_prep_variant_always_as_a_string():
    # the prep-time variant name joins the recipe next to the augmentation
    # policy and the gray split: a plain string, default "none", never null
    # (unlike aug_seed there is no "not applicable" state — every bank was
    # prepared under a named rule)
    r = bank_recipe(backbone="b", layers=[], tiling=False, rotation=False)
    assert r["prep_variant"] == "none"
    assert isinstance(r["prep_variant"], str)
    clahe = bank_recipe(backbone="b", layers=[], tiling=False, rotation=False,
                        prep_variant="clahe")
    assert clahe["prep_variant"] == "clahe"


def test_recipe_builder_defaults_pipeline_version_from_framing():
    assert bank_recipe(backbone="b", layers=[], tiling=False, rotation=False)["pipeline_version"] \
        == framing.PIPELINE_VERSION
    assert global_recipe()["pipeline_version"] == framing.PIPELINE_VERSION


def test_load_bank_rejects_incomplete_saved_meta():
    bank = MemoryBank(device=CPU).fit(FakeExtractor(), feature_loader(), recipe=global_recipe())
    bank.meta = {k: v for k, v in bank.meta.items()
                 if k not in {"rotation", "crop_mode", "crop_side", "tile_pad_px",
                              "pipeline_version", "coreset_size", "coreset_epochs",
                              "augmentation", "aug_seed", "gray_split", "prep_variant"}}
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "partial_bank.pt"
        save_bank(bank, p)
        with raises(ValueError, match="rotation") as e:
            load_bank(p, device=CPU, expected_recipe=global_recipe())
        msg = str(e.value)
    for key in ("crop_mode", "crop_side", "tile_pad_px", "pipeline_version", "coreset_size",
                "coreset_epochs", "augmentation", "aug_seed", "gray_split", "prep_variant"):
        assert key in msg


def test_load_bank_lists_every_mismatched_field():
    recipe = global_recipe()
    bank = MemoryBank(device=CPU).fit(FakeExtractor(), feature_loader(), recipe=recipe)
    other = global_recipe(coreset_size=2048, coreset_epochs=3, input_size=96,
                          rotation=True, layers=["layer1"])
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "bank.pt"
        save_bank(bank, p)
        with raises(ValueError, match="coreset_size") as e:
            load_bank(p, device=CPU, expected_recipe=other)
        msg = str(e.value)
    for key in ("input_size", "rotation", "layers", "coreset_size", "coreset_epochs"):
        assert key in msg
    assert "got" in msg and "expected" in msg
    assert "refit" in msg


def test_load_bank_mismatch_names_the_new_fields_and_instructs_refit():
    # a bank fitted with one augmentation/split policy can never be loaded
    # where another was expected: the mismatch error names all three new
    # fields (aug_seed drifts with the policy — null vs integer) and ends
    # with the refit instruction.
    recipe = global_recipe()
    bank = MemoryBank(device=CPU).fit(FakeExtractor(), feature_loader(), recipe=recipe)
    other = global_recipe(augmentation="geo", aug_seed=7, gray_split="tag")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "bank.pt"
        save_bank(bank, p)
        with raises(ValueError, match="augmentation") as e:
            load_bank(p, device=CPU, expected_recipe=other)
        msg = str(e.value)
    for key in ("augmentation", "aug_seed", "gray_split"):
        assert key in msg
    assert "got" in msg and "expected" in msg
    assert "refit" in msg


def test_load_bank_drifted_prep_variant_names_the_field_and_instructs_refit():
    # a bank prepared under one prep-time variant can never be loaded where
    # another was expected: the mismatch error names the drifted
    # prep_variant field with got/expected values and ends with the refit
    # instruction.
    recipe = global_recipe()
    bank = MemoryBank(device=CPU).fit(FakeExtractor(), feature_loader(), recipe=recipe)
    other = global_recipe(prep_variant="clahe")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "bank.pt"
        save_bank(bank, p)
        with raises(ValueError, match="prep_variant") as e:
            load_bank(p, device=CPU, expected_recipe=other)
        msg = str(e.value)
    assert f"prep_variant: got {recipe['prep_variant']!r}, expected 'clahe'" in msg
    assert "got" in msg and "expected" in msg
    assert "refit" in msg


def test_load_bank_accepts_equal_recipe_and_exposes_it():
    recipe = global_recipe(crop_mode="content", crop_side=None)
    bank = MemoryBank(device=CPU).fit(FakeExtractor(), feature_loader(), recipe=recipe)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "bank.pt"
        save_bank(bank, p)
        loaded = load_bank(p, device=CPU, expected_recipe=recipe)
    assert loaded.meta["coreset_size"] == recipe["coreset_size"]
    assert loaded.meta["coreset_epochs"] == recipe["coreset_epochs"]
    assert loaded.meta["crop_side"] is None
    assert loaded.meta["pipeline_version"] == recipe["pipeline_version"]
    assert loaded.meta["bank_patches"] > 0
    assert set(loaded.meta) == RECIPE_KEYS | {"bank_patches", "patches_seen",
                                              "replacements", "epochs_run"}


def test_fit_save_load_score_round_trip_identical_scores():
    recipe = global_recipe()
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


def test_fit_requires_recipe_and_load_has_no_expected_meta():
    with raises(TypeError, match="recipe"):
        MemoryBank(device=CPU).fit(FakeExtractor(), feature_loader())
    bank = MemoryBank(device=CPU).fit(FakeExtractor(), feature_loader(), recipe=global_recipe())
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "bank.pt"
        save_bank(bank, p)
        with raises(TypeError, match="expected_meta"):
            load_bank(p, device=CPU, expected_meta={"backbone": "fake_resnet50"})
