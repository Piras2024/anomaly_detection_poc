#!/usr/bin/env python3
"""Augmented-epoch-stream tests: CPU only, tiny gray PNGs, fake extractor.

Black-box through the fit path's epoch stream: a bank recipe with a fit-time
view policy streams epoch 1 as the clean prepared originals and every later
epoch as one fresh view per image, in manifest order, drawn deterministically
from the recipe's aug_seed per (image, epoch). Asserted end to end through
MemoryBank.fit (epoch-1 invariant, refit bit-identity, seed load-bearing,
coreset cap, unchanged forward count), through the dataset composition point
(the documented normalization of augment_view at the derived seed as the
independent oracle), through the scoring seam (records equal with/without the
machinery in play) and through the runner (an augmented tiled entry fails
loudly before any run dir). No GPU, no dataset tree, no inspection of
internals."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from seam_testkit import BlockMeanExtractor, write_lr_png
from test_runner_artifacts import GLOBAL_CFG, TILED_CFG, run_once
from torch.utils.data import DataLoader

import runner
import scoring
from patchcore import (
    MEAN,
    STD,
    MemoryBank,
    PocImageDataset,
    bank_recipe,
    poc_image_loader,
)
from preprocessing import augment_view, load_frame, view_seed
from scoring import score_rows

try:
    from pytest import raises
except ModuleNotFoundError:
    from mini_pytest import raises

CPU = torch.device("cpu")


def manifest_rows(*rel_paths):
    """Rows carrying exactly the columns the prep seam reads (NaN sentinels:
    no crop, no measured bbox)."""
    n = len(rel_paths)
    nan = np.full(n, np.nan)
    return pd.DataFrame({"rel_path": list(rel_paths), "crop_x": nan, "crop_y": nan,
                         "crop_w": nan, "rot_deg": nan, "bbox_x": nan, "bbox_y": nan,
                         "bbox_d": nan})


def fit_world(tmp, n=3):
    """`n` distinct two-band gray PNGs and their manifest-ordered rows."""
    root = Path(tmp)
    rels = [f"train_{k}.png" for k in range(n)]
    for k, rel in enumerate(rels):
        write_lr_png(root / rel, left=8 * k + 4, right=240 - 8 * k)
    return root, manifest_rows(*rels)


def e2e_recipe(**over):
    kwargs = {"backbone": "fake_block_mean", "layers": ["layer2"], "tiling": False,
              "rotation": False, "input_size": 8, "crop_mode": "fixed",
              "crop_margin_px": 220, "crop_side": None, "coreset_size": 4,
              "coreset_epochs": 2}
    kwargs.update(over)
    return bank_recipe(**kwargs)


def fit_bank(root, df, recipe, loader=None, device=None):
    """Fit through the public fit seam with the fake block-mean extractor."""
    if loader is None:
        loader = poc_image_loader(df, 8, root)
    return MemoryBank(device=device or CPU).fit(BlockMeanExtractor(), loader,
                                                recipe=recipe)


def normalized(prep):
    """The documented expand-to-3 ImageNet normalization tail: 2-D gray
    replicates to three identical channels, a (3, H, W) prep-variant stack
    passes through."""
    t = torch.from_numpy(prep.astype(np.float32) / 255.0)
    if t.ndim == 2:
        t = t.unsqueeze(0).repeat(3, 1, 1)
    return (t - MEAN) / STD


def clean_tensor(df, root, i, size=8):
    """Independent oracle for one clean stream item: the normalization of the
    prep seam's load_frame output for row i."""
    r = list(df.itertuples())[i]
    return normalized(load_frame(root / r.rel_path, r, rotation=False, crop=True,
                                 resize=size))


def view_tensor(df, root, i, policy, aug_seed, epoch, size=8):
    """Independent oracle for one augmented stream item: the normalization of
    augment_view at the derived per-(image, epoch) seed."""
    r = list(df.itertuples())[i]
    prepared = load_frame(root / r.rel_path, r, rotation=False, crop=True, resize=size)
    return normalized(augment_view(prepared, policy, view_seed(aug_seed, i, epoch)))


def test_loader_workers_preserve_order_clean_and_viewed():
    # the multi-worker loader is a drop-in for the single-process one: same
    # batches in the same order, clean and under a view policy — the view
    # seed is per (image, epoch), not per worker draw, and the epoch
    # announced before each loader iteration reaches the freshly forked
    # workers
    with tempfile.TemporaryDirectory() as d:
        root, df = fit_world(d)
        single = list(poc_image_loader(df, 8, root, workers=0))
        multi = list(poc_image_loader(df, 8, root, workers=4))
        assert len(single) == len(multi)
        for (x0, i0), (xw, iw) in zip(single, multi):
            assert list(iw) == list(i0)
            assert torch.equal(xw, x0)

        ds = PocImageDataset(df, 8, root)
        ds.set_view("geo", 42)
        for epoch in (1, 2):
            ds.set_epoch(epoch)
            viewed_single = list(DataLoader(ds, batch_size=2, num_workers=0, shuffle=False))
            ds.set_epoch(epoch)
            viewed_multi = list(DataLoader(ds, batch_size=2, num_workers=4, shuffle=False))
            assert len(viewed_single) == len(viewed_multi)
            for (x0, i0), (xw, iw) in zip(viewed_single, viewed_multi):
                assert list(iw) == list(i0)
                assert torch.equal(xw, x0)
        # and the epoch 2 batches are the per-(image, epoch) views, not epoch 1
        ds.set_epoch(2)
        for x, i in DataLoader(ds, batch_size=2, num_workers=4, shuffle=False):
            for j, idx in enumerate(i.tolist()):
                assert torch.equal(x[j], view_tensor(df, root, int(idx), "geo", 42, 2))
                assert not torch.equal(x[j], clean_tensor(df, root, int(idx)))


def test_multiworker_fit_is_bit_identical_to_the_single_process_fit():
    # bank content is a pure function of data + recipe — worker processes in
    # the prep pipeline change nothing observable: same stream, same bank
    with tempfile.TemporaryDirectory() as d:
        root, df = fit_world(d)
        r = e2e_recipe(coreset_epochs=2)
        single = fit_bank(root, df, r,
                          loader=poc_image_loader(df, 8, root, workers=0))
        multi = fit_bank(root, df, r,
                         loader=poc_image_loader(df, 8, root, workers=4))
        assert torch.equal(single.bank, multi.bank)
        assert single.meta == multi.meta


def test_view_dataset_streams_epoch_one_clean_then_fresh_views_per_image_and_epoch():
    with tempfile.TemporaryDirectory() as d:
        root, df = fit_world(d)
        ds = PocImageDataset(df, 8, root)
        ds.set_view("geo", 42)
        for i in range(len(df)):  # epoch 1: the clean prepared originals
            ds.set_epoch(1)
            t, got_i = ds[i]
            assert got_i == i
            assert torch.equal(t, clean_tensor(df, root, i))
        for epoch in (2, 3):  # epochs 2+: one fresh view per image per epoch
            ds.set_epoch(epoch)
            for i in range(len(df)):
                t, _ = ds[i]
                assert torch.equal(t, view_tensor(df, root, i, "geo", 42, epoch))
                assert not torch.equal(t, clean_tensor(df, root, i))
        ds.set_epoch(2)
        epoch2 = ds[0][0]
        ds.set_epoch(3)
        assert not torch.equal(ds[0][0], epoch2)  # fresh per epoch


def test_augmented_fit_streams_views_from_epoch_two_with_unchanged_forward_count():
    with tempfile.TemporaryDirectory() as d:
        root, df = fit_world(d)
        none2 = fit_bank(root, df, e2e_recipe(augmentation="none"))
        for policy in ("geo", "geo_photo"):
            aug2 = fit_bank(root, df, e2e_recipe(augmentation=policy, aug_seed=42))
            assert aug2.meta["augmentation"] == policy and aug2.meta["aug_seed"] == 42
            assert none2.meta["epochs_run"] == aug2.meta["epochs_run"] == 2
            assert none2.meta["patches_seen"] == aug2.meta["patches_seen"]
            assert not torch.equal(aug2.bank, none2.bank)  # views entered at epoch 2


def test_aug_seed_is_load_bearing_and_refits_are_bit_identical():
    with tempfile.TemporaryDirectory() as d:
        root, df = fit_world(d)
        r1 = e2e_recipe(augmentation="geo", aug_seed=42, coreset_epochs=3)
        b1 = fit_bank(root, df, r1)
        b1_again = fit_bank(root, df, r1)
        b2 = fit_bank(root, df, e2e_recipe(augmentation="geo", aug_seed=43,
                                           coreset_epochs=3))
        assert torch.equal(b1.bank, b1_again.bank) and b1.meta == b1_again.meta
        assert b1.meta["epochs_run"] >= 2  # the seed steered the epoch 2+ draws
        assert not torch.equal(b1.bank, b2.bank)
        assert b1.bank.shape[0] == b1.meta["bank_patches"] <= 4  # coreset cap


def test_epoch_one_invariant_augmented_one_epoch_is_bit_identical_to_none():
    with tempfile.TemporaryDirectory() as d:
        root, df = fit_world(d)
        for policy in ("geo", "geo_photo"):
            none1 = fit_bank(root, df, e2e_recipe(augmentation="none",
                                                  coreset_epochs=1))
            aug1 = fit_bank(root, df, e2e_recipe(augmentation=policy, aug_seed=42,
                                                 coreset_epochs=1))
            assert torch.equal(aug1.bank, none1.bank)
            assert (aug1.meta["bank_patches"], aug1.meta["patches_seen"],
                    aug1.meta["epochs_run"]) == (none1.meta["bank_patches"],
                                                 none1.meta["patches_seen"],
                                                 none1.meta["epochs_run"])


def test_fit_reconfigures_a_stale_view_dataset_from_the_recipe():
    # bank content is a pure function of data + recipe: a dataset left
    # configured for views by an earlier fit streams clean again under a
    # "none" recipe — the fit reconfigures it, never the reverse.
    with tempfile.TemporaryDirectory() as d:
        root, df = fit_world(d)
        plain = fit_bank(root, df, e2e_recipe(augmentation="none"))
        stale = PocImageDataset(df, 8, root)
        stale.set_view("geo_photo", 7)
        stale.set_epoch(5)
        loader = DataLoader(stale, batch_size=1024, num_workers=0, shuffle=False)
        refit = fit_bank(root, df, e2e_recipe(augmentation="none"), loader=loader)
        assert torch.equal(refit.bank, plain.bank)
        assert refit.meta["augmentation"] == "none"


def test_scoring_path_stays_view_free():
    # the scoring seam builds its own loaders and never configures views: the
    # same bank scored before an augmented fit, after it, and with a
    # view-configured dataset alive gives identical records. The bank lives
    # on scoring.DEVICE — where the seam always scores.
    with tempfile.TemporaryDirectory() as d:
        root, df = fit_world(d)
        bank = fit_bank(root, df, e2e_recipe(augmentation="none", coreset_epochs=1),
                        device=scoring.DEVICE)
        cfg = {"tiling": False, "input_size": 8, "layers": ["layer2"],
               "crop": False, "rotation": False}
        poc = runner.PocConfig(backbone="fake_block_mean")
        before = score_rows(df, root, BlockMeanExtractor(), bank, cfg, poc)
        fit_bank(root, df, e2e_recipe(augmentation="geo", aug_seed=42))
        stale = PocImageDataset(df, 8, root)
        stale.set_view("geo", 42)
        stale.set_epoch(4)
        after = score_rows(df, root, BlockMeanExtractor(), bank, cfg, poc)
    assert [r["score"] for r in before] == [r["score"] for r in after]
    assert all(set(r) == {"row", "score", "cmap", "latency_ms"} for r in after)


def test_augmented_tiled_run_fails_loudly_naming_the_policy_before_any_run_dir():
    # the epoch stream is the global fit path only; an augmented tiled entry
    # is rejected before any fitting work or run dir, naming the policy.
    study = runner.PocConfig(backbone="fake_block_mean", augmentation="geo", aug_seed=42)
    with tempfile.TemporaryDirectory() as d:
        with raises(NotImplementedError, match=r"augmentation='geo'"):
            run_once(d, "tiled", TILED_CFG, poc=study)
        assert not (Path(d) / "run").exists()
        assert not (Path(d) / "banks").exists()


def test_augmented_tiled_design_fails_before_any_run_dir_exists():
    design = [{"name": "g", **GLOBAL_CFG}, {"name": "t", **TILED_CFG}]
    study = runner.PocConfig(backbone="fake_block_mean", augmentation="geo_photo",
                             aug_seed=42)
    with tempfile.TemporaryDirectory() as d:
        runs_dir = Path(d) / "runs"
        with raises(NotImplementedError, match=r"t: tiled experiments do not support "
                                               r"augmentation='geo_photo'"):
            runner.run_design(design, "forate", None, {}, root=d,
                              banks_dir=Path(d) / "banks", runs_dir=runs_dir, poc=study)
        assert not runs_dir.exists()
