#!/usr/bin/env python3
"""Fit/score prep-variant seam tests: end to end, CPU only, fake extractor,
tiny gradient-blob gray PNGs, no dataset tree.

Black-box through the two e2e seams the prep variant flows through: the fit
(runner.run -> the recipe's prep_variant -> the bank cache path via
runner.bank_path -> poc_image_loader -> MemoryBank.fit) and the score
(score_rows -> the scoring loader preparing rows under the loaded bank's own
recipe variant). Pins: a variant fit lands a bank distinct from the none fit
in cache path (recipe hash) and content; the none fit is bit-identical to the
historical no-kwarg fit call shape, end to end; augmented views compose on
the variant-prepared originals (the documented order); a variant bank scores
distinct records against the same synthetic inputs, with an independent
oracle for the variant score — global and tiled, the tiled pin holding the
prep-consistency contract (a bank can never be scored with mismatched prep)
whose variant x tiled quality the grid's global arms never exercise.

Gradient-like fixtures, not two-level ones (ticket-04 deviation (d)):
flatfield needs shading to act on and CLAHE is identity on two-level
synthetics. Devices are pinned to CPU only inside the tests that need them
(never at module level, never left behind): the runner world patches
patchcore.DEVICE / runner.DEVICE / scoring.DEVICE for the duration of
runner.run, and this file deliberately does NOT import test_scoring_seam,
whose import-time scoring.DEVICE pin would leak into test_runner_artifacts
(later in the mini_pytest order) on GPU boxes and break its ambient-device
runner run. No GPU, no dataset tree, no production-code inspection."""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

import patchcore
import runner
import scoring
from patchcore import (MEAN, STD, MemoryBank, PocImageDataset, bank_recipe,
                       load_bank, poc_image_loader)
from preprocessing import augment_view, load_frame, view_seed
from scoring import score_rows
from seam_testkit import BlockMeanExtractor, write_lr_png
from test_augmented_epoch_stream import normalized
from test_runner_artifacts import GLOBAL_CFG, build_manifest

CPU = torch.device("cpu")
TOL = 1e-4


class FakePoc:
    """Duck-typed PocConfig for the scoring seam — the field contract of
    test_scoring_seam.FakePoc, restated locally (importing that module would
    pin scoring.DEVICE process-wide; see the module docstring)."""

    def __init__(self, score_sigma=4.0, score_pool="max"):
        self.score_sigma = score_sigma
        self.score_pool = score_pool
        self.tile_topk = 3
        self.tile_pad_px = 100


def gradient_blob_png(path, lo=40.0, hi=150.0, blob=(5, 9, 90)):
    """A 16x16 gray PNG: a horizontal shading ramp with a raised 6x6 square.
    The ramp is shading flatfield acts on and the blob is high-pass structure
    it keeps, so the fixture observably separates none from flatfield — the
    two-level synthetics of the older seam fixtures cannot (ticket-04
    deviation (d))."""
    size = 16
    arr = np.tile(np.linspace(lo, hi, size), (size, 1))
    r0, c0, lift = blob
    arr[r0:r0 + 6, c0:c0 + 6] += lift
    Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="L").save(path)


def fit_world(tmp, n=2):
    """`n` distinct gradient-blob train PNGs and their manifest-ordered rows."""
    root = Path(tmp)
    rels = [f"train_{k}.png" for k in range(n)]
    for k, rel in enumerate(rels):
        gradient_blob_png(root / rel, lo=30.0 + 20.0 * k, hi=140.0 + 20.0 * k)
    nan = np.full(n, np.nan)
    df = pd.DataFrame({"rel_path": rels, "crop_x": nan, "crop_y": nan, "crop_w": nan,
                       "rot_deg": nan, "bbox_x": nan, "bbox_y": nan, "bbox_d": nan})
    return root, df


def e2e_recipe(**over):
    kwargs = {"backbone": "fake_block_mean", "layers": ["layer2"], "tiling": False,
              "rotation": False, "input_size": 8, "crop_mode": "fixed",
              "crop_margin_px": 220, "crop_side": None, "coreset_size": 4,
              "coreset_epochs": 2}
    kwargs.update(over)
    return bank_recipe(**kwargs)


def fit_bank(root, df, recipe):
    """Fit through the public fit seam with the fake block-mean extractor;
    the loader prepares under the recipe's own variant, the one way
    runner.run threads poc.prep_variant — recipe and loader can never
    disagree."""
    loader = poc_image_loader(df, 8, root, prep_variant=recipe["prep_variant"])
    return MemoryBank(device=CPU).fit(BlockMeanExtractor(), loader, recipe=recipe)


def runner_world(tmp):
    """The runner world of test_runner_artifacts.run_once, with gradient-blob
    train PNGs — fixtures a flatfield fit observably changes, so the identity
    test can actually fail on a drifted default variant."""
    root = Path(tmp)
    gradient_blob_png(root / "train_a.png", lo=30.0, hi=140.0)
    gradient_blob_png(root / "train_b.png", lo=60.0, hi=170.0)
    for rel, (left, right) in [("val_a.png", (10, 200)), ("val_b.png", (30, 180)),
                               ("scrap_a.png", (0, 255)), ("scrap_b.png", (255, 0)),
                               ("gray_a.png", (60, 60))]:
        write_lr_png(root / rel, left=left, right=right)
    entries = ([dict(rel_path=f"train_{c}.png", subset="good", split="train", defect="none")
                for c in "ab"]
               + [dict(rel_path=f"val_{c}.png", subset="good", split="val", defect="none")
                  for c in "ab"]
               + [dict(rel_path=f"scrap_{c}.png", subset="scrap", split="test", defect="foro")
                  for c in "ab"]
               + [dict(rel_path="gray_a.png", subset="good", split="gray", defect="none")])
    return build_manifest(entries)


def run_variant(tmp, manifest, prep_variant, run_name):
    """One full runner.run of the global design with the fake extractor and
    poc's prep variant, on CPU: the device module globals the run reads are
    pinned for its duration and restored (this suite stays CPU-only whatever
    the ambient device). Returns the run dir; banks land in tmp/banks."""
    saved_devices = (patchcore.DEVICE, runner.DEVICE, scoring.DEVICE)
    old_extractor = runner.PatchFeatureExtractor
    runner.PatchFeatureExtractor = BlockMeanExtractor
    patchcore.DEVICE = runner.DEVICE = scoring.DEVICE = CPU
    try:
        run_dir = Path(tmp) / run_name
        runner.run("forate", "global", GLOBAL_CFG, manifest, {}, root=tmp,
                   run_dir=run_dir, banks_dir=Path(tmp) / "banks",
                   poc=runner.PocConfig(backbone="fake_block_mean",
                                        prep_variant=prep_variant), keep_maps=10)
    finally:
        patchcore.DEVICE, runner.DEVICE, scoring.DEVICE = saved_devices
        runner.PatchFeatureExtractor = old_extractor
    return run_dir


def prepared_tensor(df, root, i, prep_variant, size=8):
    """Independent oracle for one clean stream item: the documented
    normalization of the prep seam's variant-prepared load_frame output."""
    r = list(df.itertuples())[i]
    return normalized(load_frame(root / r.rel_path, r, rotation=False, crop=True,
                                 resize=size, prep_variant=prep_variant))


def viewed_tensor(df, root, i, prep_variant, policy, aug_seed, epoch, size=8):
    """Independent oracle for one augmented stream item under a prep variant:
    the normalization of augment_view at the derived per-(image, epoch) seed
    drawn ON the variant-prepared original (the documented composition
    order)."""
    r = list(df.itertuples())[i]
    prepared = load_frame(root / r.rel_path, r, rotation=False, crop=True,
                          resize=size, prep_variant=prep_variant)
    return normalized(augment_view(prepared, policy, view_seed(aug_seed, i, epoch)))


def block_features(prep):
    """The BlockMeanExtractor feature values: channel 0 of the normalized
    gray, one mean per 4x4 block of the 8x8 input — the fake extractor's
    documented arithmetic as the independent oracle."""
    norm = (prep.astype(np.float32) / 255.0 - MEAN[0].item()) / STD[0].item()
    return [norm[0:4, 0:4].mean(), norm[0:4, 4:8].mean(),
            norm[4:8, 0:4].mean(), norm[4:8, 4:8].mean()]


def tiled_block_scores(prep, cell=8):
    """The BlockMeanExtractor(cell) feature values of a native-resolution
    tile: channel 0 of the normalized gray, one mean per cell x cell block —
    the independent oracle for one tile's patch features."""
    norm = (prep.astype(np.float32) / 255.0 - MEAN[0].item()) / STD[0].item()
    h, w = prep.shape[0] // cell, prep.shape[1] // cell
    return [norm[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell].mean()
            for i in range(h) for j in range(w)]


def test_variant_fit_lands_a_distinct_bank_path_and_content():
    # End to end through runner.run: poc.prep_variant reaches the recipe and
    # the fit. Same condition/name/train files, so the two bank files differ
    # only by the recipe hash — and in content.
    with tempfile.TemporaryDirectory() as d:
        manifest = runner_world(d)
        run_variant(d, manifest, "none", "run_none")
        run_variant(d, manifest, "flatfield", "run_flat")
        banks = sorted((Path(d) / "banks").glob("bank_forate_global_*.pt"))
        assert len(banks) == 2
        none_bank = load_bank(banks[0], device=CPU)
        flat_bank = load_bank(banks[1], device=CPU)
        assert {none_bank.meta["prep_variant"],
                flat_bank.meta["prep_variant"]} == {"none", "flatfield"}
        assert not torch.equal(none_bank.bank, flat_bank.bank)


def test_none_variant_fit_is_bit_identical_to_the_historical_call_shape():
    # The identity invariant, end to end: the runner's fit under the default
    # poc (prep_variant "none") is bit-identical to the pre-variant fit call
    # shape — poc_image_loader with no prep_variant kwarg at all — on the
    # same rows and the run's own persisted recipe. The persisted recipe
    # carries the fp16 replay cache, so the historical call routes through
    # the same cache dir: both fits consume the same quantized stream.
    with tempfile.TemporaryDirectory() as d:
        manifest = runner_world(d)
        run_variant(d, manifest, "none", "run_none")
        with open(Path(d) / "run_none" / "config.json") as f:
            cfg_json = json.load(f)
        train_rows = manifest[(manifest.subset == "good")
                              & (manifest.split == "train")
                              & (~manifest.frame_clipped)].reset_index(drop=True)
        historical = MemoryBank(device=CPU).fit(
            BlockMeanExtractor(),
            poc_image_loader(train_rows, 8, Path(d)),  # the historical call: no kwarg
            recipe=cfg_json["recipe"], stream_cache_dir=Path(d) / "banks")
        saved = load_bank(Path(d) / "banks" / cfg_json["bank"], device=CPU)
    assert torch.equal(saved.bank, historical.bank)
    assert saved.meta == historical.meta


def test_view_dataset_streams_variant_prepared_clean_originals_then_views():
    # Composition order at the dataset point: load_frame (variant in) ->
    # augment_view -> normalize. Epoch 1 streams the clean variant-prepared
    # originals; every later epoch draws its view ON the variant-prepared
    # original, bit for bit, fresh per epoch.
    with tempfile.TemporaryDirectory() as d:
        root, df = fit_world(d)
        ds = PocImageDataset(df, 8, root, prep_variant="flatfield")
        ds.set_view("geo", 42)
        for i in range(len(df)):
            ds.set_epoch(1)
            t, got_i = ds[i]
            assert got_i == i
            assert torch.equal(t, prepared_tensor(df, root, i, "flatfield"))
        for epoch in (2, 3):
            ds.set_epoch(epoch)
            for i in range(len(df)):
                t, _ = ds[i]
                assert torch.equal(t, viewed_tensor(df, root, i, "flatfield",
                                                    "geo", 42, epoch))
                assert not torch.equal(t, prepared_tensor(df, root, i, "flatfield"))
        ds.set_epoch(2)
        epoch2 = ds[0][0]
        ds.set_epoch(3)
        assert not torch.equal(ds[0][0], epoch2)  # fresh per epoch


def test_augmented_variant_fit_streams_views_over_the_prepared_originals():
    # Both knobs in one fit, through the fit seam: augmentation "geo" over
    # flatfield-prepared originals is distinct from the plain flatfield fit
    # (views entered) and from the geo fit over none-prepared originals (the
    # variant changed what the views draw on).
    with tempfile.TemporaryDirectory() as d:
        root, df = fit_world(d)
        plain = fit_bank(root, df, e2e_recipe(prep_variant="flatfield"))
        aug = fit_bank(root, df, e2e_recipe(augmentation="geo", aug_seed=42,
                                            prep_variant="flatfield"))
        aug_raw = fit_bank(root, df, e2e_recipe(augmentation="geo", aug_seed=42))
    assert aug.meta["augmentation"] == "geo" and aug.meta["prep_variant"] == "flatfield"
    assert aug.meta["epochs_run"] >= 2
    assert not torch.equal(aug.bank, plain.bank)
    assert not torch.equal(aug.bank, aug_raw.bank)
    assert not torch.equal(plain.bank, aug_raw.bank)


def test_variant_bank_scores_distinct_from_none_bank_through_the_seam():
    # Scoring through the seam, CPU-pinned per test (restored after — the
    # ambient device of later-loaded suites stays untouched): each bank's
    # records are prepared under the bank's own recipe variant (bank.meta),
    # so the same synthetic rows score differently against the none bank and
    # the flatfield bank. Oracle: the flatfield bank is exactly the block
    # means of the flatfield-prepared train image (coreset_size 4 = the 4
    # blocks, fill-only), and probe_a's score is the max over its own
    # prepared blocks of the min distance to those (a bilinear upsample of
    # the 2x2 map attains its max at the source nodes; sigma 0 is the
    # identity smoothing).
    was = scoring.DEVICE
    scoring.DEVICE = CPU
    try:
        with tempfile.TemporaryDirectory() as d:
            root, df = fit_world(d, n=1)
            gradient_blob_png(root / "probe_a.png", lo=50.0, hi=160.0, blob=(2, 3, 80))
            write_lr_png(root / "probe_b.png", left=25, right=230)
            nan = np.full(2, np.nan)
            rows = pd.DataFrame({"rel_path": ["probe_a.png", "probe_b.png"],
                                 "crop_x": nan, "crop_y": nan, "crop_w": nan,
                                 "rot_deg": nan, "bbox_x": nan, "bbox_y": nan,
                                 "bbox_d": nan})
            cfg = {"tiling": False, "input_size": 8, "layers": ["layer2"],
                   "crop": False, "rotation": False}
            poc, extractor = FakePoc(score_sigma=0), BlockMeanExtractor(cell=4)
            none_recs = score_rows(rows, root, extractor,
                                   fit_bank(root, df, e2e_recipe(coreset_size=4,
                                                                 coreset_epochs=1)),
                                   cfg, poc)
            flat_recs = score_rows(rows, root, extractor,
                                   fit_bank(root, df,
                                            e2e_recipe(coreset_size=4, coreset_epochs=1,
                                                       prep_variant="flatfield")),
                                   cfg, poc)
            train_r, probe_r = list(df.itertuples())[0], list(rows.itertuples())[0]
            bank_vals = block_features(load_frame(root / train_r.rel_path, train_r,
                                                  rotation=False, crop=True, resize=8,
                                                  prep_variant="flatfield"))
            probe_vals = block_features(load_frame(root / probe_r.rel_path, probe_r,
                                                   rotation=False, crop=True, resize=8,
                                                   prep_variant="flatfield"))
            expected = max(min(abs(p - b) for b in bank_vals) for p in probe_vals)
    finally:
        scoring.DEVICE = was
    for recs in (none_recs, flat_recs):
        assert all(set(r) == {"row", "score", "cmap", "latency_ms"} for r in recs)
        assert np.isnan(recs[0]["latency_ms"])
        assert [r["row"].rel_path for r in recs] == ["probe_a.png", "probe_b.png"]
    assert [r["score"] for r in none_recs] != [r["score"] for r in flat_recs]
    assert abs(flat_recs[0]["score"] - expected) < TOL


def test_tiled_scoring_prepares_rows_with_the_bank_recipe_prep_variant():
    # spec story 9 on the tiled path: the frame loads through the prep seam
    # under the loaded bank's own recipe variant (bank.meta, "none" when
    # absent), so a bank can never be scored with mismatched prep. The grid's
    # arms are global designs, so variant x tiled QUALITY is unexercised
    # there — prep consistency is the contract this pins. Oracle: one
    # 16x16 tile (ts 16, stride 16), cell-8 block means, the default cell-4
    # fit — the tile score is the max over its blocks of the min distance to
    # the bank's four prepared block values, bilinear upsampling attaining
    # the source maxima at the clamped borders, sigma 0 the identity
    # smoothing.
    was = scoring.DEVICE
    scoring.DEVICE = CPU
    try:
        with tempfile.TemporaryDirectory() as d:
            root, df = fit_world(d, n=1)
            gradient_blob_png(root / "probe.png", lo=50.0, hi=160.0, blob=(2, 3, 80))
            nan = np.full(1, np.nan)
            rows = pd.DataFrame({"rel_path": ["probe.png"], "crop_x": nan,
                                 "crop_y": nan, "crop_w": nan, "rot_deg": nan,
                                 "bbox_x": nan, "bbox_y": nan, "bbox_d": nan})
            cfg = {"tiling": True, "tile_size": 16, "tile_stride": 16,
                   "layers": ["layer2"], "crop": False, "rotation": False}
            poc, extractor = FakePoc(score_sigma=0), BlockMeanExtractor(cell=8)
            none_recs = score_rows(rows, root, extractor,
                                   fit_bank(root, df, e2e_recipe(coreset_size=4,
                                                                 coreset_epochs=1)),
                                   cfg, poc)
            flat_recs = score_rows(rows, root, extractor,
                                   fit_bank(root, df,
                                            e2e_recipe(coreset_size=4, coreset_epochs=1,
                                                       prep_variant="flatfield")),
                                   cfg, poc)
            train_r, probe_r = list(df.itertuples())[0], list(rows.itertuples())[0]
            expected = {}
            for variant, recs in (("none", none_recs), ("flatfield", flat_recs)):
                bank_vals = block_features(load_frame(
                    root / train_r.rel_path, train_r, rotation=False, crop=True,
                    resize=8, prep_variant=variant))
                blocks = tiled_block_scores(load_frame(
                    root / probe_r.rel_path, probe_r, rotation=False, crop=False,
                    prep_variant=variant))
                expected[variant] = (max(min(abs(v - b) for b in bank_vals)
                                         for v in blocks), recs)
    finally:
        scoring.DEVICE = was
    (flat_rec,) = flat_recs
    assert set(flat_rec) == {"row", "score", "cmap", "latency_ms"}
    assert np.isnan(flat_rec["latency_ms"])
    assert flat_rec["row"].rel_path == "probe.png"
    assert flat_rec["cmap"].shape == (16, 16)  # native resolution of the frame
    assert flat_recs[0]["score"] != none_recs[0]["score"]  # the fixture separates
    for oracle, recs in expected.values():
        (rec,) = recs
        assert abs(rec["score"] - oracle) < TOL
