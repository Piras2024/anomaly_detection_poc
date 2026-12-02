#!/usr/bin/env python3
"""Median-template and scorer tests: CPU only, synthetic rows and frames,
black-box through pixel_baseline's template + scoring surface.

The template is the per-pixel median of a seeded train-good sample with the
frame-clipped rows excluded, built per rotation state (rotation=True through
the aligned loader). The scorer is the max under the mask of the gaussian-
smoothed absolute difference. The z-score variant pairs the SAME seeded
sample's per-pixel MAD with that median (median_scale_template, one pass,
one population) and normalizes the difference by it before the same
smoothing and max (med_zscore_map / med_zscore_score). The anelli variant
composes the scorer with the pure-geometry masks from region_masks through
region_variant_mask (anelli = anello_esterno | anello_interno). Every
assertion is independent oracle arithmetic — uniform plateaus, the exact
90-degree warp, per-pixel medians of constant frames — never the code's own
pipeline. No GPU, no dataset, no real images."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

try:
    from pytest import raises
except ImportError:
    from mini_pytest import raises

from pixel_baseline import (med_diff_score, med_zscore_map, med_zscore_score,
                            median_scale_template, median_template,
                            region_masks, region_variant_mask)

FRAME = 200
CROP = (10, 12, 180)                    # crop_x, crop_y, crop_w -> 180x180 crops

V_SIZE = 800
V_CROP = (20, 30, 800)                  # variant-piece crop: x, y, w
V_BBOX = (140.0, 110.0, 600.0)          # bbox_x, bbox_y, bbox_d (full frame)
VX = V_BBOX[0] + V_BBOX[2] / 2 - V_CROP[0]   # piece center in crop coords: 420.0
VY = V_BBOX[1] + V_BBOX[2] / 2 - V_CROP[1]   # 380.0
VR = V_BBOX[2] / 2                      # 300.0
# The geometry the variant piece is scored on: explicit, like every caller —
# the library takes the fractions as required keyword-only arguments.
V_GEOM = dict(r_in=0.90, r_out=1.06, h_in=0.25, h_out=0.34)


def write_frame(path, arr):
    Image.fromarray(arr, mode="L").save(path)


def template_rows(n, frame_clipped=(), rot_deg=0.0):
    """Manifest-like rows pointing at the written frames: train-good subset,
    the fixed crop rect, and the bbox/rot columns the aligned loader reads
    (bbox centered on the frame, so the canonical warp maps the frame onto
    itself and no fill pixels can reach the crop)."""
    return pd.DataFrame({
        "rel_path": [f"img_{i}.png" for i in range(n)],
        "subset": ["good"] * n,
        "split": ["train"] * n,
        "frame_clipped": [i in frame_clipped for i in range(n)],
        "crop_x": CROP[0], "crop_y": CROP[1], "crop_w": CROP[2],
        "bbox_x": 50.0, "bbox_y": 50.0, "bbox_d": 100.0,
        "rot_deg": rot_deg,
    })


def uniform_frames(root, grays):
    for i, g in enumerate(grays):
        write_frame(root / f"img_{i}.png", np.full((FRAME, FRAME), g, np.uint8))


def test_med_diff_score_is_the_max_under_the_mask():
    med = np.full((80, 100), 100, np.uint8)
    img = np.full((80, 100), 100, np.uint8)
    img[30:50, 40:60] = 160              # diff-60 defect inside the mask
    img[65:80, 0:12] = 250               # stronger diff-150 defect far outside
    mask = np.zeros((80, 100), bool)
    mask[25:55, 35:65] = True
    # Plateau center >= kernel radius (8 px at sigma=2) from every edge of the
    # 60-diff square: the smoothed difference there is exactly the raw 60. The
    # 150-diff square's halo dies 8 px out and its nearest pixel is 11 px from
    # the mask, so an ignored mask (max 150) or a leak would move the score.
    assert abs(med_diff_score(img, med, mask, 2.0) - 60.0) < 1e-6


def test_med_diff_score_smooths_the_difference():
    med = np.full((41, 41), 100, np.uint8)
    img = np.full((41, 41), 100, np.uint8)
    img[20, 20] = 200                    # one-pixel defect: raw peak 100
    everywhere = np.ones((41, 41), bool)
    peak = med_diff_score(img, med, everywhere, 2.0)
    assert 0.0 < peak < 100.0            # smoothing spreads the peak down
    neighbour = np.zeros((41, 41), bool)
    neighbour[20, 21] = True
    assert med_diff_score(img, med, neighbour, 2.0) > 0.0  # neighbour got energy


def test_scale_template_pairs_the_median_sample():
    # One pass, one sample: on the all-5-of-5 grays fixture the paired median
    # equals median_template's exactly and the MAD is the median absolute
    # deviation of the five grays about 190 -- (90, 60, 0, 30, 65) -> 60.
    # A sample mismatch between med and mad would show up as a wrong MAD.
    # n_median=None is the whole pool: the 5 kept rows, the same statistics.
    grays = [250, 100, 130, 190, 220, 255]
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        uniform_frames(root, grays)
        rows = template_rows(len(grays), frame_clipped=[0])
        med_ref = median_template(rows, root, n_median=5, seed=42)
        med, mad = median_scale_template(rows, root, n_median=5, seed=42)
        med_all, mad_all = median_scale_template(rows, root, n_median=None)
    assert med.shape == (CROP[2], CROP[2])
    assert np.array_equal(med, med_ref)
    assert np.all(mad == 60.0)
    assert np.array_equal(med_all, med)
    assert np.all(mad_all == 60.0)


def test_med_zscore_map_normalizes_by_the_mad():
    # Same raw difference (20) on two zones: on MAD 10 the z is exactly 2.0,
    # on the constant zone (MAD 0) the floor takes over -- 20/2.0 = 10.0 with
    # the explicit floor, 20/1.0 = 20.0 with the default mad_floor=1.0. The
    # raw |img - med| map cannot tell the two zones apart; the z map can.
    med = np.full((60, 80), 100.0)
    mad = np.full((60, 80), 10.0)
    mad[:30, :] = 0.0                    # constant train zone: MAD 0 -> floor
    img = np.full((60, 80), 120, np.uint8)
    z = med_zscore_map(img, med, mad, sigma=0.0, mad_floor=2.0)
    assert abs(float(z[40, 40]) - 2.0) < 1e-6
    assert abs(float(z[10, 40]) - 10.0) < 1e-6
    z_default = med_zscore_map(img, med, mad, sigma=0.0)
    assert abs(float(z_default[10, 40]) - 20.0) < 1e-6


def test_med_zscore_score_is_the_masked_max_of_the_map():
    # Same oracle geometry as the med_diff scorer test, in z units at a
    # uniform MAD 30: the in-mask defect's plateau (raw diff 60) is exactly
    # 2.0; the out-of-mask defect (raw diff 150) would be 5.0, so only the
    # mask keeps it out of the score.
    med = np.full((80, 100), 100.0)
    mad = np.full((80, 100), 30.0)
    img = np.full((80, 100), 100, np.uint8)
    img[30:50, 40:60] = 160              # diff-60 defect inside the mask
    img[65:80, 0:12] = 250               # stronger diff-150 defect far outside
    mask = np.zeros((80, 100), bool)
    mask[25:55, 35:65] = True
    assert abs(med_zscore_score(img, med, mad, mask, 2.0) - 2.0) < 1e-6


def test_med_diff_score_q999_cuts_the_hot_tail():
    # sigma=0 keeps the oracle exact: the map IS |img - med|. 10^4 in-mask
    # pixels all at diff 60 except 3 hot outliers at diff 250: the max is 250
    # (one hot pixel makes the historical score), while the q999 cut drops
    # the top 0.1% (10 px of 10^4, the 3 hot included) and lands on the
    # plateau -- exactly 60.
    med = np.full((120, 120), 5.0)
    img = np.full((120, 120), 65, np.uint8)       # diff 60 everywhere
    img[20, 20] = 255                             # 3 hot outliers, diff 250
    img[20, 21] = 255
    img[21, 20] = 255
    mask = np.zeros((120, 120), bool)
    mask[10:110, 10:110] = True                   # 10^4 in-mask pixels
    assert abs(med_diff_score(img, med, mask, 0.0, agg="max") - 250.0) < 1e-6
    assert abs(med_diff_score(img, med, mask, 0.0, agg="q999") - 60.0) < 1e-6


def test_med_diff_score_rejects_unknown_agg():
    med = np.full((10, 10), 100.0)
    img = np.full((10, 10), 100, np.uint8)
    mask = np.ones((10, 10), bool)
    with raises(ValueError, match="unknown agg"):
        med_diff_score(img, med, mask, 0.0, agg="p50")


def variant_row():
    x, y, d = V_BBOX
    return pd.Series({"bbox_x": x, "bbox_y": y, "bbox_d": d,
                      "crop_x": V_CROP[0], "crop_y": V_CROP[1], "crop_w": V_CROP[2]})


def variant_piece(ring=False, spot=False, bar=False):
    """Synthetic crop on the uniform-180 background the template holds: a
    dark ring defect at 0.95 r (inside the anello_esterno band), a dark spot
    at 0.29 r (inside the anello_interno band 0.25-0.34 r) and the retired
    bordino bait — a dark bar through the crop center that the pure-geometry
    anelli mask must ignore."""
    yy, xx = np.mgrid[0:V_SIZE, 0:V_SIZE]
    img = np.full((V_SIZE, V_SIZE), 180, np.uint8)
    if bar:
        img[390:405, 375:426] = 0
    if ring:
        img[np.hypot(xx - (VX + 285), yy - VY) <= 12] = 30
    if spot:
        img[np.hypot(xx - (VX + 87), yy - VY) <= 12] = 90
    return img


def test_region_variants_score_through_region_masks():
    # Diffs vs the uniform-180 template: bar 180, ring defect 150, spot 90.
    # The ring defect sits at 0.95 r inside the outer band (255-318 px), the
    # spot at 0.29 r inside the inner band (75-102 px). Each disc's plateau is
    # exact at its center (radius 12 covers the square kernel's half-diagonal,
    # 11.3 px at sigma=2) and its halo dies 8 px out: ring and spot are 170+
    # px apart, and the bar's halo dies well short of the inner band's edge
    # (75 px).
    # The four pins through region_variant_mask(masks, "anelli"): ring-only
    # -> the ring defect's plateau (anello_esterno is in the union), spot-only
    # -> the spot's plateau (anello_interno is in the union), both -> the max
    # of the two, bar-only -> baseline 0 (content-free geometry: the mask
    # cannot be dragged by center content).
    med = np.full((V_SIZE, V_SIZE), 180, np.uint8)
    for piece, expected in [(dict(ring=True), 150.0),
                            (dict(spot=True), 90.0),
                            (dict(ring=True, spot=True), 150.0),
                            (dict(bar=True), 0.0)]:
        img = variant_piece(**piece)
        masks = region_masks(variant_row(), img, **V_GEOM)
        anelli = region_variant_mask(masks, "anelli")
        assert abs(med_diff_score(img, med, anelli, 2.0) - expected) < 1e-6


def test_template_excludes_frame_clipped_rows():
    # Six uniform frames, all train-good but the first one frame-clipped;
    # n_median = the 5 kept rows, so the sample uses every kept frame and the
    # template is exactly their median gray, (130 + 220 + 260...) -> 190.
    # Sampling all 5 of 5 is a sure permutation, no RNG luck involved. The
    # retired no-exclusion variant samples 5 of 6: with this seed it drops a
    # kept row and keeps the 250 frame, landing on 220 -- never 190.
    grays = [250, 100, 130, 190, 220, 255]
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        uniform_frames(root, grays)
        med = median_template(template_rows(len(grays), frame_clipped=[0]), root,
                              n_median=5, seed=42)
    assert med.shape == (CROP[2], CROP[2])
    assert np.all(med == 190.0)


def test_template_per_rotation_state_through_aligned_loader():
    # Two-band frame (left 60 / right 200); rot_deg=90 warps it about the
    # frame-center bbox, so the aligned loader's bands run horizontally.
    frame = np.empty((FRAME, FRAME), np.uint8)
    frame[:, :100] = 60
    frame[:, 100:] = 200
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for i in range(3):
            write_frame(root / f"img_{i}.png", frame)
        rows = template_rows(3, rot_deg=90.0)
        med_raw = median_template(rows, root, n_median=3, seed=42)
        med_rot = median_template(rows, root, rotation=True, n_median=3, seed=42)
    # Raw state: the crop as stored, per-pixel median of 3 identical crops.
    assert np.array_equal(med_raw[:, :90], np.full((CROP[2], 90), 60.0))
    assert np.array_equal(med_raw[:, 90:], np.full((CROP[2], 90), 200.0))
    # Rotated state: the same crop after the canonical 90-degree warp about
    # the measured center (PIL CCW: the right band lands on top) -- exactly
    # rot90 of the frame, cropped. A raw template here would keep the vertical
    # bands and fail; one shared template for both states would fail too.
    warped = np.rot90(frame, 1)[CROP[1]:CROP[1] + CROP[2], CROP[0]:CROP[0] + CROP[2]]
    assert np.array_equal(med_rot, warped.astype(np.float64))
    assert not np.array_equal(med_raw, med_rot)
