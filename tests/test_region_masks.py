#!/usr/bin/env python3
"""Region-mask tests: CPU only, synthetic pieces, black-box through region_masks.

One call per image from a manifest row (+ the decoded prep-time crop) returns
the four region masks the study speaks — faccia, anello, bordino, satellite
exclusion. The synthetic piece is a bright disc on a background with optional
dark satellite holes and dark bars; every assertion is independent oracle
arithmetic about the piece geometry (ring bounds, disk coverage, dilation
reach), never the code's own pipeline. No GPU, no dataset, no real images."""
import numpy as np
import pandas as pd

from pixel_baseline import region_masks

SIZE = 800
CROP = (20, 30, 800)                    # crop_x, crop_y, crop_w
BBOX = (140.0, 110.0, 600.0)            # bbox_x, bbox_y, bbox_d (full frame)
CX = BBOX[0] + BBOX[2] / 2 - CROP[0]    # piece center in crop coords: 420.0
CY = BBOX[1] + BBOX[2] / 2 - CROP[1]    # 380.0
R = BBOX[2] / 2                         # 300.0
R_IN, R_OUT = 0.85, 1.06


def manifest_row(bbox=BBOX):
    x, y, d = bbox
    return pd.Series({"bbox_x": x, "bbox_y": y, "bbox_d": d,
                      "crop_x": CROP[0], "crop_y": CROP[1], "crop_w": CROP[2]})


def piece_image(holes=(), bars=()):
    """Synthetic crop: gray 180 background, bright (220) disc of radius R at
    (CX, CY), plus dark (40) features — holes as (radius, x, y) discs, bars as
    (x0, x1, y0, y1) boxes, all in crop coordinates."""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    img = np.full((SIZE, SIZE), 180, np.uint8)
    img[np.hypot(xx - CX, yy - CY) <= R] = 220
    for hr, hx, hy in holes:
        img[np.hypot(xx - hx, yy - hy) <= hr] = 40
    for x0, x1, y0, y1 in bars:
        img[y0:y1, x0:x1] = 40
    return img


def test_ring_bounds_honored_about_the_piece_center():
    masks = region_masks(manifest_row(), piece_image())
    assert set(masks) == {"faccia", "anello", "bordino", "satellite"}
    for m in masks.values():
        assert m.dtype == bool
        assert m.shape == (SIZE, SIZE)
    assert not masks["bordino"].any()   # no dark element anywhere
    assert not masks["satellite"].any()
    assert masks["faccia"][int(CY), int(CX)]
    # Horizontal ray from the piece center: the 0.85r / 1.06r bounds flip
    # faccia <-> anello within +-4 px of the exact radii. A ring centered on
    # the crop center instead (36 px away) would fail every one of these.
    for off, faccia, anello in [(int(R_IN * R) - 4, True, False),
                                (int(R_IN * R) + 4, False, True),
                                (int(R_OUT * R) - 4, False, True),
                                (int(R_OUT * R) + 4, False, False)]:
        assert bool(masks["faccia"][int(CY), int(CX) + off]) is faccia
        assert bool(masks["anello"][int(CY), int(CX) + off]) is anello


def test_satellite_exclusion_disk_covers_hole_plus_margin():
    hole_r, hx, hy = 30, CX + 0.6 * R, CY          # hole at 0.6r, well inside faccia
    masks = region_masks(manifest_row(), piece_image(holes=[(hole_r, hx, hy)]))
    sat = masks["satellite"]
    assert bool(sat[int(hy), int(hx)]) is True
    # Disk radius = the hole's equivalent-area radius (~30, downscaled-grid
    # sampling moves it well under +-3) + the 16 px margin: True at 43, gone
    # at 50 pins sat_margin_px=16 up to that sampling noise.
    assert bool(sat[int(hy), int(hx) + hole_r + 16 - 3]) is True
    assert bool(sat[int(hy), int(hx) + hole_r + 16 + 4]) is False
    # The exclusion is applied to every region: the hole itself drops out of
    # faccia, the symmetric point across the piece center stays in.
    assert not masks["faccia"][int(hy), int(hx)]
    assert masks["faccia"][int(hy), int(2 * CX - hx)]


def test_bordino_is_the_dilated_central_component_unclamped():
    # Dark bar containing the crop center and crossing the ring's outer
    # radius, plus a second dark blob far from the center.
    masks = region_masks(manifest_row(),
                         piece_image(bars=[(0, 420, 395, 405)],
                                     holes=[(25, 700, 700)]))
    bordino = masks["bordino"]
    assert bool(bordino[400, 400]) is True          # bar contains the crop center
    assert bool(bordino[400, 5]) is True            # rr ~415 > 1.06r: unclamped
    assert bool(bordino[429, 400]) is True          # nearest bar px (404,400): L1 25
    assert bool(bordino[436, 400]) is False         # L1 32 > 30 dilation iterations
    assert not bordino[700, 700]                    # other components are not bordino


def test_bordino_fallback_picks_component_nearest_center():
    # Center bright: two dark blobs off the hole radius filter ([0.2R, 0.9R]),
    # so neither is a satellite and the nearest to the crop center wins.
    masks = region_masks(manifest_row(),
                         piece_image(holes=[(25, CX + 40, CY), (25, CX + 280, CY)]))
    bordino, sat = masks["bordino"], masks["satellite"]
    assert not sat.any()
    assert not bordino[400, 400]                    # center misses: fallback path
    assert bool(bordino[380, int(CX) + 40]) is True      # blob A (40 px out) wins
    assert not bordino[400, int(CX) + 280]               # blob B is not bordino
    assert bool(bordino[380, int(CX) + 40 + 25 + 30 - 4]) is True   # L1 26 <= 30
    assert bool(bordino[380, int(CX) + 40 + 25 + 30 + 5]) is False  # L1 35 > 30


def test_nan_bbox_builds_masks_on_the_fallback_radius():
    # NaN bbox_d: masks on the crop rect with the recorded ~730 radius. Its
    # 0.85r = 620 clears every corner of the crop (max rr ~566), so faccia
    # covers the frame and the anello is empty — a fallback anywhere near the
    # piece radius (300) would leave anello pixels at the corners instead.
    masks = region_masks(manifest_row(bbox=(np.nan, np.nan, np.nan)), piece_image())
    assert masks["faccia"][0, 0] and masks["faccia"][-1, -1]
    assert not masks["anello"].any()
    assert not masks["satellite"].any()
    assert not masks["bordino"].any()
