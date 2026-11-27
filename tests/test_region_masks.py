#!/usr/bin/env python3
"""Region-mask tests: CPU only, synthetic pieces, black-box through region_masks.

One call per image from a manifest row (+ the decoded prep-time crop) returns
exactly the three region masks the study speaks — anello_esterno (the outer
ring), anello_interno (the inner band around the measured hole edge) and the
satellite exclusion. Both
rings are pure geometry about the piece center: content (dark bars, the
retired bordino bait) cannot drag a mask. The synthetic piece is a bright disc
on a background with optional dark satellite holes and bars; every assertion
is independent oracle arithmetic about the piece geometry (ring bounds, disk
coverage), never the code's own pipeline. No GPU, no dataset, no real images."""
try:
    from pytest import raises
except ImportError:
    from mini_pytest import raises

import numpy as np

from pixel_baseline import region_masks
from pixel_testkit import piece_fixtures

SIZE = 800
CROP = (20, 30, 800)                    # crop_x, crop_y, crop_w
BBOX = (140.0, 110.0, 600.0)            # bbox_x, bbox_y, bbox_d (full frame)
CX = BBOX[0] + BBOX[2] / 2 - CROP[0]    # piece center in crop coords: 420.0
CY = BBOX[1] + BBOX[2] / 2 - CROP[1]    # 380.0
R = BBOX[2] / 2                         # 300.0
R_IN, R_OUT = 0.85, 1.06
H_IN, H_OUT = 0.25, 0.34

KEYS = {"anello_esterno", "anello_interno", "satellite"}

manifest_row, piece_image = piece_fixtures(SIZE, CROP, BBOX)


def cardinal_points(off):
    """(y, x) points +-off along both axes from the piece center (CY, CX)."""
    cy, cx = int(CY), int(CX)
    return [(cy + off, cx), (cy - off, cx), (cy, cx + off), (cy, cx - off)]


def test_region_dict_has_exactly_the_two_rings_and_satellite():
    masks = region_masks(manifest_row(), piece_image())
    assert set(masks) == KEYS               # nothing else in it
    for m in masks.values():
        assert m.dtype == bool
        assert m.shape == (SIZE, SIZE)
    assert not masks["satellite"].any()     # clean piece: no holes, no exclusion
    # The piece center sits in no ring: the inner band starts at 0.25 r, the
    # outer at 0.85 r.
    assert not masks["anello_esterno"][int(CY), int(CX)]
    assert not masks["anello_interno"][int(CY), int(CX)]


def test_outer_ring_bounds_honored_about_the_piece_center():
    masks = region_masks(manifest_row(), piece_image())
    # Cardinal rays from the piece center: the 0.85r / 1.06r bounds flip
    # anello_esterno within +-4 px of the exact radii. A ring centered on the
    # crop center instead (36 px away) would fail one direction or the other.
    for off, inside in [(int(R_IN * R) - 4, False), (int(R_IN * R) + 4, True),
                        (int(R_OUT * R) - 4, True), (int(R_OUT * R) + 4, False)]:
        for y, x in cardinal_points(off):
            assert bool(masks["anello_esterno"][y, x]) is inside


def test_inner_ring_bounds_honored_about_the_piece_center():
    masks = region_masks(manifest_row(), piece_image())
    # Cardinal rays: flips at h_in*r = 75 and h_out*r = 102 (0.25 / 0.34
    # of the 300 px piece radius) — the band [1.00, 1.36] x the measured hole
    # edge at 0.25 r, entirely on the rim surface.
    for off, inside in [(int(H_IN * R) - 4, False), (int(H_IN * R) + 4, True),
                        (int(H_OUT * R) - 4, True), (int(H_OUT * R) + 4, False)]:
        for y, x in cardinal_points(off):
            assert bool(masks["anello_interno"][y, x]) is inside
    # The center is NOT in anello_interno; a point at 0.28 r is.
    assert not masks["anello_interno"][int(CY), int(CX)]
    assert masks["anello_interno"][int(CY), int(CX) + int(0.28 * R)]


def test_satellite_exclusion_disk_covers_hole_plus_margin():
    hole_r, hx, hy = 30, CX + 0.6 * R, CY          # hole at 0.6r: detected
    masks = region_masks(manifest_row(), piece_image(holes=[(hole_r, hx, hy)]))
    sat = masks["satellite"]
    assert bool(sat[int(hy), int(hx)]) is True
    # Disk radius = the hole's equivalent-area radius (~30, downscaled-grid
    # sampling moves it well under +-3) + the 16 px margin: True at 43, gone
    # at 50 pins sat_margin_px=16 up to that sampling noise.
    assert bool(sat[int(hy), int(hx) + hole_r + 16 - 3]) is True
    assert bool(sat[int(hy), int(hx) + hole_r + 16 + 4]) is False


def test_satellite_exclusion_applied_to_every_region():
    # One hole inside each band (the inner at 0.28 r, the outer at 0.87 r —
    # both inside the framing hole-radius filter [0.2R, 0.9R]): each drops out
    # of its region, the mirrored point across the piece center stays in.
    hx_in, hx_out = int(CX + 0.28 * R), int(CX + 0.87 * R)
    masks = region_masks(manifest_row(),
                         piece_image(holes=[(30, hx_in, CY), (30, hx_out, CY)]))
    assert masks["satellite"][int(CY), hx_in]
    assert masks["satellite"][int(CY), hx_out]
    assert not masks["anello_interno"][int(CY), hx_in]      # 0.28 r is in-band
    assert masks["anello_interno"][int(CY), int(2 * CX - hx_in)]
    assert not masks["anello_esterno"][int(CY), hx_out]     # 0.87 r is in-band
    assert masks["anello_esterno"][int(CY), int(2 * CX - hx_out)]


def test_content_cannot_drag_the_rings():
    # The retired bordino bait: a dark stub through the crop center, crossing
    # the inner band (rr ~78 at (400, 495), just inside the band's inner edge
    # 0.25 r) — while its centroid (~0.15 r) stays under the satellite
    # hole-radius filter [0.2 R, 0.9 R], so the content creates no exclusion
    # disk and the comparison isolates the rings' content-freedom. Pure
    # geometry about the piece center: both rings pixel-identical to the
    # clean piece's — content cannot drag its own region mask.
    barred_img = piece_image(bars=[(420, 500, 395, 405)])
    assert barred_img[400, 495] == 40       # the bait really crosses the band
    clean = region_masks(manifest_row(), piece_image())
    barred = region_masks(manifest_row(), barred_img)
    assert np.array_equal(barred["anello_interno"], clean["anello_interno"])
    assert np.array_equal(barred["anello_esterno"], clean["anello_esterno"])


def test_nan_bbox_builds_both_rings_on_the_fallback_radius():
    # NaN bbox_d: geometry on the crop rect with the recorded ~730 radius. Its
    # 0.85r = 620 clears every corner of the crop (max rr ~566), so
    # anello_esterno is empty on the fixed crop rect; the inner band
    # 0.25-0.34r (~182-248 px) is a non-empty ring about the crop center.
    masks = region_masks(manifest_row(bbox=(np.nan, np.nan, np.nan)), piece_image())
    assert not masks["anello_esterno"].any()
    assert not masks["satellite"].any()
    assert not masks["anello_interno"][400, 400]
    assert masks["anello_interno"][400, 400 + 215]          # mid-band ~0.295 r
    for off, inside in [(int(0.25 * 730) - 4, False), (int(0.25 * 730) + 4, True),
                        (int(0.34 * 730) - 4, True), (int(0.34 * 730) + 4, False)]:
        assert bool(masks["anello_interno"][400, 400 + off]) is inside


def test_retired_surface_cannot_come_back():
    with raises(TypeError, match="hole_dilation"):
        region_masks(manifest_row(), piece_image(), hole_dilation=30)
    masks = region_masks(manifest_row(), piece_image())
    assert not ({"faccia", "anello", "bordino"} & set(masks))
