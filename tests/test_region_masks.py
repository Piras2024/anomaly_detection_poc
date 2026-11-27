#!/usr/bin/env python3
"""Region-mask tests: CPU only, synthetic pieces, black-box through region_masks.

One call per image from a manifest row (+ the decoded prep-time crop) returns
exactly the three region masks the study speaks — anello_esterno (the outer
ring), anello_interno (the hole-rim band) and the satellite exclusion. Both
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
H_IN, H_OUT = 0.21, 0.27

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
    # The piece center sits in no ring: the inner band starts at 0.21 r, the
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
    # Cardinal rays: flips at h_in*r = 63 and h_out*r = 81 (0.21 / 0.27 of the
    # 300 px piece radius) — the band hugging the measured hole edge at ~0.25 r.
    for off, inside in [(int(H_IN * R) - 4, False), (int(H_IN * R) + 4, True),
                        (int(H_OUT * R) - 4, True), (int(H_OUT * R) + 4, False)]:
        for y, x in cardinal_points(off):
            assert bool(masks["anello_interno"][y, x]) is inside
    # The center is NOT in anello_interno; a point at 0.24 r is.
    assert not masks["anello_interno"][int(CY), int(CX)]
    assert masks["anello_interno"][int(CY), int(CX) + int(0.24 * R)]
