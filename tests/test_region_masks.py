#!/usr/bin/env python3
"""Region-mask tests: CPU only, synthetic pieces, black-box through region_masks.

One call per image from a manifest row (+ the decoded prep-time crop) returns
exactly the two region masks the study speaks — anello_esterno (the outer
ring) and anello_interno (the inner band around the measured hole edge). Both
rings are pure geometry about the piece center: content (dark bars, the
retired bordino bait, dark satellite holes) cannot drag a mask, and nothing is
excluded anymore — the satellite exclusion retired 2026-11-27: the rings are
geometric and the satellites live outside them. The synthetic piece is a
bright disc on a background with optional dark satellite holes and bars; every
assertion is independent oracle arithmetic about the piece geometry (ring
bounds), never the code's own pipeline. No GPU, no dataset, no real images."""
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
R_IN, R_OUT = 0.90, 1.06
H_IN, H_OUT = 0.25, 0.34
# The geometry is the test's explicit choice: the library takes the fractions
# as required keyword-only arguments (no defaults to lean on).
GEOM = dict(r_in=R_IN, r_out=R_OUT, h_in=H_IN, h_out=H_OUT)

KEYS = {"anello_esterno", "anello_interno"}

manifest_row, piece_image = piece_fixtures(SIZE, CROP, BBOX)


def cardinal_points(off):
    """(y, x) points +-off along both axes from the piece center (CY, CX)."""
    cy, cx = int(CY), int(CX)
    return [(cy + off, cx), (cy - off, cx), (cy, cx + off), (cy, cx - off)]


def test_region_dict_has_exactly_the_two_rings():
    masks = region_masks(manifest_row(), piece_image(), **GEOM)
    assert set(masks) == KEYS               # nothing else in it: no satellite key
    for m in masks.values():
        assert m.dtype == bool
        assert m.shape == (SIZE, SIZE)
    # The piece center sits in no ring: the inner band starts at 0.25 r, the
    # outer at 0.90 r.
    assert not masks["anello_esterno"][int(CY), int(CX)]
    assert not masks["anello_interno"][int(CY), int(CX)]


def test_outer_ring_bounds_honored_about_the_piece_center():
    masks = region_masks(manifest_row(), piece_image(), **GEOM)
    # Cardinal rays from the piece center: the 0.90r / 1.06r bounds flip
    # anello_esterno within +-4 px of the exact radii. A ring centered on the
    # crop center instead (36 px away) would fail one direction or the other.
    for off, inside in [(int(R_IN * R) - 4, False), (int(R_IN * R) + 4, True),
                        (int(R_OUT * R) - 4, True), (int(R_OUT * R) + 4, False)]:
        for y, x in cardinal_points(off):
            assert bool(masks["anello_esterno"][y, x]) is inside


def test_inner_ring_bounds_honored_about_the_piece_center():
    masks = region_masks(manifest_row(), piece_image(), **GEOM)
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


def test_dark_hole_inside_a_band_is_not_removed():
    # The satellite exclusion retired: a dark hole's pixels stay in whatever
    # band they geometrically fall in — no exclusion anymore. One hole inside
    # each band (the inner at 0.28 r, the outer at 0.95 r): each stays in its
    # band, and both rings come out pixel-identical to the clean piece's.
    hx_in, hx_out = int(CX + 0.28 * R), int(CX + 0.95 * R)
    holed = region_masks(manifest_row(),
                         piece_image(holes=[(30, hx_in, CY), (30, hx_out, CY)]),
                         **GEOM)
    assert holed["anello_interno"][int(CY), hx_in]      # 0.28 r is in-band
    assert holed["anello_esterno"][int(CY), hx_out]     # 0.95 r is in-band
    clean = region_masks(manifest_row(), piece_image(), **GEOM)
    assert np.array_equal(holed["anello_interno"], clean["anello_interno"])
    assert np.array_equal(holed["anello_esterno"], clean["anello_esterno"])


def test_content_cannot_drag_the_rings():
    # The retired bordino bait: a dark stub through the crop center, crossing
    # the inner band (rr ~78 at (400, 495), just inside the band's inner edge
    # 0.25 r). Pure geometry about the piece center: both rings pixel-identical
    # to the clean piece's — content cannot drag its own region mask.
    barred_img = piece_image(bars=[(420, 500, 395, 405)])
    assert barred_img[400, 495] == 40       # the bait really crosses the band
    clean = region_masks(manifest_row(), piece_image(), **GEOM)
    barred = region_masks(manifest_row(), barred_img, **GEOM)
    assert np.array_equal(barred["anello_interno"], clean["anello_interno"])
    assert np.array_equal(barred["anello_esterno"], clean["anello_esterno"])


def test_nan_bbox_builds_both_rings_on_the_fallback_radius():
    # NaN bbox_d: geometry on the crop rect with the recorded ~730 radius. Its
    # 0.90r = 657 clears every corner of the crop (max rr ~566), so
    # anello_esterno is empty on the fixed crop rect; the inner band
    # 0.25-0.34r (~182-248 px) is a non-empty ring about the crop center.
    masks = region_masks(manifest_row(bbox=(np.nan, np.nan, np.nan)),
                         piece_image(), **GEOM)
    assert not masks["anello_esterno"].any()
    assert not masks["anello_interno"][400, 400]
    assert masks["anello_interno"][400, 400 + 215]          # mid-band ~0.295 r
    for off, inside in [(int(0.25 * 730) - 4, False), (int(0.25 * 730) + 4, True),
                        (int(0.34 * 730) - 4, True), (int(0.34 * 730) + 4, False)]:
        assert bool(masks["anello_interno"][400, 400 + off]) is inside


def test_retired_surface_cannot_come_back():
    with raises(TypeError, match="hole_dilation"):
        region_masks(manifest_row(), piece_image(), **GEOM, hole_dilation=30)
    # The retired satellite knobs cannot come back either: unknown keywords
    # fail loudly (TypeError naming the knob). Explicit try/except:
    # mini_pytest's raises cannot flag a missing exception.
    for retired in ("sat_margin_px", "hole_gray_max", "downscale"):
        try:
            region_masks(manifest_row(), piece_image(), **GEOM, **{retired: 1})
        except TypeError as e:
            assert retired in str(e), (retired, str(e))
        else:
            raise AssertionError(f"retired knob {retired!r} was accepted")
    masks = region_masks(manifest_row(), piece_image(), **GEOM)
    assert not ({"faccia", "anello", "bordino", "satellite"} & set(masks))


def test_geometry_fractions_are_experiment_owned_no_defaults():
    # The design pin: pixel_baseline owns the mask mechanism, not the geometry.
    # The fractions are required keyword-only parameters (no defaults), so a
    # caller cannot silently score someone else's geometry and a notebook knob
    # cannot drift against a library default that does not exist.
    from inspect import Parameter, signature

    from pixel_baseline import project_masks

    for fn in (region_masks, project_masks):
        params = signature(fn).parameters
        for knob in ("r_in", "r_out", "h_in", "h_out"):
            assert params[knob].kind is Parameter.KEYWORD_ONLY
            assert params[knob].default is Parameter.empty
