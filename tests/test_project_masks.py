#!/usr/bin/env python3
"""project_masks tests: CPU only, synthetic pieces, black-box through the
project_masks seam.

`project_masks` recomputes BOTH rings geometrically on the model's map grid
from the same manifest row + decoded prep-time crop `region_masks` reads — no
native mask dict is ever fed in, so a [::k]-style nearest-sampling disagreement
cannot exist (the retired bordino path is gone, pinned by a TypeError test).
The non-integer 1696->448 and 1696->768 (c6) scalings land where geometry says:
both rings flip at 0.85/1.06 r*s and 0.235/0.265 r*s on every cardinal ray about
the scaled piece center, a satellite hole inside the inner band drops out of it
(exclusion applied to every region), and the satellite disks carry the margin
plus a bleed of at least twice the map sigma so smoothed hole-edge values stay
excluded. Every assertion is independent oracle arithmetic about the piece
geometry. No GPU, no dataset, no real images."""
try:
    from pytest import raises
except ImportError:
    from mini_pytest import raises

import numpy as np
from scipy import ndimage

from pixel_baseline import project_masks
from pixel_testkit import piece_fixtures

SIZE = 1696                              # native crop side
INPUT = 448
S = INPUT / SIZE                         # 0.26415... — deliberately non-integer
CROP = (64, 96, SIZE)                    # crop_x, crop_y, crop_w
BBOX = (280.0, 240.0, 1280.0)            # bbox_x, bbox_y, bbox_d (full frame)
CX = BBOX[0] + BBOX[2] / 2 - CROP[0]     # piece center in crop coords: 856.0
CY = BBOX[1] + BBOX[2] / 2 - CROP[1]     # 784.0 — 64 px off the crop center
R = BBOX[2] / 2                          # 640.0
SIGMA = 4.0                              # the map's gaussian sigma (score_sigma)
R_IN, R_OUT = 0.85, 1.06
H_IN, H_OUT = 0.235, 0.265

KEYS = {"anello_esterno", "anello_interno", "satellite"}

manifest_row, piece_image = piece_fixtures(SIZE, CROP, BBOX)


def cardinal_points(offset, s):
    """Map-grid points at +-offset along the axes from the scaled piece center
    (cx*s, cy*s): the rings are direction-symmetric, so a centering or scaling
    error shows up as direction-dependent answers."""
    mcy, mcx = CY * s, CX * s
    return [(int(round(mcy + offset)), int(round(mcx))),
            (int(round(mcy - offset)), int(round(mcx))),
            (int(round(mcy)), int(round(mcx + offset))),
            (int(round(mcy)), int(round(mcx - offset)))]


def check_ring_flips(proj, s):
    """Both rings flip at their geometry radii about the scaled piece center,
    +-2 map px on every cardinal ray: anello_interno across h_in*r*s and
    h_out*r*s, anello_esterno across r_in*r*s and r_out*r*s. A grid centered on
    the crop center (64 px off natively, ~17 px on the map) or an unscaled
    [::k] grid fails these boundary points."""
    for key, lo, hi in (("anello_interno", H_IN * R * s, H_OUT * R * s),
                        ("anello_esterno", R_IN * R * s, R_OUT * R * s)):
        for off, inside in ((int(round(lo)) - 2, False), (int(round(lo)) + 2, True),
                            (int(round(hi)) - 2, True), (int(round(hi)) + 2, False)):
            for y, x in cardinal_points(off, s):
                assert bool(proj[key][y, x]) is inside


def test_projection_dict_is_exactly_the_two_rings_and_satellite():
    img = piece_image(holes=[(120, CX + 0.5 * R, CY)])
    proj = project_masks(manifest_row(), img, INPUT, SIGMA)
    assert set(proj) == KEYS                # nothing else in it
    for m in proj.values():
        assert m.dtype == bool
        assert m.shape == (INPUT, INPUT)    # img[::4] of the native 1696 would be 424
    # The center sits in no ring; a detected hole still projects to its scaled
    # center and lands in the satellite exclusion.
    mcy, mcx = int(round(CY * S)), int(round(CX * S))
    assert not proj["anello_esterno"][mcy, mcx]
    assert not proj["anello_interno"][mcy, mcx]
    assert proj["satellite"][mcy, int(round((CX + 0.5 * R) * S))]


def test_both_rings_flip_at_the_geometry_radii_on_1696_to_448():
    # Clean piece: the flip probes are pure ring geometry about the scaled
    # center (a hole's exclusion disk would swallow the +x inner-edge probe —
    # satellite interference is the dedicated tests' business).
    proj = project_masks(manifest_row(), piece_image(), INPUT, SIGMA)
    check_ring_flips(proj, S)


def test_both_rings_flip_at_the_geometry_radii_on_1696_to_768():
    # The c6 shape: 1696->768, also non-integer — one knob, the same native
    # geometry re-lands at the scaled coordinates.
    proj = project_masks(manifest_row(), piece_image(), 768, SIGMA)
    assert all(m.shape == (768, 768) for m in proj.values())
    check_ring_flips(proj, 768 / SIZE)


def test_bleed_keeps_smoothed_hole_edge_excluded():
    hole_r = 120
    img = piece_image(holes=[(hole_r, CX + 0.5 * R, CY)])
    proj = project_masks(manifest_row(), img, INPUT, SIGMA)
    hx, hy = (CX + 0.5 * R) * S, CY * S
    plain = (hole_r + 16) * S               # scaled disk edge, bleed-free: ~35.9
    # Oracle value map: exclusion-disk interior high, smoothed with the map's
    # sigma — hole-edge values leak ~2 sigma past `plain`, exactly the leak
    # the bleed rule exists for (margined-only disks would let them through).
    yy, xx = np.mgrid[0:INPUT, 0:INPUT]
    amap = ndimage.gaussian_filter((np.hypot(xx - hx, yy - hy) <= plain).astype(float), SIGMA)
    y = int(round(hy))
    for dist in (plain + 2, plain + 2 * SIGMA - 2):
        x = int(round(hx + dist))
        assert amap[y, x] > 0               # a smoothed hole-edge value lands there
        assert proj["satellite"][y, x]      # the bleed keeps it excluded
    x = int(round(hx + plain + 2 * SIGMA + 4))
    assert not proj["satellite"][y, x]      # disk = margin + 2 sigma bleed, no more


def test_satellite_hole_inside_the_inner_band_is_excluded_from_it():
    # A hole at 0.24 r — inside the inner band [0.235 r, 0.265 r] and inside
    # the framing hole-radius filter [0.2 R, 0.9 R] — is excluded from
    # anello_interno on the map grid (the exclusion applies to every region);
    # the mirrored point across the piece center stays in.
    hx, hy = CX + 0.24 * R, CY
    img = piece_image(holes=[(30, hx, hy)])
    proj = project_masks(manifest_row(), img, INPUT, SIGMA)
    assert proj["satellite"][int(round(hy * S)), int(round(hx * S))]
    assert not proj["anello_interno"][int(round(hy * S)), int(round(hx * S))]
    assert not proj["anello_esterno"][int(round(hy * S)), int(round(hx * S))]
    assert proj["anello_interno"][int(round(hy * S)), int(round((2 * CX - hx) * S))]


def test_retired_nearest_sampling_path_cannot_come_back():
    # The masks-first signature is retired: both rings are recomputed from the
    # geometry on the map grid — no test feeds a native mask dict, and a
    # [::k]-style nearest-sampling disagreement cannot exist.
    with raises(TypeError, match="masks"):
        project_masks(masks={"anello_esterno": None}, row=manifest_row(),
                      img=piece_image(), input_size=INPUT, sigma=SIGMA)
