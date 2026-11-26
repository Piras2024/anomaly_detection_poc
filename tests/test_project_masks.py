#!/usr/bin/env python3
"""project_masks tests: CPU only, synthetic pieces, black-box through the
region_masks -> project_masks seam.

The native masks from `region_masks` for one manifest row (+ its decoded
prep-time crop) project onto the model's map grid: the non-integer 1696->448
scaling lands where geometry says (the native disc at (cx, cy) projects to the
scaled center), the satellite disks carry the margin plus a bleed of at least
twice the map sigma so smoothed hole-edge values stay excluded, and bordino
reaches the grid by nearest sampling of the native mask — never [::k] slicing.
Every assertion is independent oracle arithmetic about the piece geometry.
No GPU, no dataset, no real images."""
import numpy as np
import pandas as pd
from scipy import ndimage

from pixel_baseline import project_masks, region_masks

SIZE = 1696                              # native crop side: the 1696->448 case
INPUT = 448
S = INPUT / SIZE                         # 0.26415... — deliberately non-integer
CROP = (64, 96, SIZE)                    # crop_x, crop_y, crop_w
BBOX = (280.0, 240.0, 1280.0)            # bbox_x, bbox_y, bbox_d (full frame)
CX = BBOX[0] + BBOX[2] / 2 - CROP[0]     # piece center in crop coords: 856.0
CY = BBOX[1] + BBOX[2] / 2 - CROP[1]     # 784.0 — 64 px off the crop center
R = BBOX[2] / 2                          # 640.0
SIGMA = 4.0                              # the map's gaussian sigma (score_sigma)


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


def cardinal_points(offset_x, offset_y=0.0):
    """Map-grid points at +-offset_x / +-offset_y along the axes from the
    scaled piece center (cx*s, cy*s): the disc is direction-symmetric, so a
    centering or scaling error shows up as direction-dependent answers."""
    mcy, mcx = CY * S, CX * S
    return [(int(round(mcy + offset_y)), int(round(mcx + offset_x))),
            (int(round(mcy + offset_y)), int(round(mcx - offset_x))),
            (int(round(mcy + offset_x)), int(round(mcx + offset_y))),
            (int(round(mcy - offset_x)), int(round(mcx + offset_y)))]


def test_projection_on_non_integer_grid_lands_where_geometry_says():
    hole_r = 120
    img = piece_image(holes=[(hole_r, CX + 0.5 * R, CY)])
    proj = project_masks(region_masks(manifest_row(), img), manifest_row(), img, INPUT, SIGMA)
    assert set(proj) == {"faccia", "anello", "bordino", "satellite"}
    for m in proj.values():
        assert m.dtype == bool
        assert m.shape == (INPUT, INPUT)   # img[::4] of the native 1696 would be 424
    # The native disc at (CX, CY) projects to the scaled center (cx*s, cy*s):
    # faccia holds there and flips to anello across 0.85*r*s, then out at
    # 1.06*r*s, on every cardinal ray. A grid centered on the crop center
    # (64 px off natively, ~17 px on the map) or an unscaled [::k] grid fails
    # these boundary points.
    inner, outer = 0.85 * R * S, 1.06 * R * S
    assert proj["faccia"][int(round(CY * S)), int(round(CX * S))]
    for y, x in cardinal_points(int(round(inner)) - 2):
        assert proj["faccia"][y, x] and not proj["anello"][y, x]
    for y, x in cardinal_points(int(round(inner)) + 2):
        assert not proj["faccia"][y, x] and proj["anello"][y, x]
    for y, x in cardinal_points(int(round(outer)) - 2):
        assert proj["anello"][y, x] and not proj["faccia"][y, x]
    for y, x in cardinal_points(int(round(outer)) + 2):
        assert not proj["faccia"][y, x] and not proj["anello"][y, x]
    # The satellite hole projects to its scaled center c*s and is excluded
    # from every region there; the point mirrored across the piece center
    # stays in faccia.
    hx, hy = CX + 0.5 * R, CY
    assert proj["satellite"][int(round(hy * S)), int(round(hx * S))]
    assert not proj["faccia"][int(round(hy * S)), int(round(hx * S))]
    assert not proj["anello"][int(round(hy * S)), int(round(hx * S))]
    assert not proj["bordino"][int(round(hy * S)), int(round(hx * S))]
    assert proj["faccia"][int(round(CY * S)), int(round((2 * CX - hx) * S))]


def test_bleed_keeps_smoothed_hole_edge_excluded():
    hole_r = 120
    img = piece_image(holes=[(hole_r, CX + 0.5 * R, CY)])
    proj = project_masks(region_masks(manifest_row(), img), manifest_row(), img, INPUT, SIGMA)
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


def test_bordino_reaches_map_grid_by_nearest_sampling():
    # Dark bar off-center — its centroid sits beyond the hole-radius filter
    # ([0.2R, 0.9R]), so it is no satellite — and bright elsewhere: the crop
    # center misses it, the canonical fallback makes the bar the bordino,
    # dilation baked in natively.
    img = piece_image(bars=[(0, 240, 843, 853)])
    masks = region_masks(manifest_row(), img)
    proj = project_masks(masks, manifest_row(), img, INPUT, SIGMA)
    assert not proj["satellite"].any()
    # Nearest sampling of the native mask, the spec formula pixel for pixel —
    # a [::k] downsample of the native bordino would be 424 px and disagree.
    yy, xx = np.mgrid[0:INPUT, 0:INPUT]
    oracle = masks["bordino"][(yy / S).astype(int), (xx / S).astype(int)]
    assert np.array_equal(proj["bordino"], oracle)
    # ...and it lands where geometry says: bar interior and dilation reach on
    # the map grid, unclamped past the outer ring radius (rr ~855 native px).
    assert proj["bordino"][int(round(848 * S)), int(round(50 * S))]
    assert proj["bordino"][int(round(875 * S)), int(round(100 * S))]
    assert not proj["bordino"][int(round(890 * S)), int(round(100 * S))]
    assert proj["bordino"][int(round(848 * S)), 1]


def test_ring_and_satellite_geometry_follow_input_size():
    hole_r = 120
    img = piece_image(holes=[(hole_r, CX + 0.5 * R, CY)])
    masks = region_masks(manifest_row(), img)
    row = manifest_row()
    for size in (224, 448):                 # one knob: the same native geometry
        s = size / SIZE                     # re-lands at the scaled coordinates
        proj = project_masks(masks, row, img, size, SIGMA)
        assert all(m.shape == (size, size) for m in proj.values())
        mcy, mcx = CY * s, CX * s
        inner = 0.85 * R * s
        assert proj["faccia"][int(round(mcy)), int(round(mcx))]
        assert proj["faccia"][int(round(mcy)), int(round(mcx + inner - 2))]
        assert not proj["faccia"][int(round(mcy)), int(round(mcx + inner + 2))]
        assert proj["anello"][int(round(mcy)), int(round(mcx + inner + 2))]
        hole_x, hole_y = (CX + 0.5 * R) * s, CY * s
        assert proj["satellite"][int(round(hole_y)), int(round(hole_x))]
        assert not proj["faccia"][int(round(hole_y)), int(round(hole_x))]
