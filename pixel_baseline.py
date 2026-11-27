#!/usr/bin/env python3
"""Pixel-baseline geometry for the Area1 POC: the region masks the study speaks.

One module owns the pixel-level baseline's region geometry so the notebook
generations stop drifting. The public surface: `region_masks` (per-image
native-resolution masks), `median_template` (the canonical median template of
the training-good), `med_diff_score` (absolute difference from the median
template, smoothed, aggregated under a mask), `region_variant_mask` (the
composed scoring mask for the study's single variant: anelli =
anello_esterno | anello_interno) and `project_masks` (the same three masks
recomputed geometrically on the model's map grid — both rings, no native-mask
input). Only notebooks and tests import it.

The canonical rules encoded here (retiring the drifted in-notebook variants):
the median template is the per-pixel median of a seeded sample of 32
training-good rows, frame-clipped images excluded (the no-exclusion variant
is the retired buggy one), with one template per rotation state —
rotation=False decodes the crops as stored, rotation=True loads them through
the existing aligned loader per the prep-time rule, so a rotated comparison
scores against a rotated reference; anello_esterno is the ring between the
inner and outer radius fractions (0.85–1.06) of the per-image piece radius,
anello_interno the band between h_in and h_out (0.235–0.265 r, equivalent to
[0.94, 1.06] × the measured hole edge at ≈ 0.25 r, almost entirely on the rim
surface) — both pure geometry about the piece
center: image content (dark pixels, components) never influences a region
mask (the content-based faccia and bordino variants are retired); satellite
exclusion disks cover each detected hole plus a margin, applied to every
region. Every knob is a named parameter with the canonical default, and the
fallback radius is the recorded ~730 value as an explicit parameter, never
derived from the framing cache at runtime.

Masks live on the prep-time-rule frame the caller passes in: the decoded
(aligned) crop at native resolution. The manifest row's bbox columns are
full-frame coordinates, so the crop origin translates the piece center into
crop coordinates. Import-safe: no module-level side effects.
"""
from pathlib import Path

import numpy as np
from scipy import ndimage

from framing import crop_of, hole_centroids
from preprocessing import load_frame


def _satellite_holes(img, cx, cy, radius, hole_gray_max, downscale):
    """The detected bolt holes as (x, y, r_hole) native-px triplets: the
    framing hole centroids, each hole's equivalent-area radius from the dark
    component the centroid belongs to on the downscaled frame (nearest
    component when a rounded centroid lands off-mask), scaled back to native
    px: r = sqrt(area / pi) * downscale."""
    small = img[::downscale, ::downscale]
    cents = hole_centroids(small, cx, cy, radius, downscale=downscale)
    if not cents:
        return []
    cxs, cys, rs = cx / downscale, cy / downscale, radius / downscale
    yy, xx = np.mgrid[0:small.shape[0], 0:small.shape[1]]
    dark = (small < hole_gray_max) & (np.hypot(xx - cxs, yy - cys) <= 0.95 * rs)
    lab, n = ndimage.label(dark)
    if n == 0:
        return []
    areas = np.bincount(lab.ravel())
    comps = ndimage.center_of_mass(dark, lab, range(1, n + 1))
    holes = []
    for fx, fy in cents:
        sx, sy = fx / downscale, fy / downscale
        sy_i, sx_i = int(round(sy)), int(round(sx))
        on_grid = 0 <= sy_i < lab.shape[0] and 0 <= sx_i < lab.shape[1]
        lid = lab[sy_i, sx_i] if on_grid else 0
        if lid == 0:
            lid = int(np.argmin([np.hypot(cy_ - sy, cx_ - sx) for cy_, cx_ in comps])) + 1
        holes.append((fx, fy, np.sqrt(areas[lid] / np.pi) * downscale))
    return holes


def _piece_center(row, w, h, fallback_radius):
    """The piece center (cx, cy) and radius r in crop coordinates: the
    manifest row's bbox columns are full-frame coordinates, so the crop
    origin (crop_of) translates the center into crop coordinates; a row
    without a measured bbox (NaN bbox_d) builds the geometry on the fixed
    crop rect with `fallback_radius`."""
    rect = crop_of(row)
    off_x, off_y = (rect[0], rect[1]) if rect else (0, 0)
    d = float(row.bbox_d)
    if np.isfinite(d):
        cx = float(row.bbox_x) + d / 2 - off_x
        cy = float(row.bbox_y) + d / 2 - off_y
        return cx, cy, d / 2
    return w / 2, h / 2, fallback_radius


def _disk_union(shape, disks):
    """Union of disks over an (h, w) grid as one boolean mask: True where
    hypot(x - cx, y - cy) <= r for any (cx, cy, r) disk of `disks`."""
    mask = np.zeros(shape, bool)
    if not disks:
        return mask
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    for cx, cy, r in disks:
        mask |= np.hypot(xx - cx, yy - cy) <= r
    return mask


def _satellite_disks(img, cx, cy, radius, hole_gray_max, sat_margin_px, downscale):
    """Exclusion disks (boolean mask) for the detected bolt holes: one disk
    per hole from `_satellite_holes`, its radius the hole's equivalent-area
    radius plus the margin."""
    return _disk_union(img.shape, [(fx, fy, r_hole + sat_margin_px)
                                   for fx, fy, r_hole
                                   in _satellite_holes(img, cx, cy, radius,
                                                       hole_gray_max, downscale)])


def region_masks(row, img, r_in=0.85, r_out=1.06, h_in=0.235, h_out=0.265,
                 hole_gray_max=80, sat_margin_px=16, fallback_radius=730.0,
                 downscale=4):
    """Per-image region masks for one manifest row + its decoded prep-time
    crop: a dict of three boolean masks shaped like `img` —

    - "anello_esterno": the outer ring, r_in * r <= rr <= r_out * r about the
      piece center;
    - "anello_interno": the inner geometric ring, h_in * r <= rr <=
      h_out * r about the piece center — the band [0.94, 1.06] × the measured
      central-hole edge at ≈ 0.25 r, almost entirely on the rim surface;
    - "satellite": the exclusion disks, one per detected hole with radius
      r_hole + sat_margin_px (r_hole from the hole's equivalent-area radius).

    Pure geometry about the piece center: image content (dark pixels,
    components) never influences a region mask, so a defect cannot drag its
    own region. The satellite exclusion is applied to every region mask, so
    no region score can be polluted by the rotating holes. `r` is bbox_d / 2
    from the row's framing columns; a row without a measured bbox (NaN bbox_d)
    builds the masks on the fixed crop rect with `fallback_radius`. Knob
    defaults are the canonical constants: ring fractions 0.85/1.06, band
    fractions 0.235/0.265, hole gray threshold 80, satellite margin 16, fallback
    radius 730. `downscale` is the hole-detection downsampling of the framing
    module."""
    h, w = img.shape
    cx, cy, r = _piece_center(row, w, h, fallback_radius)
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(xx - cx, yy - cy)
    satellite = _satellite_disks(img, cx, cy, r, hole_gray_max, sat_margin_px, downscale)
    anello_esterno = (rr >= r_in * r) & (rr <= r_out * r)
    anello_interno = (rr >= h_in * r) & (rr <= h_out * r)
    return {"anello_esterno": anello_esterno & ~satellite,
            "anello_interno": anello_interno & ~satellite,
            "satellite": satellite}


def median_template(rows, root, rotation=False, n_median=32, seed=42):
    """Per-pixel median template of the training-good: `n_median` rows sampled
    with `seed` (canonical 32 / 42) from (subset == "good") & (split ==
    "train") with the frame-clipped rows excluded — the no-exclusion variant
    is the retired buggy one. One template per rotation state, built
    independently: rotation=False decodes each sampled row's crop as stored;
    rotation=True loads it through the prep seam (load_frame -> the framing
    aligned loader, the prep-time canonical warp), so a rotated comparison
    scores against a rotated reference. Each row's registered rect is applied
    by the seam; a row without one (the NaN sentinel) contributes its full
    frame."""
    train_good = rows[(rows.subset == "good") & (rows.split == "train")
                      & ~rows.frame_clipped]
    sample = train_good.sample(n_median, random_state=seed)
    crops = [load_frame(Path(root) / row.rel_path, row, rotation=rotation)
             for _, row in sample.iterrows()]
    return np.median(np.stack(crops), axis=0)


def med_diff_score(img, med, mask, sigma):
    """Score of one image against the median template: the max under `mask`
    of the gaussian-smoothed (sigma px) absolute difference. The region
    variants come from composing this with `region_masks` through
    `region_variant_mask` — anelli is anello_esterno | anello_interno — and
    the mask should
    carry the satellite exclusion (the region masks already do)."""
    d = ndimage.gaussian_filter(np.abs(img.astype(np.float32) - med), sigma)
    return float(d[mask].max())


def region_variant_mask(masks, variant):
    """The composed scoring mask for the study's single variant, from one
    `region_masks` dict: "anelli" is the union of the two geometric rings,
    anello_esterno | anello_interno. Any other name — including the retired
    "faccia", "anello", "bordi" and "bordino" — raises ValueError. The one
    canonical definition of the variant composition — callers (the notebooks)
    pass the variant through here instead of hand-composing the masks, so the
    generations cannot drift apart."""
    if variant != "anelli":
        raise ValueError(f"unknown variant {variant!r}: expected 'anelli'")
    return masks["anello_esterno"] | masks["anello_interno"]


def project_masks(row, img, input_size, sigma, r_in=0.85, r_out=1.06,
                  h_in=0.235, h_out=0.265, sat_margin_px=16, hole_gray_max=80,
                  fallback_radius=730.0, downscale=4, bleed_sigma=2.0):
    """Projected region masks on the model's map grid: the same three-mask dict
    as `region_masks`, shaped (input_size, input_size), for masked PatchCore
    aggregation. `row` + crop `img` are the same manifest row + decoded
    prep-time crop `region_masks` reads — no native masks are passed in: both
    rings are pure geometry, recomputed directly on the map grid (the retired
    nearest-sampling path is gone). `sigma` is the map's gaussian smoothing
    sigma (PocConfig.score_sigma).

    1696->448 (crop side -> input_size) is not an integer ratio, so nothing is
    downsampled by slicing: the scale s = input_size / crop width re-derives
    the geometry directly on the map grid with scaled parameters —

    - anello_esterno / anello_interno: each ring recomputed about the scaled
      piece center (a disc at native (cx, cy) lands at (cx*s, cy*s)) — the
      outer between r_in and r_out of the piece radius, the inner between
      h_in and h_out;
    - satellite: one exclusion disk per detected hole, center c*s, radius
      (r_hole + sat_margin_px)*s plus a bleed of bleed_sigma * sigma (default
      2, the approved minimum: the map's gaussian smears hole-edge values
      about 2 sigma past the disk edge, and they must stay excluded).

    The satellite exclusion is applied to every region mask, as natively. Knob
    defaults are the canonical constants of `region_masks`."""
    h, w = img.shape
    s = input_size / w
    cx, cy, r = _piece_center(row, w, h, fallback_radius)
    satellite = _disk_union(
        (input_size, input_size),
        [(fx * s, fy * s, (r_hole + sat_margin_px) * s + bleed_sigma * sigma)
         for fx, fy, r_hole
         in _satellite_holes(img, cx, cy, r, hole_gray_max, downscale)])
    yy, xx = np.mgrid[0:input_size, 0:input_size]
    rr = np.hypot(xx - cx * s, yy - cy * s) / s
    anello_esterno = (rr >= r_in * r) & (rr <= r_out * r)
    anello_interno = (rr >= h_in * r) & (rr <= h_out * r)
    return {"anello_esterno": anello_esterno & ~satellite,
            "anello_interno": anello_interno & ~satellite,
            "satellite": satellite}
