#!/usr/bin/env python3
"""Pixel-baseline geometry for the Area1 POC: the region masks the study speaks.

One module owns the pixel-level baseline's region geometry so the notebook
generations stop drifting. The public surface: `region_masks` (per-image
native-resolution masks), `median_template` (the canonical median template of
the training-good), `med_diff_score` (absolute difference from the median
template, smoothed, aggregated under a mask), `region_variant_mask` (the
composed scoring mask for the study's variants: faccia, anello, or bordi =
anello | bordino) and `project_masks` (projection of those masks onto the
model's map grid). Only notebooks and tests import it.

The canonical rules encoded here (retiring the drifted in-notebook variants):
the median template is the per-pixel median of a seeded sample of 32
training-good rows, frame-clipped images excluded (the no-exclusion variant
is the retired buggy one), with one template per rotation state —
rotation=False decodes the crops as stored, rotation=True loads them through
the existing aligned loader per the prep-time rule, so a rotated comparison
scores against a rotated reference; faccia is the inner disc, anello the ring
between the inner and outer radius fractions of the per-image piece radius;
bordino is the dark component containing the crop center (fallback: the
component nearest the center when the center misses), dilated, unclamped by
the ring — the dilate-all-components variant is retired; satellite exclusion
disks cover each detected hole plus a margin, applied to every region. Every
knob is a named parameter with the canonical default, and the fallback radius
is the recorded ~730 value as an explicit parameter, never derived from the
framing cache at runtime.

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


def _bordino(img, hole_gray_max, hole_dilation):
    """The dark component containing the crop center, dilated — unclamped by
    the ring. When the center lands on no dark component, the component whose
    centroid is nearest the center wins (the canonical fallback); no dark
    component at all leaves the mask empty."""
    h, w = img.shape
    dark = img < hole_gray_max
    lab, n = ndimage.label(dark)
    if n == 0:
        return np.zeros(img.shape, bool)
    cid = lab[h // 2, w // 2]
    if cid == 0:
        cents = ndimage.center_of_mass(dark, lab, range(1, n + 1))
        cid = int(np.argmin([np.hypot(c[0] - h / 2, c[1] - w / 2) for c in cents])) + 1
    return ndimage.binary_dilation(lab == cid, iterations=hole_dilation)


def region_masks(row, img, r_in=0.85, r_out=1.06, hole_gray_max=80,
                 hole_dilation=30, sat_margin_px=16, fallback_radius=730.0,
                 downscale=4):
    """Per-image region masks for one manifest row + its decoded prep-time
    crop: a dict of four boolean masks shaped like `img` —

    - "faccia": inner disc, rr <= r_in * r about the piece center;
    - "anello": ring, r_in * r <= rr <= r_out * r;
    - "bordino": the dilated dark component containing the crop center
      (fallback: the component nearest the center), unclamped by the ring;
    - "satellite": the exclusion disks, one per detected hole with radius
      r_hole + sat_margin_px (r_hole from the hole's equivalent-area radius).

    The satellite exclusion is applied to every region mask, so no region
    score can be polluted by the rotating holes. `r` is bbox_d / 2 from the
    row's framing columns; a row without a measured bbox (NaN bbox_d) builds
    the masks on the fixed crop rect with `fallback_radius`. Knob defaults
    are the canonical constants: ring fractions 0.85/1.06, hole gray
    threshold 80, hole dilation 30, satellite margin 16, fallback radius
    730. `downscale` is the hole-detection downsampling of the framing
    module."""
    h, w = img.shape
    cx, cy, r = _piece_center(row, w, h, fallback_radius)
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(xx - cx, yy - cy)
    satellite = _satellite_disks(img, cx, cy, r, hole_gray_max, sat_margin_px, downscale)
    bordino = _bordino(img, hole_gray_max, hole_dilation)
    faccia = rr <= r_in * r
    anello = (rr >= r_in * r) & (rr <= r_out * r)
    return {"faccia": faccia & ~satellite, "anello": anello & ~satellite,
            "bordino": bordino & ~satellite, "satellite": satellite}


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
    `region_variant_mask` — bordi is anello | bordino — and the mask should
    carry the satellite exclusion (the region masks already do)."""
    d = ndimage.gaussian_filter(np.abs(img.astype(np.float32) - med), sigma)
    return float(d[mask].max())


def region_variant_mask(masks, variant):
    """The composed scoring mask for the study's variants, from one
    `region_masks` dict: "faccia" is the inner disc, "anello" the outer ring,
    "bordi" the ring plus the central-hole bordino (anello | bordino). An
    unknown variant raises ValueError. The one canonical definition of the
    variant composition — callers (the notebooks) pass the variant through
    here instead of hand-composing the masks, so the generations cannot
    drift apart."""
    if variant == "faccia":
        return masks["faccia"]
    if variant == "anello":
        return masks["anello"]
    if variant == "bordi":
        return masks["anello"] | masks["bordino"]
    raise ValueError(f"unknown variant {variant!r}: expected 'faccia', 'anello' or 'bordi'")


def project_masks(masks, row, img, input_size, sigma, r_in=0.85, r_out=1.06,
                  sat_margin_px=16, hole_gray_max=80, fallback_radius=730.0,
                  downscale=4, bleed_sigma=2.0):
    """Projected region masks on the model's map grid: the same four-mask dict
    as `region_masks`, shaped (input_size, input_size), for masked PatchCore
    aggregation. `masks` is the native dict `region_masks` returned for the
    same row + crop `img`; `sigma` is the map's gaussian smoothing sigma
    (PocConfig.score_sigma).

    1696->448 (crop side -> input_size) is not an integer ratio, so nothing is
    downsampled by slicing: the scale s = input_size / crop width re-derives
    the geometry directly on the map grid with scaled parameters —

    - faccia/anello: the ring recomputed in native px about the scaled piece
      center (a disc at native (cx, cy) lands at (cx*s, cy*s));
    - satellite: one exclusion disk per detected hole, center c*s, radius
      (r_hole + sat_margin_px)*s plus a bleed of bleed_sigma * sigma (default
      2, the approved minimum: the map's gaussian smears hole-edge values
      about 2 sigma past the disk edge, and they must stay excluded);
    - bordino: nearest sampling of the native mask onto the map grid — the
      dilation is baked in natively, no scaled-parameter recomputation.

    The satellite exclusion is applied to every region mask, as natively. Knob
    defaults are the canonical constants of `region_masks`."""
    h, w = img.shape
    s = input_size / w
    cx, cy, r = _piece_center(row, w, h, fallback_radius)
    yy, xx = np.mgrid[0:input_size, 0:input_size]
    rr = np.hypot(xx - cx * s, yy - cy * s) / s
    faccia = rr <= r_in * r
    anello = (rr >= r_in * r) & (rr <= r_out * r)
    satellite = _disk_union(
        (input_size, input_size),
        [(fx * s, fy * s, (r_hole + sat_margin_px) * s + bleed_sigma * sigma)
         for fx, fy, r_hole
         in _satellite_holes(img, cx, cy, r, hole_gray_max, downscale)])
    ny, nx = (yy / s).astype(int), (xx / s).astype(int)
    bordino = masks["bordino"][ny, nx]
    return {"faccia": faccia & ~satellite, "anello": anello & ~satellite,
            "bordino": bordino & ~satellite, "satellite": satellite}
