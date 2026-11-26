#!/usr/bin/env python3
"""Pixel-baseline geometry for the Area1 POC: the region masks the study speaks.

One module owns the pixel-level baseline's region geometry so the notebook
generations stop drifting. The public surface grows to three functions:
`region_masks` (per-image native-resolution masks — this module today),
`project_masks` (projection of those masks onto the model's map grid) and
`med_diff_score` (absolute difference from the median template, smoothed,
aggregated under a mask). Only notebooks and tests import it.

The canonical rules encoded here (retiring the drifted in-notebook variants):
faccia is the inner disc, anello the ring between the inner and outer radius
fractions of the per-image piece radius; bordino is the dark component
containing the crop center (fallback: the component nearest the center when
the center misses), dilated, unclamped by the ring — the dilate-all-components
variant is retired; satellite exclusion disks cover each detected hole plus a
margin, applied to every region. Every knob is a named parameter with the
canonical default, and the fallback radius is the recorded ~730 value as an
explicit parameter, never derived from the framing cache at runtime.

Masks live on the prep-time-rule frame the caller passes in: the decoded
(aligned) crop at native resolution. The manifest row's bbox columns are
full-frame coordinates, so the crop origin translates the piece center into
crop coordinates. Import-safe: no module-level side effects.
"""
import numpy as np
from scipy import ndimage

from framing import crop_of, hole_centroids


def _satellite_disks(img, cx, cy, radius, hole_gray_max, sat_margin_px, downscale):
    """Exclusion disks (boolean mask) for the detected bolt holes: the framing
    hole centroids, each disk's radius the hole's equivalent-area radius plus
    the margin. The area comes from the dark component each centroid belongs
    to on the downscaled frame (nearest component when a rounded centroid
    lands off-mask), scaled back to native px: r = sqrt(area / pi) * downscale."""
    h, w = img.shape
    mask = np.zeros((h, w), bool)
    small = img[::downscale, ::downscale]
    cents = hole_centroids(small, cx, cy, radius, downscale=downscale)
    if not cents:
        return mask
    cxs, cys, rs = cx / downscale, cy / downscale, radius / downscale
    yy, xx = np.mgrid[0:small.shape[0], 0:small.shape[1]]
    dark = (small < hole_gray_max) & (np.hypot(xx - cxs, yy - cys) <= 0.95 * rs)
    lab, n = ndimage.label(dark)
    if n == 0:
        return mask
    areas = np.bincount(lab.ravel())
    comps = ndimage.center_of_mass(dark, lab, range(1, n + 1))
    yy, xx = np.mgrid[0:h, 0:w]
    for fx, fy in cents:
        sx, sy = fx / downscale, fy / downscale
        sy_i, sx_i = int(round(sy)), int(round(sx))
        on_grid = 0 <= sy_i < lab.shape[0] and 0 <= sx_i < lab.shape[1]
        lid = lab[sy_i, sx_i] if on_grid else 0
        if lid == 0:
            lid = int(np.argmin([np.hypot(cy_ - sy, cx_ - sx) for cy_, cx_ in comps])) + 1
        r_hole = np.sqrt(areas[lid] / np.pi) * downscale
        mask |= np.hypot(xx - fx, yy - fy) <= r_hole + sat_margin_px
    return mask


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
    rect = crop_of(row)
    off_x, off_y = (rect[0], rect[1]) if rect else (0, 0)
    d = float(row.bbox_d)
    if np.isfinite(d):
        cx = float(row.bbox_x) + d / 2 - off_x
        cy = float(row.bbox_y) + d / 2 - off_y
        r = d / 2
    else:
        cx, cy, r = w / 2, h / 2, fallback_radius
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(xx - cx, yy - cy)
    satellite = _satellite_disks(img, cx, cy, r, hole_gray_max, sat_margin_px, downscale)
    bordino = _bordino(img, hole_gray_max, hole_dilation)
    faccia = rr <= r_in * r
    anello = (rr >= r_in * r) & (rr <= r_out * r)
    return {"faccia": faccia & ~satellite, "anello": anello & ~satellite,
            "bordino": bordino & ~satellite, "satellite": satellite}
