#!/usr/bin/env python3
"""The prep-time rule gets one owner: every image a consumer touches is
prepared the same way — decode to grayscale, canonical rotation to the
bolt-hole orientation, registered crop, optional square resize — behind one
public function, load_frame(path, row, *, rotation=False, crop=True,
resize=None, prep_variant="none") -> grayscale numpy array (a (3, H, W)
uint8 stack under the channels variant). One call,
visible in one line: a researcher prepares any image the same way
everywhere, and a prep-rule fix lands once for the dataset, the tiled
scorer, the pixel baseline and the notebooks.

Naming split: the module is named after the CV-standard term (preprocessing);
the domain concept remains the prep-time rule as defined in GLOSSARY.md —
prose and specs keep saying prep-time rule.

Composition, not absorption: the canonical-rotation warp stays in
framing.load_aligned (which owns the angle-0 fallback for unregistered rows
and fills warped-out regions with the image's own background median, never
black), the crop sentinel stays in framing.crop_of (a row without crop columns
means no crop) and the frame dimensions in framing.FRAME_W/FRAME_H. The module
adds no warp version of its own (no free parameters beyond its arguments), so
the framing pipeline version keeps covering measurement + warp as one unit.
The seam ends at the grayscale array plus optional square bilinear resize:
normalization and tensor construction stay with the consumers.

Prep-time variants compose in the same seam, as one prep_variant knob applied
to the prepared crop before the square resize: PREP_VARIANTS is the ordered
registry of the allowed names and their study parameter constants, and each
variant is a pure, stateless image-to-image step on the crop — "none" is the
plain rule, bit for bit, and unknown names are rejected loudly before any
work. Two documented exceptions to that composition: the channels variant
stacks (grayscale, CLAHE, absolute Sobel magnitude) at the native crop
resolution and widens the seam's return to a (3, H, W) uint8 array resized
per channel, and the polar512 variant replaces the crop+resize pair entirely
with the full-disc unwrap of the decoded frame. The recipe carries the name;
nothing else ever hardcodes it.

Import-safe: no module-level side effects, no notebook state.

Fit-time augmentation composes here too, as one pure view function beside
load_frame: augment_view(arr, policy, seed) maps a prepared grayscale array
to one augmented view (policy "geo": full-circle rotation with the image's
own background-median fill plus a uniform three-way flip; "geo_photo": the
same geometric draws plus bounded photometric jitter at the study's fixed
ranges), and view_seed(aug_seed, image_index, epoch) derives the
per-(image, epoch) seed the fit wiring calls it with. The view never sees
loaders, extractors, tiles or the dataset tree.
"""
import hashlib

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

from framing import FRAME_H, FRAME_W, background_median_fill, crop_of, load_aligned

VIEW_POLICIES = ("geo", "geo_photo")
VIEW_BRIGHTNESS = 0.10
VIEW_CONTRAST = 0.10
VIEW_GAMMA = (0.8, 1.25)
VIEW_NOISE_SIGMA = 0.02
VIEW_BLUR_SIGMA = 1.0

PREP_VARIANTS = {
    "none": {},
    "flatfield": {"sigma": 60.0},
    "clahe": {"clip_limit": 2.0, "tile_grid": (8, 8)},
    "flatbg": {},
    "lanczos": {},
    "channels": {"sobel_scale": 0.25},
    "polar512": {"angles": 512, "radii": 512},
}


def _background_fill(arr):
    """Fill value for warped-out regions of a prepared array — the convention
    framing.load_aligned established, through the one shared helper
    (framing.background_median_fill) called with the array's own center and
    inscribed circle. The image's own background, never black borders the
    bank would learn as good appearance."""
    h, w = arr.shape
    return background_median_fill(arr, center=(w / 2, h / 2), diameter=min(h, w))


def view_seed(aug_seed, image_index, epoch):
    """Derived seed for one augmented view — deterministic in
    (aug_seed, image_index, epoch): same inputs give the same seed, different
    (image, epoch) draws differ, so two fits from the same recipe and manifest
    produce bit-identical banks while every (image, epoch) pair draws its own
    view. The recipe carries aug_seed alone; the fit wiring derives the rest.
    """
    payload = f"{int(aug_seed)}:{int(image_index)}:{int(epoch)}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def augment_view(arr, policy, seed):
    """One augmented view of a prepared grayscale array (load_frame's return
    type, uint8): shape and dtype in, shape and dtype out, no state. Policy
    "geo" draws, in order from the derived seed: rotation uniform over the
    full 0-360 circle (bicubic about the array center, warped-out areas filled
    with the image's own background median) and a flip uniform over
    {none, horizontal, vertical}. Policy "geo_photo" continues the same draws
    with the photometric pass at the study's fixed ranges, drawn in order:
    brightness factor uniform in 1 ± VIEW_BRIGHTNESS, contrast factor uniform
    in 1 ± VIEW_CONTRAST (linear about the view's own mean), gamma uniform in
    VIEW_GAMMA, Gaussian noise sigma uniform in [0, VIEW_NOISE_SIGMA of the
    8-bit range] and blur sigma uniform in [0, VIEW_BLUR_SIGMA] px. Identical
    inputs and seed give bit-identical outputs; unknown policy names are
    rejected loudly.
    """
    if policy not in VIEW_POLICIES:
        raise ValueError(
            f"unknown view policy {policy!r} (allowed: {list(VIEW_POLICIES)})")
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0.0, 360.0)
    flip = int(rng.integers(0, 3))
    img = Image.fromarray(arr, mode="L")
    img = img.rotate(angle, resample=Image.BICUBIC, fillcolor=_background_fill(arr))
    if flip == 1:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    elif flip == 2:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
    if policy == "geo_photo":
        brightness = rng.uniform(1.0 - VIEW_BRIGHTNESS, 1.0 + VIEW_BRIGHTNESS)
        contrast = rng.uniform(1.0 - VIEW_CONTRAST, 1.0 + VIEW_CONTRAST)
        gamma = rng.uniform(VIEW_GAMMA[0], VIEW_GAMMA[1])
        noise_sigma = rng.uniform(0.0, VIEW_NOISE_SIGMA * 255.0)
        blur_sigma = rng.uniform(0.0, VIEW_BLUR_SIGMA)
        x = np.asarray(img).astype(np.float64)
        x = x * brightness
        mean = x.mean()
        x = (x - mean) * contrast + mean
        x = 255.0 * (np.clip(x, 0.0, 255.0) / 255.0) ** gamma
        x = x + rng.normal(0.0, noise_sigma, x.shape)
        x = np.clip(x, 0.0, 255.0)
        img = Image.fromarray(x.astype(np.uint8), mode="L")
        if blur_sigma > 0.0:
            img = img.filter(ImageFilter.GaussianBlur(radius=float(blur_sigma)))
    return np.asarray(img)


def _prep_flatfield(arr, row, origin, params):
    """High-pass illumination correction of a prepared crop: subtract the
    Gaussian blur of the crop itself at the registry sigma (full-frame scale),
    restore the crop's own mean, clip back to the 8-bit range — low-frequency
    shading between trays and sessions goes, defect structure stays. Float64
    compute, then the study's clip-then-truncate uint8 convention."""
    x = arr.astype(np.float64)
    mean = x.mean()
    x = x - ndimage.gaussian_filter(x, params["sigma"]) + mean
    return np.clip(x, 0.0, 255.0).astype(np.uint8)


def _prep_clahe(arr, row, origin, params):
    """Contrast-limited adaptive histogram equalization of a prepared crop,
    hand-rolled on the existing numpy/scipy stack: each tile's histogram is
    clipped at the registry clip limit (clip_limit times the tile's mean bin
    height, the common CLAHE convention) with the clipped excess spread evenly
    over all bins, the clipped CDF is the tile's mapping, and the mappings of
    the four surrounding tile centers are bilinearly interpolated at each
    pixel — local contrast expands where the crop concentrates, noise never
    runs away. Deterministic, no external dependency."""
    h, w = arr.shape
    gh, gw = params["tile_grid"]
    ys = np.linspace(0, h, gh + 1).astype(int)
    xs = np.linspace(0, w, gw + 1).astype(int)
    luts = np.empty((gh, gw, 256), dtype=np.float64)
    for i in range(gh):
        for j in range(gw):
            tile = arr[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            area = float(tile.size)
            hist = np.bincount(tile.ravel(), minlength=256).astype(np.float64)
            tau = params["clip_limit"] * area / 256.0
            excess = float(np.clip(hist - tau, 0.0, None).sum())
            cdf = np.cumsum(np.minimum(hist, tau) + excess / 256.0) / area
            luts[i, j] = 255.0 * cdf
    cy = (ys[:-1] + ys[1:]) / 2.0
    cx = (xs[:-1] + xs[1:]) / 2.0
    ry = np.clip(np.arange(h), cy[0], cy[-1])
    rx = np.clip(np.arange(w), cx[0], cx[-1])
    iy = np.clip(np.searchsorted(cy, ry, side="right") - 1, 0, gh - 2)
    ix = np.clip(np.searchsorted(cx, rx, side="right") - 1, 0, gw - 2)
    ty = (ry - cy[iy]) / (cy[iy + 1] - cy[iy])
    tx = (rx - cx[ix]) / (cx[ix + 1] - cx[ix])
    v = ((1.0 - ty[:, None]) * ((1.0 - tx[None, :]) * luts[iy[:, None], ix[None, :], arr]
                                + tx[None, :] * luts[iy[:, None], ix[None, :] + 1, arr])
         + ty[:, None] * ((1.0 - tx[None, :]) * luts[(iy + 1)[:, None], ix[None, :], arr]
                          + tx[None, :] * luts[(iy + 1)[:, None], ix[None, :] + 1, arr]))
    return np.clip(v, 0.0, 255.0).astype(np.uint8)


def _disc_center(row, d, origin):
    """Measured piece-disc center in array coordinates, the one derivation
    the disc geometry variants share: the manifest bbox columns are
    full-frame, so the center is (bbox_x + d/2, bbox_y + d/2) with radius
    d/2, translated by the crop origin the seam actually applied."""
    return (float(row.bbox_x) + d / 2.0 - origin[0],
            float(row.bbox_y) + d / 2.0 - origin[1])


def _prep_flatbg(arr, row, origin, params):
    """Pixels outside the measured piece disc set to the image's own background
    median through the one shared convention (framing.background_median_fill)
    — never black borders the bank would learn as good appearance. The disc
    center is _disc_center's (bbox_x + bbox_d/2, bbox_y + bbox_d/2) with
    radius bbox_d/2. A row without a measured bbox (NaN bbox_d) passes
    through unchanged — the crop fallback owns that case, flagged upstream by
    framing."""
    d = float(row.bbox_d)
    if not np.isfinite(d):
        return arr
    cx, cy = _disc_center(row, d, origin)
    outside = np.hypot(np.arange(arr.shape[1])[None, :] - cx,
                       np.arange(arr.shape[0])[:, None] - cy) > d / 2.0
    out = arr.copy()
    out[outside] = background_median_fill(arr, center=(cx, cy), diameter=d)
    return out


def _prep_channels(arr, row, origin, params):
    """The informative 3-channel input for the consumers' normalize-to-tensor
    tail: (grayscale, CLAHE, absolute Sobel magnitude) stacked at the native
    crop resolution — channel 0 is the prepared crop itself, channel 1 reuses
    the clahe variant's own implementation and registry constants, channel 2
    takes the per-axis scipy.ndimage.sobel responses of the crop in float64,
    combines them with np.hypot and scales by the registry sobel_scale —
    255 / (4 × 255), the full-scale step-edge response of the unnormalized
    Sobel kernels, so a 0→255 step edge maps to 255 — through the study's
    clip-then-truncate uint8 convention. The seam resizes each channel with
    the shared square bilinear resize and returns the (3, H, W) uint8 stack,
    the one variant that widens the seam's grayscale-array return contract."""
    clahe = _prep_clahe(arr, row, origin, PREP_VARIANTS["clahe"])
    x = arr.astype(np.float64)
    magnitude = np.hypot(ndimage.sobel(x, 0), ndimage.sobel(x, 1)) * params["sobel_scale"]
    sobel = np.clip(magnitude, 0.0, 255.0).astype(np.uint8)
    return np.stack([arr, clahe, sobel])


def _prep_polar512(arr, row, origin, params):
    """Full-disc polar unwrap of the decoded frame — for this variant the
    unwrap replaces the crop+resize pair entirely (the crop is the disc), so
    the seam hands over the full canonically-rotated frame with a (0, 0)
    origin and ignores the resize argument. The grid is the registry's 512
    uniform angles × 512 uniform radii: row i samples the radius
    radius·i/(radii - 1) — row 0 the innermost sample at the measured piece
    center, the last row at the registered crop radius — and column j the
    angle 2π·j/angles, at the full-frame pixel (cx + r·cos θ, cy + r·sin θ)
    with bilinear interpolation through scipy.ndimage.map_coordinates, a pure
    function of the pixels whose samples past the frame bounds clamp to the
    frame edge; float64 compute, then the study's clip-then-truncate uint8
    convention. The disc center is _disc_center's (bbox_x + bbox_d/2,
    bbox_y + bbox_d/2) full-frame — the origin the seam passes is (0, 0)
    because no crop is applied — and the outer radius the registered crop
    side over two. A row without a measured bbox or a registered crop raises
    loudly naming the missing measurement: polar needs the disc, the flatbg
    passthrough precedent does not extend here."""
    d = float(row.bbox_d)
    if not np.isfinite(d):
        raise ValueError("polar512 needs the measured piece disc: "
                         "row has no measured bbox (NaN bbox_d)")
    side = float(row.crop_w)
    if not np.isfinite(side) or side <= 0.0:
        raise ValueError("polar512 needs the outer radius: "
                         "row has no registered crop (NaN or non-positive crop_w)")
    cx, cy = _disc_center(row, d, origin)
    radius = side / 2.0
    theta = 2.0 * np.pi * np.arange(params["angles"]) / params["angles"]
    r = radius * np.arange(params["radii"]) / (params["radii"] - 1)
    yy = cy + r[:, None] * np.sin(theta)[None, :]
    xx = cx + r[:, None] * np.cos(theta)[None, :]
    out = ndimage.map_coordinates(arr.astype(np.float64), [yy, xx],
                                  order=1, mode="nearest")
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


_PREP_STEPS = {
    "flatfield": _prep_flatfield,
    "clahe": _prep_clahe,
    "flatbg": _prep_flatbg,
    "channels": _prep_channels,
    "polar512": _prep_polar512,
}


def load_frame(path, row, *, rotation=False, crop=True, resize=None, prep_variant="none"):
    """Grayscale array prepared under the prep-time rule for one image.

    Decodes `path` to grayscale; `rotation=True` warps the full frame to the
    canonical bolt-hole orientation about the measured piece center
    (framing.load_aligned — rows without a valid angle pass through
    unrotated); `crop=True` applies the row's registered rectangle via
    framing.crop_of (NaN sentinel -> no crop), clamped to the frame bounds;
    `crop=False` skips cropping entirely; `prep_variant` names one registered
    prep-time variant (PREP_VARIANTS), applied to the prepared crop at native
    resolution before the resize as a pure pixel-to-pixel step — "none" is
    the plain rule bit for bit, and an unknown name is rejected before any
    work; the channels variant stacks (grayscale, CLAHE, absolute Sobel
    magnitude) at the native crop resolution and the resize applies to each
    of the three channels; the polar512 variant replaces the crop and resize
    pair entirely with the full-disc unwrap of the decoded frame (the resize
    argument is ignored); `resize=int` otherwise resamples the result to
    that exact square, bilinearly or — under the lanczos variant — with
    Lanczos. Returns a numpy grayscale array, or a (3, H, W) uint8 stack
    under the channels variant — normalization and tensor construction stay
    with the consumers.
    """
    if prep_variant not in PREP_VARIANTS:
        raise ValueError(
            f"unknown prep_variant {prep_variant!r} (allowed: {list(PREP_VARIANTS)})")
    if rotation:
        img = load_aligned(path, row)
    else:
        img = Image.open(path).convert("L")
    if prep_variant == "polar512":
        return _PREP_STEPS["polar512"](np.asarray(img), row, (0.0, 0.0),
                                       PREP_VARIANTS["polar512"])
    origin_x = origin_y = 0.0
    if crop:
        rect = crop_of(row)
        if rect is not None:
            x, y, w = rect
            origin_x, origin_y = float(x), float(y)
            img = img.crop((x, y, min(FRAME_W, x + w), min(FRAME_H, y + w)))
    resample = Image.BILINEAR
    if prep_variant == "lanczos":
        resample = Image.LANCZOS
    elif prep_variant != "none":
        arr = _PREP_STEPS[prep_variant](
            np.asarray(img), row, (origin_x, origin_y), PREP_VARIANTS[prep_variant])
        if prep_variant == "channels":
            if resize is not None:
                arr = np.stack([np.asarray(Image.fromarray(channel, mode="L").resize(
                    (int(resize), int(resize)), resample)) for channel in arr])
            return arr
        img = Image.fromarray(arr, mode="L")
    if resize is not None:
        img = img.resize((int(resize), int(resize)), resample)
    return np.asarray(img)
