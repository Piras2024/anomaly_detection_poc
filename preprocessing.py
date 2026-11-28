#!/usr/bin/env python3
"""The prep-time rule gets one owner: every image a consumer touches is
prepared the same way — decode to grayscale, canonical rotation to the
bolt-hole orientation, registered crop, optional square resize — behind one
public function, load_frame(path, row, *, rotation=False, crop=True,
resize=None) -> grayscale numpy array. One call, visible in one line: a
researcher prepares any image the same way everywhere, and a prep-rule fix
lands once for the dataset, the tiled scorer, the pixel baseline and the
notebooks.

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

from framing import FRAME_H, FRAME_W, crop_of, load_aligned

VIEW_POLICIES = ("geo", "geo_photo")
VIEW_BRIGHTNESS = 0.10
VIEW_CONTRAST = 0.10
VIEW_GAMMA = (0.8, 1.25)
VIEW_NOISE_SIGMA = 0.02
VIEW_BLUR_SIGMA = 1.0


def _background_fill(arr):
    """Fill value for warped-out regions of a prepared array — the convention
    framing.load_aligned established: subsample the array, take the pixels
    outside the inscribed circle, return their median (fallback 0). The image's
    own background, never black borders the bank would learn as good
    appearance."""
    h, w = arr.shape
    sub = arr[::16, ::16]
    yy, xx = np.mgrid[0:sub.shape[0], 0:sub.shape[1]]
    rr = np.hypot(xx * 16 - w / 2, yy * 16 - h / 2)
    bg = sub[rr > min(h, w) / 2]
    return int(np.median(bg)) if bg.size else 0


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


def load_frame(path, row, *, rotation=False, crop=True, resize=None):
    """Grayscale array prepared under the prep-time rule for one image.

    Decodes `path` to grayscale; `rotation=True` warps the full frame to the
    canonical bolt-hole orientation about the measured piece center
    (framing.load_aligned — rows without a valid angle pass through
    unrotated); `crop=True` applies the row's registered rectangle via
    framing.crop_of (NaN sentinel -> no crop), clamped to the frame bounds;
    `crop=False` skips cropping entirely; `resize=int` bilinearly resamples
    the result to that exact square. Returns a numpy grayscale array —
    normalization and tensor construction stay with the consumers.
    """
    if rotation:
        img = load_aligned(path, row)
    else:
        img = Image.open(path).convert("L")
    if crop:
        rect = crop_of(row)
        if rect is not None:
            x, y, w = rect
            img = img.crop((x, y, min(FRAME_W, x + w), min(FRAME_H, y + w)))
    if resize is not None:
        img = img.resize((int(resize), int(resize)), Image.BILINEAR)
    return np.asarray(img)
