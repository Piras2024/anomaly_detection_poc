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
from PIL import Image

from framing import FRAME_H, FRAME_W, crop_of, load_aligned


def view_seed(aug_seed, image_index, epoch):
    """Derived seed for one augmented view — deterministic in
    (aug_seed, image_index, epoch): same inputs give the same seed, different
    (image, epoch) draws differ, so two fits from the same recipe and manifest
    produce bit-identical banks while every (image, epoch) pair draws its own
    view. The recipe carries aug_seed alone; the fit wiring derives the rest.
    """
    payload = f"{int(aug_seed)}:{int(image_index)}:{int(epoch)}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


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
