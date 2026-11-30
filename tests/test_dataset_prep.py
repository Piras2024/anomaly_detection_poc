#!/usr/bin/env python3
"""Dataset-prep tests: CPU only, tiny synthetic gray PNGs in a temp dir.

Black-box through the dataset seam, PocImageDataset.__getitem__ -> (tensor,
positional index): the returned tensor is exactly the expand-to-3 ImageNet
normalization of the prep seam's load_frame output for the same row
(independent oracle: preprocessing.load_frame, not the dataset's pipeline) —
2-D gray replicates to three identical channels, a (3, H, W) prep-variant
stack passes through per channel.
Covers rotation off and on (the dataset's flag reaches the seam), the row's
registered crop with the NaN no-crop sentinel owned by the seam, the
inertness of frame_w/frame_h (clamping owned by the seam through the framing
dimensions), and the prep_variant threading (the none variant bit-identical,
the channels variant normalized as the oracle's stack). No GPU, no dataset
tree, no inspection of internals."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from patchcore import MEAN, STD, PocImageDataset
from preprocessing import load_frame
from seam_testkit import write_lr_png

PREP_COLS = ("crop_x", "crop_y", "crop_w", "rot_deg", "bbox_x", "bbox_y", "bbox_d")


def rows(**cols):
    """One-row manifest frame carrying the prep columns (NaN = unset)."""
    base = {c: [np.nan] for c in PREP_COLS}
    base.update({k: [v] for k, v in cols.items()})
    base["rel_path"] = ["img_0.png"]
    return pd.DataFrame(base)


def normalized(prep):
    """The documented expand-to-3 ImageNet normalization tail: 2-D gray
    replicates to three identical channels, a (3, H, W) prep-variant stack
    passes through."""
    t = torch.from_numpy(prep.astype(np.float32) / 255.0)
    if t.ndim == 2:
        t = t.unsqueeze(0).repeat(3, 1, 1)
    return (t - MEAN) / STD


def dataset_tensor(df, root, size, rotation=False, **kw):
    ds = PocImageDataset(df, size, root, rotation=rotation, **kw)
    t, i = ds[0]
    assert i == 0
    return t


def seam_tensor(df, root, size, rotation, prep_variant="none"):
    (r,) = df.itertuples()
    return normalized(load_frame(root / r.rel_path, r, rotation=rotation,
                                 crop=True, resize=size,
                                 prep_variant=prep_variant))


def test_dataset_tensor_equals_normalized_load_frame_output():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        write_lr_png(root / "img_0.png", left=30, right=210)
        no_crop = rows()
        assert torch.equal(dataset_tensor(no_crop, root, 8),
                           seam_tensor(no_crop, root, 8, rotation=False))
        assert torch.equal(dataset_tensor(no_crop, root, 8, prep_variant="none"),
                           seam_tensor(no_crop, root, 8, rotation=False))
        registered = rows(crop_x=4.0, crop_y=2.0, crop_w=8.0)
        assert torch.equal(dataset_tensor(registered, root, 8),
                           seam_tensor(registered, root, 8, rotation=False))


def test_channels_variant_dataset_tensor_is_the_oracle_normalized_stack():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        write_lr_png(root / "img_0.png", left=30, right=210)
        registered = rows(crop_x=4.0, crop_y=2.0, crop_w=8.0)
        t = dataset_tensor(registered, root, 8, prep_variant="channels")
        assert t.shape == (3, 8, 8)
        assert torch.equal(t, seam_tensor(registered, root, 8, rotation=False,
                                          prep_variant="channels"))
        gray = dataset_tensor(registered, root, 8)
        assert torch.equal(t[0], gray[0])  # channel 0 is the same prepared gray
        assert not torch.equal(t[0], t[2])  # the stack reaches the backbone unreplicated


def test_dataset_rotation_flag_reaches_the_seam():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        write_lr_png(root / "img_0.png")
        df = rows(rot_deg=90.0, bbox_x=0.0, bbox_y=0.0, bbox_d=16.0)
        assert torch.equal(dataset_tensor(df, root, 8, rotation=True),
                           seam_tensor(df, root, 8, rotation=True))
        assert not torch.equal(dataset_tensor(df, root, 8, rotation=True),
                               seam_tensor(df, root, 8, rotation=False))


def test_frame_w_frame_h_are_inert_clamping_owned_by_the_seam():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        write_lr_png(root / "img_0.png", left=10, right=240)
        df = rows(crop_x=4.0, crop_y=2.0, crop_w=12.0)
        assert torch.equal(dataset_tensor(df, root, 8, frame_w=6, frame_h=6),
                           seam_tensor(df, root, 8, rotation=False))
