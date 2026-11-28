#!/usr/bin/env python3
"""Preprocessing-seam tests: CPU only, tiny synthetic gray PNGs in a temp dir.

Black-box through the one prep seam, load_frame(path, row, *, rotation, crop,
resize) -> grayscale array: the rotation-off passthrough decode, the rotation
warp about the measured piece center moving pixels as rotation geometry
predicts, the row's crop rectangle honored and clamped at frame bounds, the
NaN no-crop sentinel, the exact-square bilinear resize and the background-
median fill of warped-out regions. Rows come in both manifest attribute styles
(pandas Series and itertuples-style namedtuples). No GPU, no dataset tree, no
real frames, no inspection of internals."""
import tempfile
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from framing import FRAME_H, FRAME_W, background_median_fill
from preprocessing import load_frame

FRAMING_COLS = ("rot_deg", "bbox_x", "bbox_y", "bbox_d", "crop_x", "crop_y", "crop_w")

FramingRow = namedtuple("FramingRow", FRAMING_COLS)


def series_row(**cols):
    """A pandas Series manifest row carrying the framing columns (NaN unset)."""
    base = dict.fromkeys(FRAMING_COLS, np.nan)
    base.update(cols)
    return pd.Series(base)


def tuple_row(**cols):
    """An itertuples-style manifest row (namedtuple attribute access)."""
    base = dict.fromkeys(FRAMING_COLS, np.nan)
    base.update(cols)
    return FramingRow(**base)


def write_gray_png(path, arr):
    Image.fromarray(arr, mode="L").save(path)


def decoded(path):
    """The documented decode the passthrough case is exact-equal to."""
    return np.asarray(Image.open(path).convert("L"))


def rotate_dest(px, py, cx, cy, ang_deg):
    """Destination pixel of source pixel (px, py) under the prep-time warp
    (PIL rotate about `center`): pixel index i is centered at i + 0.5 and the
    rotate center is a continuous coordinate, so the rotation acts on
    (px + 0.5, py + 0.5) and the result shifts back half a pixel."""
    t = np.radians(ang_deg)
    x, y = px + 0.5 - cx, py + 0.5 - cy
    xd = x * np.cos(t) + y * np.sin(t) + cx
    yd = -x * np.sin(t) + y * np.cos(t) + cy
    return xd - 0.5, yd - 0.5


def test_rotation_off_is_passthrough_decode():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        arr = np.full((32, 48), 137, dtype=np.uint8)
        arr[:, :8] = 30
        write_gray_png(root / "img_0.png", arr)
        ref = decoded(root / "img_0.png")
        assert np.array_equal(load_frame(root / "img_0.png", series_row()), ref)
        assert np.array_equal(
            load_frame(root / "img_0.png", tuple_row(rot_deg=0.0), rotation=True), ref)
        assert np.array_equal(
            load_frame(root / "img_0.png", series_row(), rotation=True), ref)
        assert np.array_equal(
            load_frame(root / "img_0.png",
                       tuple_row(crop_x=10.0, crop_y=5.0, crop_w=8.0), crop=False), ref)


def test_crop_honors_row_rectangle_and_clamps_at_frame_bounds():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        arr = np.full((FRAME_H, FRAME_W), 100, dtype=np.uint8)
        arr[:, 2200:] = 250
        arr[1500:, :] = 60
        write_gray_png(root / "img_0.png", arr)
        ref = decoded(root / "img_0.png")
        out = load_frame(root / "img_0.png",
                         tuple_row(crop_x=1000.0, crop_y=500.0, crop_w=400.0))
        assert out.shape == (400, 400)
        assert np.array_equal(out, ref[500:900, 1000:1400])
        out = load_frame(root / "img_0.png",
                         series_row(crop_x=2000.0, crop_y=1300.0, crop_w=800.0))
        assert out.shape == (FRAME_H - 1300, FRAME_W - 2000)  # clamped, not (800, 800)
        assert np.array_equal(out, ref[1300:FRAME_H, 2000:FRAME_W])


def test_nan_crop_means_no_crop():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        arr = np.zeros((32, 48), dtype=np.uint8)
        arr[:, 24:] = 255
        write_gray_png(root / "img_0.png", arr)
        ref = decoded(root / "img_0.png")
        assert np.array_equal(load_frame(root / "img_0.png", series_row()), ref)
        assert np.array_equal(load_frame(root / "img_0.png", tuple_row()), ref)
        assert load_frame(root / "img_0.png", series_row()).shape == (32, 48)


def test_rotation_warp_moves_pixels_as_geometry_predicts():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        arr = np.full((80, 100), 200, dtype=np.uint8)
        arr[34:46, 64:76] = 255
        write_gray_png(root / "img_0.png", arr)
        cx, cy = 20.0 + 60.0 / 2, 10.0 + 60.0 / 2
        row = series_row(rot_deg=90.0, bbox_x=20.0, bbox_y=10.0, bbox_d=60.0)
        out = load_frame(root / "img_0.png", row, rotation=True)
        dest = [rotate_dest(x, y, cx, cy, 90.0) for x, y in [(64, 34), (75, 45)]]
        c0, c1 = sorted(int(np.round(c)) for c, _ in dest)
        r0, r1 = sorted(int(np.round(r)) for _, r in dest)
        assert np.all(out[r0:r1 + 1, c0:c1 + 1] == 255)  # quarter turn CCW, exact block
        assert np.count_nonzero(out == 255) == 144
        assert np.all(out[34:46, 64:76] == 200)  # the source block is vacated


def test_warped_out_fill_comes_from_the_image_own_background():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        arr = np.full((80, 100), 200, dtype=np.uint8)
        yy, xx = np.mgrid[0:80, 0:100]
        arr[np.hypot(xx - 50.0, yy - 40.0) <= 10.0] = 0
        write_gray_png(root / "img_0.png", arr)
        row = series_row(rot_deg=90.0, bbox_x=20.0, bbox_y=10.0, bbox_d=60.0)
        out = load_frame(root / "img_0.png", row, rotation=True)
        corners = [(slice(0, 8), slice(0, 8)), (slice(0, 8), slice(-8, None)),
                   (slice(-8, None), slice(0, 8)), (slice(-8, None), slice(-8, None))]
        for sy, sx in corners:  # warped-out regions: 200 (the image's own bg), never 0
            assert np.all(out[sy, sx] == 200)


def test_background_median_fill_is_one_shared_parameterized_helper():
    # the framing warp and the fit-time views fill warped-out regions through
    # the same helper, parameterized by center/diameter: same array, same
    # circle, same value; a shifted circle looks outside at different pixels;
    # a circle covering everything leaves nothing outside (fallback 0) — and
    # the views' own call (array center, inscribed circle) lands on it too
    import preprocessing

    arr = np.zeros((40, 100), dtype=np.uint8)
    arr[:, 50:] = 200
    assert background_median_fill(arr, center=(0.0, 20.0), diameter=100.0) == 200
    assert background_median_fill(arr, center=(100.0, 20.0), diameter=100.0) == 0
    assert background_median_fill(arr, center=(50.0, 20.0), diameter=500.0) == 0
    h, w = arr.shape
    assert preprocessing._background_fill(arr) == background_median_fill(
        arr, center=(w / 2, h / 2), diameter=min(h, w))


def test_resize_yields_the_exact_square_bilinearly():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        write_gray_png(root / "img_0.png", np.full((24, 16), 137, dtype=np.uint8))
        out = load_frame(root / "img_0.png", tuple_row(), resize=64)
        assert out.shape == (64, 64)
        assert np.all(out == 137)
        arr = np.zeros((16, 16), dtype=np.uint8)
        arr[:, 8:] = 255
        write_gray_png(root / "img_1.png", arr)
        out = load_frame(root / "img_1.png", series_row(), resize=32)
        assert out.shape == (32, 32)
        assert np.all(out[:, :15] == 0) and np.all(out[:, 17:] == 255)
        assert np.all((out[:, 15] > 0) & (out[:, 15] < 255))  # bilinear, not nearest
        assert np.all((out[:, 16] > 0) & (out[:, 16] < 255))
