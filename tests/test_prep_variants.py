#!/usr/bin/env python3
"""Prep-variant tests: CPU only, tiny synthetic gray PNGs in a temp dir.

Black-box through the one prep seam, load_frame(path, row, *, rotation, crop,
resize, prep_variant) -> grayscale array, and through the module-level variant
registry of allowed names and their study constants: the loud unknown-name
rejection before any work, the bit-for-bit identity of the default "none"
variant with the no-variant call (the invariant every consumer leans on),
flatfield's illumination flattening, clahe's local-contrast expansion, flatbg's
background-median fill outside the measured piece disc, lanczos's
anti-aliased resampling, the channels variant's widened (3, H, W) return
contract and polar512's full-disc unwrap that replaces the crop+resize pair.
Rows come in both manifest attribute styles (pandas
Series and itertuples-style namedtuples). No GPU, no dataset tree, no real
frames, no inspection of variant internals."""
import tempfile
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

try:
    from pytest import raises
except ModuleNotFoundError:
    from mini_pytest import raises

from framing import FRAME_H, FRAME_W, background_median_fill
from preprocessing import PREP_VARIANTS, load_frame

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


def test_registry_lists_the_allowed_names_and_their_study_constants():
    assert tuple(PREP_VARIANTS) == ("none", "flatfield", "clahe", "flatbg",
                                    "lanczos", "channels", "polar512")
    assert PREP_VARIANTS["flatfield"]["sigma"] == 60.0
    assert PREP_VARIANTS["clahe"]["clip_limit"] == 2.0
    assert PREP_VARIANTS["clahe"]["tile_grid"] == (8, 8)
    assert PREP_VARIANTS["channels"]["sobel_scale"] == 0.25
    assert PREP_VARIANTS["polar512"]["angles"] == 512
    assert PREP_VARIANTS["polar512"]["radii"] == 512


def test_unknown_variant_is_rejected_before_any_work():
    with raises(ValueError, match=r"unknown prep_variant 'bogus' "
                                  r"\(allowed: \['none', 'flatfield', 'clahe', 'flatbg', "
                                  r"'lanczos', 'channels', 'polar512'\]\)"):
        load_frame(Path("missing.png"), series_row(), prep_variant="bogus")
    with raises(ValueError, match=r"unknown prep_variant 'nope'"):
        load_frame(Path("missing.png"), tuple_row(), prep_variant="nope")


def test_default_variant_is_bit_identical_to_the_no_variant_call():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        arr = np.full((64, 96), 137, dtype=np.uint8)
        arr[10:20, 30:50] = 30
        write_gray_png(root / "img_0.png", arr)
        ref = decoded(root / "img_0.png")
        row_s = series_row(crop_x=10.0, crop_y=5.0, crop_w=32.0)
        row_t = tuple_row(crop_x=10.0, crop_y=5.0, crop_w=32.0)
        assert np.array_equal(load_frame(root / "img_0.png", row_s),
                              load_frame(root / "img_0.png", row_s, prep_variant="none"))
        assert np.array_equal(load_frame(root / "img_0.png", row_t),
                              load_frame(root / "img_0.png", row_t, prep_variant="none"))
        assert np.array_equal(load_frame(root / "img_0.png", row_s, resize=16),
                              load_frame(root / "img_0.png", row_s, resize=16, prep_variant="none"))
        assert np.array_equal(load_frame(root / "img_0.png", row_s, prep_variant="none"),
                              ref[5:37, 10:42])
        assert load_frame(root / "img_0.png", row_s, prep_variant="none").dtype == np.uint8


def test_flatfield_flattens_a_smooth_gradient_keeping_shape_and_dtype():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        yy, xx = np.mgrid[0:480, 0:640]
        arr = (100.0 + 60.0 * xx / 640.0 + 30.0 * yy / 480.0).astype(np.uint8)
        write_gray_png(root / "img_0.png", arr)
        out = load_frame(root / "img_0.png", series_row(), prep_variant="flatfield")
        assert out.shape == arr.shape
        assert out.dtype == np.uint8
        assert np.ptp(out) < 20  # the 89-LSB smooth shading is gone
        assert abs(float(out.mean()) - float(arr.mean())) < 2.0  # own mean restored
        arr[240:260, 400:420] = 178  # defect structure stays under the shading
        write_gray_png(root / "img_1.png", arr)
        out = load_frame(root / "img_1.png", tuple_row(), prep_variant="flatfield")
        ring = (slice(215, 235), slice(400, 420))
        in_contrast = float(arr[240:260, 400:420].mean()) - float(arr[ring].mean())
        out_contrast = float(out[240:260, 400:420].mean()) - float(out[ring].mean())
        assert out_contrast > 0.75 * in_contrast


def test_clahe_expands_local_contrast_keeping_shape_and_dtype():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        yy, xx = np.mgrid[0:512, 0:512]
        arr = (96 + (xx * 7 + yy * 13) % 64).astype(np.uint8)  # mid-band texture
        blob = (slice(80, 192), slice(80, 192))
        arr[blob] = 80
        write_gray_png(root / "img_0.png", arr)
        out = load_frame(root / "img_0.png", series_row(), prep_variant="clahe")
        assert out.shape == arr.shape
        assert out.dtype == np.uint8
        surround = (slice(300, 364), slice(300, 364))
        in_contrast = 128 - 80
        out_contrast = float(out[surround].mean()) - float(out[blob].mean())
        assert out_contrast > in_contrast  # local contrast expands, clipped
        assert np.array_equal(out, load_frame(root / "img_0.png", tuple_row(),
                                              prep_variant="clahe"))


def test_flatbg_sets_outside_disc_to_the_background_median_never_black():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        arr = np.full((FRAME_H, FRAME_W), 180, dtype=np.uint8)
        yy, xx = np.mgrid[0:FRAME_H, 0:FRAME_W]
        arr[np.hypot(xx - 1300.0, yy - 1000.0) <= 300.0] = 60
        write_gray_png(root / "img_0.png", arr)
        row = tuple_row(bbox_x=1000.0, bbox_y=700.0, bbox_d=600.0,
                        crop_x=1100.0, crop_y=800.0, crop_w=800.0)
        out = load_frame(root / "img_0.png", row, prep_variant="flatbg")
        assert out.shape == (800, 800)
        assert out.dtype == np.uint8
        assert np.all(out[700:750, 700:750] == 180)  # outside disc: the image's own bg
        assert out[200, 200] == 60  # the measured disc center keeps the piece
        assert out[430, 430] == 180  # mask follows the bbox, not the crop center
        passthrough = load_frame(root / "img_0.png",
                                 series_row(crop_x=1100.0, crop_y=800.0, crop_w=800.0),
                                 prep_variant="flatbg")
        assert np.array_equal(passthrough, load_frame(root / "img_0.png",
                                series_row(crop_x=1100.0, crop_y=800.0, crop_w=800.0)))
        assert np.array_equal(passthrough, decoded(root / "img_0.png")[800:1600, 1100:1900])


def test_flatbg_does_not_assume_the_crop_happened():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        arr = np.full((160, 200), 180, dtype=np.uint8)
        yy, xx = np.mgrid[0:160, 0:200]
        arr[np.hypot(xx - 100.0, yy - 80.0) <= 40.0] = 60
        write_gray_png(root / "img_0.png", arr)
        ref = decoded(root / "img_0.png")
        out = load_frame(root / "img_0.png", series_row(bbox_x=60.0, bbox_y=40.0, bbox_d=80.0),
                         prep_variant="flatbg")
        assert np.all(out[150:160, 180:200] == 180)  # no crop: full-frame disc coords
        assert out[80, 100] == 60
        out = load_frame(root / "img_0.png", tuple_row(bbox_x=60.0, bbox_y=40.0, bbox_d=80.0),
                         crop=False, prep_variant="flatbg")
        assert np.all(out[150:160, 180:200] == 180)  # crop=False: same geometry
        assert out[80, 100] == 60


def test_lanczos_resamples_the_same_square_resize_differently_from_bilinear():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        yy, xx = np.mgrid[0:64, 0:64]
        arr = (128 + 127 * np.sin(xx * np.pi / 4.0)).astype(np.uint8)  # 8-px period
        write_gray_png(root / "img_0.png", arr)
        bil = load_frame(root / "img_0.png", series_row(), resize=16)
        lanc = load_frame(root / "img_0.png", series_row(), resize=16, prep_variant="lanczos")
        assert lanc.shape == (16, 16)
        assert lanc.dtype == np.uint8
        assert not np.array_equal(lanc, bil)  # not the bilinear call re-run
        assert np.ptp(lanc) > np.ptp(bil)  # high-frequency structure survives better
        assert np.array_equal(lanc, load_frame(root / "img_0.png", tuple_row(),
                                               resize=16, prep_variant="lanczos"))
        assert np.array_equal(load_frame(root / "img_0.png", series_row(), prep_variant="lanczos"),
                              load_frame(root / "img_0.png", series_row()))  # no resize: the plain rule


def test_channels_returns_the_three_channel_contract_with_the_shared_channels():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        yy, xx = np.mgrid[0:480, 0:640]
        arr = (96 + (xx * 7 + yy * 13) % 64).astype(np.uint8)  # mid-band texture
        arr[80:192, 80:192] = 80
        write_gray_png(root / "img_0.png", arr)
        row_s = series_row(crop_x=40.0, crop_y=20.0, crop_w=256.0)
        row_t = tuple_row(crop_x=40.0, crop_y=20.0, crop_w=256.0)
        out = load_frame(root / "img_0.png", row_s, resize=64, prep_variant="channels")
        assert out.shape == (3, 64, 64)
        assert out.dtype == np.uint8
        assert np.array_equal(out[0], load_frame(root / "img_0.png", row_s, resize=64))
        assert np.array_equal(out[1], load_frame(root / "img_0.png", row_s, resize=64,
                                                 prep_variant="clahe"))
        assert not np.array_equal(out[2], out[0])  # real edge information, not gray replication
        assert np.array_equal(out, load_frame(root / "img_0.png", row_t, resize=64,
                                              prep_variant="channels"))
        native = load_frame(root / "img_0.png", row_s, prep_variant="channels")
        assert native.shape == (3, 256, 256)
        assert native.dtype == np.uint8
        assert np.array_equal(native[0], load_frame(root / "img_0.png", row_s))
        assert np.array_equal(native[1], load_frame(root / "img_0.png", row_s,
                                                    prep_variant="clahe"))


def test_channels_sobel_channel_scales_a_full_scale_step_edge_to_255():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        arr = np.zeros((64, 64), dtype=np.uint8)
        arr[:, 32:] = 255
        write_gray_png(root / "img_0.png", arr)
        out = load_frame(root / "img_0.png", series_row(), prep_variant="channels")
        assert out[2].max() == 255  # full-scale step edge maps to the full 8-bit range
        arr[:, 32:] = 128
        write_gray_png(root / "img_1.png", arr)
        out = load_frame(root / "img_1.png", tuple_row(), prep_variant="channels")
        assert out[2].max() == 128  # proportional: a half-scale step maps to half the range
        write_gray_png(root / "img_2.png", np.full((64, 64), 137, dtype=np.uint8))
        out = load_frame(root / "img_2.png", series_row(), prep_variant="channels")
        assert np.all(out[2] == 0)  # no edges, no magnitude


def write_disc_frame(root, name):
    """A synthetic full frame: dark piece disc at the center, a bright ring at
    radius 70 and a dark ring at radius 90 on the flat background."""
    arr = np.full((400, 400), 200, dtype=np.uint8)
    yy, xx = np.mgrid[0:400, 0:400]
    dist = np.hypot(xx - 150.0, yy - 150.0)
    arr[dist <= 50.0] = 60
    arr[np.abs(dist - 70.0) <= 3.0] = 250
    arr[np.abs(dist - 90.0) <= 3.0] = 30
    write_gray_png(root / name, arr)
    return arr


def test_polar512_unwraps_the_full_disc_with_radius_ordered_rows():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        write_disc_frame(root, "img_0.png")
        row = tuple_row(bbox_x=100.0, bbox_y=100.0, bbox_d=100.0,
                        crop_x=50.0, crop_y=50.0, crop_w=200.0)
        out = load_frame(root / "img_0.png", row, prep_variant="polar512")
        assert out.shape == (512, 512)
        assert out.dtype == np.uint8
        assert np.all(out[0] == 60)  # row 0 = the innermost sample, the disc center
        band = out[100:120].astype(np.int16)  # disc interior rows, r ~ 20-23
        assert np.abs(band - 60).max() <= 1  # ±1: the truncate convention on bilinear samples
        band = out[270:290].astype(np.int16)  # background rows between disc and first ring
        assert np.abs(band - 200).max() <= 1
        band = out[352:364].astype(np.int16)  # the r=70 ring at its corresponding rows
        assert np.abs(band - 250).max() <= 1
        band = out[400:420].astype(np.int16)  # background rows between the rings
        assert np.abs(band - 200).max() <= 1
        band = out[455:465].astype(np.int16)  # the r=90 ring further out, higher rows
        assert np.abs(band - 30).max() <= 1
        band = out[485:500].astype(np.int16)  # background rows beyond it
        assert np.abs(band - 200).max() <= 1
        assert np.array_equal(out, load_frame(root / "img_0.png", series_row(
            bbox_x=100.0, bbox_y=100.0, bbox_d=100.0,
            crop_x=50.0, crop_y=50.0, crop_w=200.0), prep_variant="polar512"))
        assert np.array_equal(
            out, load_frame(root / "img_0.png", row, resize=64,
                            prep_variant="polar512"))  # the unwrap owns the geometry


def test_polar512_replaces_the_crop_with_the_disc():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        write_disc_frame(root, "img_0.png")
        row = tuple_row(bbox_x=100.0, bbox_y=100.0, bbox_d=100.0,
                        crop_x=150.0, crop_y=150.0, crop_w=200.0)
        out = load_frame(root / "img_0.png", row, prep_variant="polar512")
        assert np.all(out[0] == 60)  # a crop rect cutting the disc is not applied
        band = out[352:364].astype(np.int16)  # the full disc still unwraps
        assert np.abs(band - 250).max() <= 1
        band = out[455:465].astype(np.int16)
        assert np.abs(band - 30).max() <= 1


def test_polar512_fails_loudly_on_missing_measurements():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        write_gray_png(root / "img_0.png", np.full((200, 200), 180, dtype=np.uint8))
        with raises(ValueError, match=r"polar512 needs the measured piece disc: "
                                      r"row has no measured bbox \(NaN bbox_d\)"):
            load_frame(root / "img_0.png",
                       series_row(crop_x=50.0, crop_y=50.0, crop_w=100.0),
                       prep_variant="polar512")
        with raises(ValueError, match=r"polar512 needs the outer radius: "
                                      r"row has no registered crop "
                                      r"\(NaN or non-positive crop_w\)"):
            load_frame(root / "img_0.png", tuple_row(bbox_x=50.0, bbox_y=50.0, bbox_d=100.0),
                       prep_variant="polar512")
        with raises(ValueError, match=r"polar512 needs the outer radius: "
                                      r"row has no registered crop "
                                      r"\(NaN or non-positive crop_w\)"):
            load_frame(root / "img_0.png",
                       tuple_row(bbox_x=50.0, bbox_y=50.0, bbox_d=100.0,
                                 crop_x=50.0, crop_y=50.0, crop_w=0.0),
                       prep_variant="polar512")
