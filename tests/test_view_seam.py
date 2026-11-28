#!/usr/bin/env python3
"""View-seam tests: CPU only, tiny synthetic gray arrays, no dataset tree.

Black-box through the two fit-time-augmentation seams beside load_frame,
view_seed(aug_seed, image_index, epoch) -> derived seed and
augment_view(arr, policy, seed) -> augmented grayscale array: seed-derivation
determinism, shape/dtype preservation, the background-median fill (never
black), full-circle rotation with a varying flip across seeds, bit-identical
outputs from identical inputs and seed, the geo_photo photometric draws at
their fixed ranges and the loud rejection of unknown policy names. No GPU,
no loaders, no extractors, no inspection of internals."""
import numpy as np

try:
    from pytest import raises
except ModuleNotFoundError:
    from mini_pytest import raises

from preprocessing import augment_view, view_seed


def test_view_seed_is_deterministic_and_distinct():
    assert isinstance(view_seed(7, 0, 0), int)
    assert view_seed(7, 0, 0) == view_seed(7, 0, 0)
    draws = [(0, 0), (0, 1), (1, 0), (3, 5), (0, 0)]
    seeds = [view_seed(7, i, e) for i, e in draws]
    assert seeds[0] == seeds[4]
    assert len(set(seeds[:4])) == 4
    assert view_seed(8, 0, 0) != view_seed(7, 0, 0)


def patterned_array(side=48):
    arr = np.full((side, side), 200, dtype=np.uint8)
    arr[20:28, 24:32] = 40
    return arr


def test_geo_view_preserves_shape_and_dtype():
    arr = patterned_array()
    for seed in (0, 1, 12345):
        out = augment_view(arr, "geo", seed)
        assert out.shape == arr.shape
        assert out.dtype == arr.dtype


def test_same_inputs_and_seed_give_bit_identical_output():
    arr = patterned_array()
    outs = set()
    for policy in ("geo", "geo_photo"):
        outs |= {augment_view(arr, policy, seed).tobytes() for seed in (5, 5, 6)}
    assert len(outs) == 4


def test_unknown_policy_is_rejected_by_name():
    arr = patterned_array()
    with raises(ValueError, match="sepia"):
        augment_view(arr, "sepia", 0)
    with raises(ValueError, match="none"):
        augment_view(arr, "none", 0)


def test_geo_fill_is_the_image_own_background_median():
    arr = patterned_array()  # background 200, off-center block: median fill is 200
    corners = [(slice(0, 6), slice(0, 6)), (slice(0, 6), slice(-6, None)),
               (slice(-6, None), slice(0, 6)), (slice(-6, None), slice(-6, None))]
    for seed in (0, 1, 2, 3, 4, 5):
        out = augment_view(arr, "geo", seed)
        for sy, sx in corners:  # warped-out regions: 200 (the image's own bg), never 0
            assert np.all(out[sy, sx] == 200)
        assert np.any(out != arr)


def chirality_fixture():
    arr = np.full((64, 64), 10, dtype=np.uint8)
    arr[31:34, 49:52] = 255  # marker A, due right of the center
    arr[13:16, 31:34] = 120  # marker B, due above it
    return arr


def blob_angle(out, lo, hi, side=64):
    rr, cc = np.nonzero((out >= lo) & (out <= hi))
    return np.degrees(np.arctan2(rr.mean() - side / 2, cc.mean() - side / 2)) % 360.0


def chirality(arr):
    delta = (blob_angle(arr, 80, 160) - blob_angle(arr, 200, 256)) % 360.0
    return delta


def test_geo_rotation_covers_the_full_circle():
    arr = chirality_fixture()
    angles = [blob_angle(augment_view(arr, "geo", s), 200, 256) for s in range(32)]
    gaps = np.diff(sorted(angles), append=sorted(angles)[0] + 360.0)
    assert gaps.max() < 90.0  # uniform over 0-360, not a restricted arc


def test_geo_flip_varies_across_seeds():
    arr = chirality_fixture()
    ref = chirality(arr)
    sides = set()
    for seed in range(32):
        delta = chirality(augment_view(arr, "geo", seed))
        d = (delta - ref + 180.0) % 360.0 - 180.0
        sides.add(abs(d) > 90.0)  # mirrored views (flips) alongside proper rotations
    assert sides == {True, False}


def test_geo_photo_stays_in_range_and_differs_from_input():
    bright = np.full((32, 32), 255, dtype=np.uint8)
    dark = np.full((32, 32), 0, dtype=np.uint8)
    mid = np.full((32, 32), 128, dtype=np.uint8)
    for seed in (7, 11):
        out = augment_view(bright, "geo_photo", seed)
        assert out.min() > 128  # clipped, never wrapped around to dark values
        assert augment_view(dark, "geo_photo", seed).max() < 128
        photo = augment_view(mid, "geo_photo", seed)
        assert np.any(photo != mid)
        assert photo.dtype == np.uint8 and photo.shape == mid.shape


def test_geo_photo_shares_the_geometric_draws_with_geo():
    arr = np.full((64, 64), 10, dtype=np.uint8)
    arr[26:37, 46:57] = 255  # big marker: its core survives the photo chain
    for seed in (3, 17, 29):
        angle_geo = blob_angle(augment_view(arr, "geo", seed), 150, 256)
        angle_photo = blob_angle(augment_view(arr, "geo_photo", seed), 150, 256)
        gap = (angle_photo - angle_geo + 180.0) % 360.0 - 180.0
        assert abs(gap) < 4.0
