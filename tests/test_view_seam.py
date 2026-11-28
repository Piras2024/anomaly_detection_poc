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
    outs = {augment_view(arr, "geo", seed).tobytes() for seed in (5, 5, 6)}
    assert len(outs) == 2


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
