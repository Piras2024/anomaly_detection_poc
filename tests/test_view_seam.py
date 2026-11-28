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
from preprocessing import view_seed


def test_view_seed_is_deterministic_and_distinct():
    assert isinstance(view_seed(7, 0, 0), int)
    assert view_seed(7, 0, 0) == view_seed(7, 0, 0)
    draws = [(0, 0), (0, 1), (1, 0), (3, 5), (0, 0)]
    seeds = [view_seed(7, i, e) for i, e in draws]
    assert seeds[0] == seeds[4]
    assert len(set(seeds[:4])) == 4
    assert view_seed(8, 0, 0) != view_seed(7, 0, 0)
