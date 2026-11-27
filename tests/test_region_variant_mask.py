#!/usr/bin/env python3
"""region_variant_mask tests: the composed scoring mask for the study's single
variant, pinned against the hand composition — the one canonical definition
the notebooks call instead of drifting their own if-cascades. Every other
name raises, pinning that the retired variants cannot come back."""
try:
    from pytest import raises
except ImportError:
    from mini_pytest import raises

import numpy as np

from pixel_baseline import region_variant_mask


def synthetic_masks():
    """A small region_masks-shaped dict with the new keys: the two rings'
    True sets are disjoint and disjoint from the satellite disk, so a wrong
    key read or a stray satellite OR shows up in the comparison."""
    esterno = np.zeros((4, 4), bool); esterno[0, :] = True
    interno = np.zeros((4, 4), bool); interno[3, 3] = True
    satellite = np.zeros((4, 4), bool); satellite[2, 2] = True
    return {"anello_esterno": esterno, "anello_interno": interno,
            "satellite": satellite}


def test_anelli_is_exactly_the_union_of_the_two_rings():
    masks = synthetic_masks()
    composed = region_variant_mask(masks, "anelli")
    assert np.array_equal(composed, masks["anello_esterno"] | masks["anello_interno"])
    assert not composed[2, 2]               # the satellite disk is no region


def test_retired_variant_names_raise_valueerror():
    masks = synthetic_masks()
    for name in ("faccia", "anello", "bordi", "bordino", "tutto"):
        with raises(ValueError, match="anelli"):
            region_variant_mask(masks, name)
