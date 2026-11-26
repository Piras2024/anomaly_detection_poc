#!/usr/bin/env python3
"""region_variant_mask tests: the composed scoring mask for the study's
variants, pinned against the hand composition — the one canonical definition
the notebooks call instead of drifting their own if-cascades."""
try:
    from pytest import raises
except ImportError:
    from mini_pytest import raises

import numpy as np

from pixel_baseline import region_variant_mask


def test_region_variant_mask_composes_the_study_variants():
    faccia = np.zeros((4, 4), bool); faccia[1:3, 1:3] = True
    anello = np.zeros((4, 4), bool); anello[0, :] = True
    bordino = np.zeros((4, 4), bool); bordino[3, 3] = True
    masks = {"faccia": faccia, "anello": anello, "bordino": bordino}
    assert region_variant_mask(masks, "faccia") is masks["faccia"]
    assert region_variant_mask(masks, "anello") is masks["anello"]
    composed = region_variant_mask(masks, "bordi")
    assert np.array_equal(composed, masks["anello"] | masks["bordino"])
    with raises(ValueError, match="variant"):
        region_variant_mask(masks, "tutto")
