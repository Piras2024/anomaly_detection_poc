#!/usr/bin/env python3
"""forward_batch_size: the loader batch is a pure function of the design
entry (input size + layers) and never exceeds its two VRAM caps — the
activation budget (batch x size^2 px-units) and the patch-feature tensor
(batch x grid^2 x D x 4 bytes), the latter being what holds the stride-4
L123 designs at their known-good batch while the layer2-first designs scale
up to the raised activation cap."""

import pandas as pd

from patchcore import (
    _LAYER_STRIDE,
    _LAYER_WIDTHS,
    FORWARD_ACT_UNITS,
    FORWARD_FEATURE_BYTES,
    forward_batch_size,
    poc_image_loader,
)

L12 = ("layer1", "layer2")
L23 = ("layer2", "layer3")
L123 = ("layer1", "layer2", "layer3")


def test_known_design_batches():
    # the measured design points: layer2-first designs scale to whichever VRAM
    # cap binds (activations, or the feature tensor for the wide L12 concats),
    # the stride-4 L123 designs keep the historical batch their VRAM envelope
    # was proven at
    assert forward_batch_size(1024, L23) == 24
    assert forward_batch_size(1024, L12) == 20
    assert forward_batch_size(768, L12) == 36
    assert forward_batch_size(448, L23) == 125
    assert forward_batch_size(1024, L123) == 8
    assert forward_batch_size(1696, L123) == 3
    assert forward_batch_size(1696, L23) == 9


def test_caps_hold_for_every_design():
    for size in (448, 768, 1024, 1696, 2048):
        for layers in (L12, L23, L123, ("layer3",)):
            b = forward_batch_size(size, layers)
            assert b >= 1
            # round() slack: at most half a unit over the cap
            assert b * size * size <= FORWARD_ACT_UNITS + size * size // 2
            stride = min(_LAYER_STRIDE[l] for l in layers)
            width = sum(_LAYER_WIDTHS[l] for l in layers)
            grid = -(-size // stride)
            assert b * grid * grid * width * 4 <= FORWARD_FEATURE_BYTES


def test_unknown_layers_assume_worst_study_shape():
    # no layers: the widest stride-4 D assumption — never looser than the
    # explicit L123 cap at the same size
    for size in (448, 768, 1024, 1696):
        assert forward_batch_size(size) <= forward_batch_size(size, L123)


def test_batch_is_a_pure_function_of_the_design():
    calls = {forward_batch_size(1024, L23) for _ in range(3)}
    assert calls == {24}


def test_loader_threads_layers_into_the_batch():
    # batch_size=None derives from (input_size, layers); explicit wins
    loader = poc_image_loader(pd.DataFrame({"rel_path": []}), 1696, ".", layers=L23)
    assert loader.batch_size == 9
    loader = poc_image_loader(pd.DataFrame({"rel_path": []}), 1696, ".", batch_size=7)
    assert loader.batch_size == 7
