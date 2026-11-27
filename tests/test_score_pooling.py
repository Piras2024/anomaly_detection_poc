#!/usr/bin/env python3
"""Score-pooling tests (spec Seam 1): pool_score(map, poc) with synthetic maps.

Black-box through the one pooling seam — map in, image score out, no internal
inspection. toppct reproduces AnomalyDINO's mean_top1p (mean of the hottest
score_toppct fraction of map pixels, fraction rounded up), topk dilutes a
sub-k spike while an extended defect keeps its level, max regression equals
the stored-map max, and the retired p99 pool falls back to max like any
unknown pool. The PocConfig contract pins the defaults every previous run
keeps: score_pool=max, score_topk=100, plus the new score_toppct=0.01 that
flows into each run's config.json via the poc serialization. Hand-worked
arithmetic on synthetic maps: no extractor, no bank, no GPU."""
from dataclasses import asdict

import numpy as np

from runner import PocConfig
from scoring import pool_score

TOL = 1e-9


class PoolPoc:
    """Duck-typed PocConfig: pool_score reads only these fields."""

    def __init__(self, score_pool="max", score_topk=100, score_toppct=0.01):
        self.score_pool = score_pool
        self.score_topk = score_topk
        self.score_toppct = score_toppct


def test_toppct_equals_the_mean_of_the_top_1pct_pixels():
    # AnomalyDINO mean_top1p on a 100x100 map (10000 px): the mean of its 100
    # hottest pixels. 50 px at 5.0 + 50 px at 3.0 are the top 100 over a 1.0
    # background -> (50*5 + 50*3) / 100 = 4.0 — a hand-worked example, not the
    # code's own computation.
    m = np.full((100, 100), 1.0)
    m.flat[:50] = 5.0
    m.flat[50:100] = 3.0
    score = pool_score(m, PoolPoc(score_pool="toppct"))
    assert abs(score - 4.0) < TOL


def test_toppct_rounds_the_fraction_up_to_whole_pixels():
    # 15x15 = 225 px, 1% = 2.25 px -> the ceil rounding takes the 3 hottest
    # pixels (9+8+7)/3 = 8.0; floor or round would take 2 and score 8.5.
    m = np.zeros((15, 15))
    m[0, 0], m[0, 1], m[0, 2] = 9.0, 8.0, 7.0
    score = pool_score(m, PoolPoc(score_pool="toppct", score_toppct=0.01))
    assert abs(score - 8.0) < TOL


def test_toppct_honors_the_score_toppct_fraction():
    # 10x10 = 100 px, toppct=0.25 -> the hottest 25 pixels: the twenty 10.0 px
    # plus the five 2.0 px -> (20*10 + 5*2) / 25 = 8.4 (k=20 would be 10.0,
    # k=30 would be 7.4).
    m = np.full((10, 10), 1.0)
    m.flat[:20] = 10.0
    m.flat[20:30] = 2.0
    score = pool_score(m, PoolPoc(score_pool="toppct", score_toppct=0.25))
    assert abs(score - 8.4) < TOL


def test_toppct_on_a_tiny_map_degenerates_to_the_hottest_pixel():
    # 3x3 = 9 px, 1% = 0.09 px -> ceil keeps at least the single hottest
    # pixel: the pool never takes zero pixels, so it scores the map max.
    m = np.array([[1.0, 2.0, 3.0],
                  [2.0, 1.0, 0.0],
                  [0.0, 1.0, 9.0]])
    score = pool_score(m, PoolPoc(score_pool="toppct", score_toppct=0.01))
    assert abs(score - 9.0) < TOL


def test_topk100_dilutes_a_sub_k_spike_to_background_scale():
    # A 10x spike confined to 25 px (< k=100) over a 1.0 background: the topk
    # mean is (25*10 + 75*1) / 100 = 3.25x background — diluted to ~3x, not
    # the 10x a max pool would report.
    m = np.full((100, 100), 1.0)
    m[:5, :5] = 10.0
    score = pool_score(m, PoolPoc(score_pool="topk", score_topk=100))
    assert abs(score - 3.25) < TOL
    assert score < 10.0  # diluted: the spike alone no longer decides


def test_topk100_keeps_an_extended_defect_at_its_level():
    # A defect spanning 20x20 = 400 px (> k=100): all 100 hottest pixels sit
    # at the defect level, so the score keeps it undiluted.
    m = np.full((100, 100), 1.0)
    m[:20, :20] = 10.0
    score = pool_score(m, PoolPoc(score_pool="topk", score_topk=100))
    assert abs(score - 10.0) < TOL


def test_max_pool_regression_equals_the_stored_map_max():
    # The default pool is the classic one: exactly the map max, bit-identical
    # on an awkward-sized map with no tidy top-k structure.
    m = np.random.default_rng(0).uniform(-1.0, 9.0, size=(37, 53))
    score = pool_score(m, PoolPoc(score_pool="max"))
    assert score == float(m.max())


def test_retired_p99_pool_falls_back_to_max_like_any_unknown_pool():
    # The p99 branch is gone: unknown pools (p99 included) fall back to max.
    # The 99th percentile of this map is ~1.04, so the map max discriminates.
    m = np.full((100, 100), 1.0)
    m[:10, :10] = 5.0
    for pool in ("p99", "bogus"):
        assert pool_score(m, PoolPoc(score_pool=pool)) == float(m.max())


def test_poc_config_pooling_defaults_max_topk_unchanged_toppct_added():
    # Every previous run keeps its semantics bit-for-bit: score_pool stays
    # "max" and score_topk stays 100; score_toppct joins at AnomalyDINO's 1%
    # and flows into each run's config.json via the poc serialization.
    poc = PocConfig()
    assert poc.score_pool == "max"
    assert poc.score_topk == 100
    assert poc.score_toppct == 0.01
    assert asdict(poc)["score_toppct"] == 0.01
