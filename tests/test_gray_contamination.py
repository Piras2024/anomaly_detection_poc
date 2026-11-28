#!/usr/bin/env python3
"""Contamination-readout tests (spec story 23): CPU only, hand-built
gray_holdout summary sections in the runner's ticket-06 metrics.json shape,
no frames, no runs.

Black-box through the one diagnostic seam beside gray_zone_report:
gray_contamination(arm, control) compares a gray-split arm's held-out gray
scores with its control bank's and makes the verdict readable at a glance —
held-out gray scores rising versus the control mean the bank learned
gray-zone appearance it should not have. Diagnostic only: never an
acceptance criterion, never inside go/no-go."""
try:
    from pytest import raises
except ModuleNotFoundError:
    from mini_pytest import raises

from evaluation import gray_contamination


def holdout(**over):
    """One run's gray_holdout section (ticket-06 shape: n + tail)."""
    h = {"n": 12, "p95": 30.0, "p99": 45.0, "max": 60.0}
    h.update(over)
    return h


def test_flat_held_out_gray_scores_read_clean():
    r = gray_contamination(holdout(), holdout(p99=46.0, max=61.0))
    assert r["verdict"] == "FLAT"
    assert r["p99"] == {"arm": 45.0, "control": 46.0, "rising": False}
    assert r["max"] == {"arm": 60.0, "control": 61.0, "rising": False}


def test_rising_p99_reads_as_contamination():
    r = gray_contamination(holdout(p99=47.0), holdout())
    assert r["p99"]["rising"] is True
    assert r["max"]["rising"] is False
    assert r["verdict"] == "RISING"


def test_rising_max_alone_reads_as_contamination():
    r = gray_contamination(holdout(max=62.0), holdout())
    assert r["max"]["rising"] is True
    assert r["verdict"] == "RISING"


def test_missing_control_section_raises_loudly():
    # a gray_split="none" control carries its gray scores in scores.csv only:
    # without its section the comparison is vacuous and must not read as a number
    with raises(ValueError, match="control"):
        gray_contamination(holdout(), None)


def test_empty_or_unscored_holdout_raises_loudly():
    with raises(ValueError, match="arm"):
        gray_contamination(holdout(n=0, p99=None, max=None), holdout())
    with raises(ValueError, match="arm"):
        gray_contamination(None, holdout())
