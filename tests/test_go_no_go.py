#!/usr/bin/env python3
"""Go/no-go verdict tests: CPU only, hand-built metrics dicts, no frames, no runs.

Black-box through the one go/no-go seam, go_no_go(metrics, auroc_min,
recall_min, fpr_max) -> per-criterion verdicts: boundary mapping (exactly
at-limit PASSes, just-beyond FAILs), criteria failing independently without
masking each other, the loud failure on zero recall families (a metric-key
rename must never produce a vacuous PASS), caller-overridable study constants,
and the audit shape (an observed value alongside every verdict)."""
try:
    from pytest import raises
except ModuleNotFoundError:
    from mini_pytest import raises

from evaluation import go_no_go


def metrics(**over):
    """Hand-built metrics dict in the evaluate_run shape (one good run)."""
    m = {"threshold": 12.3456, "fpr": 0.015, "auroc": 0.96, "f1_max": 0.91,
         "median_ms": 100.0, "p95_ms": 150.0,
         "recall_foratura": 0.92, "recall_sgrossatura": 0.95,
         "recall_untagged": 0.75}
    m.update(over)
    return m


def test_exactly_at_limit_passes():
    v = go_no_go(metrics(auroc=0.95, recall_foratura=0.90,
                         recall_sgrossatura=0.90, fpr=0.02))
    assert v["auroc"]["verdict"] == "PASS"
    assert v["recall_foratura"]["verdict"] == "PASS"
    assert v["recall_sgrossatura"]["verdict"] == "PASS"
    assert v["fpr"]["verdict"] == "PASS"


def test_just_beyond_limit_fails():
    v = go_no_go(metrics(auroc=0.9499, recall_foratura=0.8999,
                         recall_sgrossatura=0.90, fpr=0.0201))
    assert v["auroc"]["verdict"] == "FAIL"
    assert v["recall_foratura"]["verdict"] == "FAIL"
    assert v["recall_sgrossatura"]["verdict"] == "PASS"
    assert v["fpr"]["verdict"] == "FAIL"


def test_criteria_fail_independently_without_masking():
    v = go_no_go(metrics(auroc=0.90, recall_foratura=0.85,
                         recall_sgrossatura=0.99, fpr=0.05))
    assert v["auroc"]["verdict"] == "FAIL"
    assert v["recall_foratura"]["verdict"] == "FAIL"
    assert v["recall_sgrossatura"]["verdict"] == "PASS"
    assert v["fpr"]["verdict"] == "FAIL"


def test_zero_recall_families_raises():
    renamed = {k: v for k, v in metrics().items()
               if not k.startswith("recall_") or k == "recall_untagged"}
    with raises(ValueError, match="recall"):
        go_no_go(renamed)
    bare = {k: v for k, v in metrics().items() if not k.startswith("recall_")}
    with raises(ValueError, match="recall"):
        go_no_go(bare)


def test_overridable_constants_flip_verdicts():
    m = metrics(auroc=0.93, recall_foratura=0.85, recall_sgrossatura=0.85,
                fpr=0.03)
    strict = go_no_go(m)
    loose = go_no_go(m, auroc_min=0.90, recall_min=0.80, fpr_max=0.05)
    assert strict["auroc"]["verdict"] == "FAIL"
    assert strict["recall_foratura"]["verdict"] == "FAIL"
    assert strict["recall_sgrossatura"]["verdict"] == "FAIL"
    assert strict["fpr"]["verdict"] == "FAIL"
    assert loose["auroc"]["verdict"] == "PASS"
    assert loose["recall_foratura"]["verdict"] == "PASS"
    assert loose["recall_sgrossatura"]["verdict"] == "PASS"
    assert loose["fpr"]["verdict"] == "PASS"


def test_every_verdict_carries_observed_value():
    m = metrics(auroc=0.93, recall_foratura=0.85, fpr=0.03)
    v = go_no_go(m)
    assert set(v) == {"auroc", "recall_foratura", "recall_sgrossatura", "fpr"}
    for k in v:
        assert set(v[k]) == {"verdict", "observed"}
        assert v[k]["observed"] == m[k]
