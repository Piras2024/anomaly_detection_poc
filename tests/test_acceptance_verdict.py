#!/usr/bin/env python3
"""Acceptance-verdict tests for the experiment-matrix arms: CPU only,
hand-built metrics dicts in the runner's metrics.json shape, no frames, no
runs (prior art: test_go_no_go.py).

Black-box through the two verdict seams beside go_no_go: acceptance_verdict(
arm_metrics, control_metrics) -> per-criterion verdicts (go/no-go
non-inferiority on the arm's own metrics + the good-score tail comparison
against the control) with the overall "accepted" flag, and
condition_winner(verdicts) -> the first passing arm in the caller's order or
None. The boundary cases pin exactly what "a lower good-score tail" means:
p99 AND max strictly below the control on BOTH train-good and
validation-good."""
try:
    from pytest import raises
except ModuleNotFoundError:
    from mini_pytest import raises

import evaluation
from evaluation import acceptance_verdict, condition_winner


def metrics(**over):
    """Hand-built metrics dict in the metrics.json shape: a run passing
    go/no-go at the study thresholds, with good-score tails."""
    m = {"threshold": 12.3456, "fpr": 0.015, "auroc": 0.96, "f1_max": 0.91,
         "median_ms": 100.0, "p95_ms": 150.0,
         "recall_foratura": 0.92, "recall_sgrossatura": 0.95,
         "recall_untagged": 0.75,
         "train_good_p95": 8.0, "train_good_p99": 14.0, "train_good_max": 20.0,
         "val_good_p95": 9.0, "val_good_p99": 15.0, "val_good_max": 21.0}
    m.update(over)
    return m


def control(**over):
    """The arm's same-training-set control (the un-augmented twin the arm
    must beat): identical shape, tails strictly above the passing arm's."""
    tails = {"train_good_p99": 15.0, "train_good_max": 21.0,
             "val_good_p99": 16.0, "val_good_max": 22.0}
    tails.update(over)
    return metrics(**tails)


def test_passing_arm_with_lower_tails_is_accepted():
    v = acceptance_verdict(metrics(), control())
    assert v["accepted"] is True
    assert v["non_inferiority"]["auroc"]["verdict"] == "PASS"
    assert v["non_inferiority"]["fpr"]["verdict"] == "PASS"
    assert v["non_inferiority"]["recall_foratura"]["verdict"] == "PASS"
    assert v["tail"]["val_good_p99"]["verdict"] == "PASS"
    assert v["tail"]["train_good_max"]["verdict"] == "PASS"


def test_tail_verdicts_carry_arm_and_control_values():
    v = acceptance_verdict(metrics(), control())
    assert set(v["tail"]) == {"train_good_p99", "train_good_max",
                              "val_good_p99", "val_good_max"}
    observed = {k: v["tail"][k]["observed"] for k in v["tail"]}
    assert observed == {"train_good_p99": 14.0, "train_good_max": 20.0,
                        "val_good_p99": 15.0, "val_good_max": 21.0}
    assert v["tail"]["train_good_max"]["control"] == 21.0


def test_tail_equal_to_control_is_not_a_demonstrated_reduction():
    # "lower tail" is strict: a tail at the control's value demonstrates nothing
    v = acceptance_verdict(metrics(train_good_p99=15.0), control())
    assert v["tail"]["train_good_p99"]["verdict"] == "FAIL"
    assert v["accepted"] is False


def test_one_worse_tail_fails_the_whole_arm():
    v = acceptance_verdict(metrics(val_good_max=22.5), control())
    assert v["tail"]["val_good_max"]["verdict"] == "FAIL"
    assert v["tail"]["train_good_p99"]["verdict"] == "PASS"
    assert v["accepted"] is False


def test_go_no_go_gate_fails_the_arm_even_with_lower_tails():
    # non-inferiority is a gate: a bank that drifts AUROC below 0.95 is not
    # saved by a better tail (criteria fail independently, no masking)
    v = acceptance_verdict(metrics(auroc=0.9499), control())
    assert v["non_inferiority"]["auroc"]["verdict"] == "FAIL"
    assert v["tail"]["val_good_p99"]["verdict"] == "PASS"
    assert v["accepted"] is False


def test_recall_gate_fails_the_arm_independently():
    v = acceptance_verdict(metrics(recall_sgrossatura=0.8999), control())
    assert v["non_inferiority"]["recall_sgrossatura"]["verdict"] == "FAIL"
    assert v["accepted"] is False


def test_missing_tail_keys_raise_loudly():
    bare = {k: v for k, v in metrics().items() if not k.startswith("train_good")}
    with raises(ValueError, match="train_good"):
        acceptance_verdict(bare, control())
    bare_control = {k: v for k, v in control().items() if not k.startswith("val_good")}
    with raises(ValueError, match="val_good"):
        acceptance_verdict(metrics(), bare_control)


def test_condition_winner_picks_the_first_passing_arm_in_order():
    verdicts = {
        "H geo": {"accepted": False},
        "H geo_photo": {"accepted": True},
        "H gray geo": {"accepted": True},
    }
    assert condition_winner(verdicts) == "H geo_photo"


def test_condition_winner_is_none_when_no_arm_passes():
    assert condition_winner({"H geo": {"accepted": False}}) is None
    assert condition_winner({}) is None


def test_tail_key_strings_have_one_definition():
    # the tail-key strings live in one place (evaluation): the runner's
    # metrics.json keys and the night report's columns derive from these, and
    # ACCEPTANCE_TAILS stays the verdict's explicit p99/max subset
    assert evaluation.TAIL_STATS == ("p95", "p99", "max")
    assert evaluation.TRAIN_GOOD_TAILS == ("train_good_p95", "train_good_p99",
                                           "train_good_max")
    assert evaluation.VAL_GOOD_TAILS == ("val_good_p95", "val_good_p99", "val_good_max")
    assert evaluation.ACCEPTANCE_TAILS == ("train_good_p99", "train_good_max",
                                           "val_good_p99", "val_good_max")
