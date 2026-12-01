#!/usr/bin/env python3
"""Night default-flip persistence tests (spec story 29): the winning arm's
policy knobs land in a JSON overrides file next to the night outputs and the
night config assembly applies them on top of the code defaults for the
condition's study runs — persist, then the next assembly sees the flip;
failing arms change nothing; a newer winning run supersedes the stored one.
CPU only, temp dirs, no runs, no GPU (prior art: test_night_factorial)."""
import tempfile
from pathlib import Path

from test_acceptance_verdict import control, metrics
from test_night_factorial import pair_metrics

import night_run
from night_run import AUG_SEED


def passing_verdict():
    """The forate verdict whose winner is the baseline geo arm."""
    return night_run.condition_verdict("forate", pair_metrics())


def test_persist_then_the_next_assembly_sees_the_flip():
    v = passing_verdict()  # winner: H geo
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "study_flips.json"
        assert night_run.persist_flip("forate", v, path) == path
        flips = night_run.load_flips(path)
        assert flips["forate"]["arm"] == "H geo"
        assert flips["forate"]["study"] == {
            "augmentation": "geo", "aug_seed": AUG_SEED, "gray_split": "none"}
        entry = night_run.seq(8192)  # the code default the assembly starts from
        flipped = night_run.apply_flip(entry, "forate", flips)
        assert (flipped.augmentation, flipped.aug_seed, flipped.gray_split) == (
            "geo", AUG_SEED, "none")
        # only the policy knobs flip; the night knobs stand
        assert flipped.coreset_size == entry.coreset_size == 8192
        assert flipped.coreset_epochs == entry.coreset_epochs
        assert flipped.crop_margin_px == night_run.BASE.crop_margin_px


def test_a_condition_without_a_flip_runs_on_the_code_defaults():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "study_flips.json"
        night_run.persist_flip("forate", passing_verdict(), path)
        entry = night_run.seq(8192)
        # non_forate has no stored flip: unchanged; the other condition's
        # flip never leaks into it
        assert night_run.apply_flip(entry, "non_forate", night_run.load_flips(path)) == entry
        assert night_run.apply_flip(entry, "forate", {}) == entry


def test_failing_arms_change_nothing():
    m = pair_metrics()
    m["c6geo"] = control(auroc=0.5)  # the only passer now fails its gate
    v = night_run.condition_verdict("forate", m)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "study_flips.json"
        assert night_run.persist_flip("forate", v, path) is None
        assert not path.exists()
        assert night_run.load_flips(path) == {}
        assert night_run.apply_flip(night_run.seq(8192), "forate", {}) == night_run.seq(8192)


def test_a_newer_winning_run_supersedes_the_stored_flip():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "study_flips.json"
        night_run.persist_flip("forate", passing_verdict(), path)  # H geo lands
        m = pair_metrics()
        m["c6geo"] = control(auroc=0.5)
        m["c6graygeo"] = metrics(auroc=0.951)  # a later night: gray geo wins
        night_run.persist_flip("forate", night_run.condition_verdict("forate", m), path)
        flips = night_run.load_flips(path)
        assert flips["forate"]["arm"] == "H gray geo"
        flipped = night_run.apply_flip(night_run.seq(8192), "forate", flips)
        assert flipped.gray_split == "tag"
        assert flipped.augmentation == "geo"


def test_the_applied_flip_is_reported():
    v = passing_verdict()
    flip = {"arm": "H geo", "night": "20260101_000000",
            "study": v["verdicts"]["H geo"]["study"]}
    line = night_run.format_applied_flip("forate", flip)
    assert "forate" in line and "H geo" in line
    assert "geo" in line and str(AUG_SEED) in line


def test_a_persisted_flip_carrying_a_retired_fps_key_fails_the_assembly():
    try:
        night_run.apply_flip(night_run.seq(8192), "forate",
                             {"forate": {"arm": "old", "night": "n",
                                         "study": {"coreset_mode": "fps"}}})
    except ValueError as err:
        assert "coreset_mode" in str(err)
        assert "FPS mode was removed" in str(err)
    else:
        raise AssertionError("retired FPS keys in a persisted flip must fail loudly")
