#!/usr/bin/env python3
"""latest_run_dir tests: CPU only, synthetic run directories in tmp dirs, no
real runs, no dataset.

Black-box through the one seam, latest_run_dir(runs_dir, condition, config)
-> Path: run dirs are named {stamp}_{condition}_{config}
(runner.new_run_dir, stamp YYYYMMDD_HHMMSS), the leading stamp is stripped and
the remainder must equal {condition}_{config} exactly, to the end of the name
— anchored, not substring-based, so a later-stamped non_forate_c6 dir can
never be picked when the forate c6 baseline is asked for, and config names
keep their underscores (c4notiled_nonforate). The max stamp wins; files,
non-run dirs and a no-match lookup never match silently — the lookup raises
loudly instead."""
from contextlib import contextmanager
import tempfile
from pathlib import Path

try:
    from pytest import raises
except ModuleNotFoundError:
    from mini_pytest import raises

from evaluation import latest_run_dir


@contextmanager
def runs_tree(*names):
    """Temporary runs dir with the named run dirs created (empty)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in names:
            (root / name).mkdir()
        yield root


def test_picks_the_max_stamp_exact_match():
    with runs_tree("20261126_090000_forate_c6", "20261127_101611_forate_c6",
                   "20261125_120000_forate_c4") as root:
        assert latest_run_dir(root, "forate", "c6") == root / "20261127_101611_forate_c6"


def test_later_stamped_non_forate_c6_never_serves_as_the_forate_baseline():
    with runs_tree("20261126_090000_forate_c6",
                   "20261127_083515_non_forate_c6") as root:
        assert latest_run_dir(root, "forate", "c6") == root / "20261126_090000_forate_c6"
        assert latest_run_dir(root, "non_forate", "c6") == root / "20261127_083515_non_forate_c6"


def test_config_names_with_underscores_match_exactly_to_the_end_of_the_name():
    with runs_tree("20261126_181552_non_forate_c4notiled_nonforate") as root:
        assert latest_run_dir(root, "non_forate",
                              "c4notiled_nonforate") == root / "20261126_181552_non_forate_c4notiled_nonforate"
        with raises(ValueError, match="c4notiled"):
            latest_run_dir(root, "non_forate", "c4notiled")  # a prefix is not a match


def test_no_match_raises_loudly():
    with runs_tree("20261127_101611_forate_c6") as root:
        with raises(ValueError, match="forate/c9"):
            latest_run_dir(root, "forate", "c9")
        with raises(ValueError, match="no run dir"):
            latest_run_dir(root, "merged", "merged_seq1024")


def test_files_and_non_run_dirs_are_ignored():
    with runs_tree("20261127_101611_forate_c6", "not_a_run_dir") as root:
        (root / "20261127_101612_forate_c6").write_text("a file, not a run dir")
        assert latest_run_dir(root, "forate", "c6") == root / "20261127_101611_forate_c6"
