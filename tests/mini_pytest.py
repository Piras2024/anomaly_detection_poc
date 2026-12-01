#!/usr/bin/env python3
"""Minimal offline stand-in for pytest: pytest is not pip-installable in this
env right now (no network, see .scratch/bank-recipe/issues/01). Collects
test_*.py files, runs their test_* functions, prints failures with tracebacks
and exits non-zero on any failure. `raises` mirrors pytest.raises (exception
type + regex match). Tests written this way run unchanged under real pytest
once it joins the environment (`python -m pytest tests`)."""
import importlib.util
import inspect
import os
import re
import sys
import traceback
from pathlib import Path


class _Raises:
    def __init__(self, expected, match=None):
        self.expected, self.match, self.value = expected, match, None

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is None or not isinstance(ev, self.expected):
            return False
        self.value = ev
        if self.match is not None and not re.search(self.match, str(ev)):
            raise AssertionError(f"{ev!r} does not match {self.match!r}")
        return True


def raises(expected, match=None):
    return _Raises(expected, match=match)


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv):
    here, repo = Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent
    # the offline suite runs single-process: the fixture worlds are a handful
    # of tiny PNGs and gain nothing from prep worker forks (set
    # POC_LOADER_WORKERS explicitly to exercise the multi-worker loader here)
    os.environ.setdefault("POC_LOADER_WORKERS", "0")
    for p in (repo, repo / "seqpatchcore", here):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    files = []
    for arg in argv:
        arg = Path(arg)
        files.extend(sorted(arg.glob("test_*.py")) if arg.is_dir() else [arg])
    passed, failures = 0, []
    for i, f in enumerate(files):
        mod = _load_module(f, f"test_module_{i}")
        tests = [fn for name, fn in vars(mod).items()
                 if name.startswith("test_") and inspect.isfunction(fn) and fn.__module__ == mod.__name__]
        for fn in tests:
            try:
                fn()
                passed += 1
                print(f"{f.name}::{fn.__name__} PASSED")
            except Exception:
                failures.append((f.name, fn.__name__, traceback.format_exc()))
                print(f"{f.name}::{fn.__name__} FAILED")
    for fname, tname, tb in failures:
        print(f"\n--- {fname}::{tname} ---\n{tb}")
    print(f"\n{passed} passed, {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
