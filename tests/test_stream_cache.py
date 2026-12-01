#!/usr/bin/env python3
"""Stream-cache tests: CPU only, tiny deterministic re-iterable streams.

Black-box through the builder seam: a source stream that publishes
patches_per_epoch, the recipe's stream_cache key and a cache directory in,
bank tensor + counters out. The core invariant: a cached fit consumes the
source once and every pass replays the same fp16-quantized batches, so the
bank equals the uncached fit over a pre-quantized stream while the source is
read a single time. No GPU, no dataset tree, no loader or extractor
stand-ins: the cache knows none."""
import os
import shutil
import tempfile
import time
import weakref
from pathlib import Path

import torch

from patchcore import StreamCache, MemoryBank, sequential_coreset

try:
    from pytest import raises
except ModuleNotFoundError:
    from mini_pytest import raises

CPU = torch.device("cpu")


def recipe(**over):
    base = {"coreset_size": 8, "coreset_epochs": 3}
    base.update(over)
    return base


class CountingStream:
    """Re-iterable stream over fixed batches: counts every full pass
    (extraction) and publishes patches_per_epoch after the first batch — the
    _FeatureStream contract the replay cache sizes from."""

    def __init__(self, batches):
        self.batches = batches
        self.extractions = 0
        self.patches_per_epoch = None

    def __iter__(self):
        self.extractions += 1
        for i, b in enumerate(self.batches):
            if i == 0:
                self.patches_per_epoch = sum(x.shape[0] for x in self.batches)
            yield b.clone()


class LeakCheckingSource:
    """Re-iterable stream that arms a release check per batch: when the cache
    pulls batch k+1, batch k must be collectable — both the fp32 source batch
    (the cache pass's own loop variable) and the fp16 copy it handed over
    (held by the writer thread until its write completes). `pace` runs before
    each check so the queue's intended in-flight depth (the writer still
    draining batch k) is never mistaken for a leak."""

    def __init__(self, batches, pace=None):
        self.batches = batches
        self.extractions = 0
        self.patches_per_epoch = None
        self.pace = pace
        self.prev_out = None
        self.prev_fp16 = None
        self.prev_rows = None

    def __iter__(self):
        self.extractions += 1
        for i, b in enumerate(self.batches):
            if i == 0:
                self.patches_per_epoch = sum(x.shape[0] for x in self.batches)
            else:
                if self.pace is not None:
                    self.pace()
                assert self.prev_out() is None, "cache pass still holds the previous fp32 batch"
                assert self.prev_fp16() is None, "cache pass or writer still holds the previous fp16 batch"
            out = b.clone()
            self.prev_out = weakref.ref(out)
            yield out
            del out  # drop this frame's own reference before the next check


def source_values(n=64, dim=4, seed=0):
    """Clustered random features with misaligned batch boundaries, so the
    cached passes exercise fill, replace and the replayed decisions."""
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(5, dim, generator=g)
    x = centers[torch.randint(0, 5, (n,), generator=g)] + 0.3 * torch.randn(n, dim, generator=g)
    return [x[i:i + 7] for i in range(0, n, 7)]


def counters(meta):
    return {k: meta[k] for k in ("bank_patches", "patches_seen", "replacements", "epochs_run")}


def test_cached_fit_extracts_once_and_matches_the_prequantized_uncached_bank():
    # the cached bank consumes the fp16-quantized stream in every pass: it is
    # bit-identical to the uncached fit over the same values pre-quantized,
    # while the source is extracted exactly once for the whole fit
    batches = source_values()
    with tempfile.TemporaryDirectory() as d:
        cached_src = CountingStream(batches)
        bank, meta = sequential_coreset(cached_src, recipe(stream_cache="fp16"),
                                        device=CPU, stream_cache_dir=d)
        assert cached_src.extractions == 1
        assert meta["epochs_run"] >= 2  # the replay path is actually exercised
    preq = [b.to(torch.float16).to(torch.float32) for b in batches]
    bank_ref, meta_ref = sequential_coreset(CountingStream(preq), recipe(), device=CPU)
    assert torch.equal(bank, bank_ref)
    assert counters(meta) == counters(meta_ref)


def test_uncached_fit_extracts_every_pass():
    # the same stream without the cache re-extracts once per pass: the cache,
    # not the builder, is what collapses the passes into one extraction
    src = CountingStream(source_values())
    _, meta = sequential_coreset(src, recipe(), device=CPU)
    assert src.extractions == meta["epochs_run"] >= 2


def test_cache_file_is_ephemeral():
    batches = source_values()
    with tempfile.TemporaryDirectory() as d:
        sequential_coreset(CountingStream(batches), recipe(stream_cache="fp16"),
                           device=CPU, stream_cache_dir=d)
        assert list(Path(d).iterdir()) == []


def test_cache_recipe_over_a_materialized_list_fails_loudly():
    # a list is already in memory and carries no patches_per_epoch: under an
    # fp16 recipe it could only silently consume fp32 — refused by name
    batches = source_values()
    with tempfile.TemporaryDirectory() as d:
        with raises(ValueError, match="stream_cache|list"):
            sequential_coreset(batches, recipe(stream_cache="fp16"), device=CPU,
                               stream_cache_dir=d)


def test_cache_recipe_without_stream_cache_dir_fails_loudly():
    with raises(ValueError, match="stream_cache_dir"):
        sequential_coreset(CountingStream(source_values()), recipe(stream_cache="fp16"),
                           device=CPU)


def test_cache_recipe_on_a_stream_without_patches_per_epoch_fails_loudly():
    class NoCount:
        def __iter__(self):
            yield from (b.clone() for b in source_values())

    with tempfile.TemporaryDirectory() as d:
        with raises(ValueError, match="patches_per_epoch"):
            sequential_coreset(NoCount(), recipe(stream_cache="fp16"), device=CPU,
                               stream_cache_dir=d)


def test_cache_insufficient_space_fails_before_the_first_batch():
    # no pytest fixtures here (mini_pytest runs plain functions): patch
    # shutil.disk_usage directly and restore in finally
    real = shutil.disk_usage

    def tiny_free(path):
        return real(path)._replace(free=1)

    shutil.disk_usage = tiny_free
    try:
        with tempfile.TemporaryDirectory() as d:
            with raises(ValueError, match="free space|GiB"):
                sequential_coreset(CountingStream(source_values()), recipe(stream_cache="fp16"),
                                   device=CPU, stream_cache_dir=d)
            assert list(Path(d).iterdir()) == []
    finally:
        shutil.disk_usage = real


def test_writer_failure_surfaces_on_the_producer_and_cleans_up():
    # the writer thread owns the I/O: its failure must abort the fit loudly
    # on the producer side (never a hang, never a half-cached fp32 fit) and
    # close() must still remove the partial file
    real_fdatasync = os.fdatasync
    calls = {"n": 0}

    def flaky(fd):
        calls["n"] += 1
        if calls["n"] > 2:
            raise OSError("disk gone")
        return real_fdatasync(fd)

    os.fdatasync = flaky
    try:
        with tempfile.TemporaryDirectory() as d:
            with raises(RuntimeError, match="stream cache writer"):
                sequential_coreset(CountingStream(source_values()),
                                   recipe(stream_cache="fp16", coreset_epochs=1),
                                   device=CPU, stream_cache_dir=d)
            assert list(Path(d).iterdir()) == []
    finally:
        os.fdatasync = real_fdatasync


def test_no_cache_recipe_ignores_the_cache_dir():
    with tempfile.TemporaryDirectory() as d:
        sequential_coreset(CountingStream(source_values()), recipe(), device=CPU,
                           stream_cache_dir=d)
        assert list(Path(d).iterdir()) == []


def test_fit_refuses_the_cache_for_a_view_policy_stream():
    # a view-policy stream changes every pass: the replay cache cannot serve
    # it, and the fit refuses the combination instead of caching pass 1
    from test_bank_recipe import FakeExtractor, feature_loader, global_recipe

    r = global_recipe(stream_cache="fp16", augmentation="geo", aug_seed=7)
    with tempfile.TemporaryDirectory() as d:
        with raises(ValueError, match="stream_cache"):
            MemoryBank(device=CPU).fit(FakeExtractor(), feature_loader(),
                                       recipe=r, stream_cache_dir=d)


def test_stream_cache_direct_use_replays_exact_batches():
    # the cache alone: pass 2+ hand back exactly the batches pass 1 yielded
    # (fp16-quantized), batch boundaries included
    batches = source_values()
    with tempfile.TemporaryDirectory() as d:
        cache = StreamCache(CountingStream(batches), d)
        first = [b.clone() for b in cache]
        second = [b.clone() for b in cache]
        cache.close()
    assert len(first) == len(second) == len(batches)
    for a, b in zip(first, second):
        assert torch.equal(a, b)
        assert a.dtype == torch.float16


def test_cache_pass_releases_each_batch_before_pulling_the_next():
    # pass 1 must honor the stream's release contract (the invariant behind
    # the pass-1 VRAM budget): when the cache asks the source for batch k+1,
    # batch k is collectable — the fp32 source batch and the fp16 copy both,
    # wherever the pass frame and the writer thread held them
    batches = source_values()
    src = LeakCheckingSource(batches)
    with tempfile.TemporaryDirectory() as d:
        cache = StreamCache(src, d)

        def pace():
            # wait for the writer to finish batch k's write: from that point
            # on, a live fp16 batch can only be a stale frame reference
            need = src.prev_rows * cache.width * 2
            deadline = time.monotonic() + 10.0
            while cache.bytes_written < need and time.monotonic() < deadline:
                time.sleep(0.005)
            assert cache.bytes_written >= need, "writer never finished the previous batch"
            assert cache.error is None, f"stream cache writer failed: {cache.error}"

        src.pace = pace
        it = cache.__iter__()
        rows_seen = 0
        while True:
            try:
                q = next(it)
            except StopIteration:
                break
            rows_seen += int(q.shape[0])
            src.prev_fp16 = weakref.ref(q)
            src.prev_rows = rows_seen  # cumulative: bytes_written is cumulative
            q = None
        assert src.extractions == 1
        assert cache.counts == [b.shape[0] for b in batches]
        cache.close()
