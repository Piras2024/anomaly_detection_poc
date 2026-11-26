#!/usr/bin/env python3
"""Sequential-builder seam tests: CPU only, tiny hand-traced feature streams.

Black-box through the builder seam only: an iterable of per-batch patch-feature
tensors plus the recipe and a device in, bank tensor + finalized meta out. The
expected banks and counters are hand-computed from the paper's replacement rule
(arXiv 2501.09579 §IV) on 1-D features where distances are |a - b| — never by
re-running the code's arithmetic. No GPU, no dataset tree, no loader or
extractor stand-ins: the builder knows none."""
import weakref

import torch

from patchcore import sequential_coreset

try:
    from pytest import raises
except ModuleNotFoundError:
    from mini_pytest import raises

CPU = torch.device("cpu")


def recipe(size, epochs):
    """The only recipe keys the builder may know, fabricated by hand."""
    return {"coreset_size": size, "coreset_epochs": epochs}


def stream(*values, rows_per_batch=1):
    """A re-iterable stream of per-batch (B, 1) feature tensors."""
    batches = [values[i:i + rows_per_batch]
               for i in range(0, len(values), rows_per_batch)]
    return [torch.tensor(b, dtype=torch.float32).view(-1, 1) for b in batches]


def assert_bank(bank, expected):
    """Sorted bank content equals the hand-traced expectation (fp32 tolerant:
    the oracle values are decimal, the bank is fp32)."""
    torch.testing.assert_close(bank.view(-1).sort().values,
                               torch.tensor(expected, dtype=torch.float32))


def test_smaller_stream_fills_whole_coreset_and_never_replaces():
    batches = stream(0.0, 1.0, 10.0)
    bank, meta = sequential_coreset(batches, recipe(size=4, epochs=5), device=CPU)
    assert bank.shape == (3, 1)
    assert_bank(bank, [0.0, 1.0, 10.0])
    assert meta == {**recipe(size=4, epochs=5), "bank_patches": 3,
                    "patches_seen": 3, "replacements": 0, "epochs_run": 1}


def test_stream_of_exactly_coreset_size_stops_after_one_pass():
    batches = stream(0.0, 1.0, 10.0)
    bank, meta = sequential_coreset(batches, recipe(size=3, epochs=5), device=CPU)
    assert bank.shape == (3, 1)
    assert_bank(bank, [0.0, 1.0, 10.0])
    assert meta["bank_patches"] == 3 and meta["patches_seen"] == 3
    assert meta["replacements"] == 0 and meta["epochs_run"] == 1


def test_distinctive_patch_replaces_member_of_closest_pair():
    # Fill [0, 1, 0.4]: closest pair (0, 0.4) at distance 0.4 -> lower member
    # is index 0. Patch 10.0 is 9.0 away from the bank, 9.0 > 0.4: replace
    # index 0 -> bank [10, 1, 0.4].
    batches = stream(0.0, 1.0, 0.4, 10.0, rows_per_batch=2)
    bank, meta = sequential_coreset(batches, recipe(size=3, epochs=1), device=CPU)
    assert bank.shape == (3, 1)
    assert_bank(bank, [0.4, 1.0, 10.0])
    assert meta == {**recipe(size=3, epochs=1), "bank_patches": 3,
                    "patches_seen": 4, "replacements": 1, "epochs_run": 1}


def test_near_duplicate_patch_replaces_nothing():
    # Fill [0, 1, 0.4]: patch 0.5 is 0.1 away from the bank, 0.1 is not
    # strictly greater than the closest-pair distance 0.4: no replacement.
    batches = stream(0.0, 1.0, 0.4, 0.5)
    bank, meta = sequential_coreset(batches, recipe(size=3, epochs=1), device=CPU)
    assert_bank(bank, [0.0, 0.4, 1.0])
    assert meta["replacements"] == 0 and meta["patches_seen"] == 4


def test_replacement_threshold_is_the_closest_pair_distance():
    # Fill [0, 1, 0.4]: patch 2.0 is 1.0 from the bank, strictly between the
    # closest-pair distance 0.4 (replace) and the index-2 position it lands
    # past (no replace): the compared threshold must be the distance itself.
    batches = stream(0.0, 1.0, 0.4, 2.0)
    bank, meta = sequential_coreset(batches, recipe(size=3, epochs=1), device=CPU)
    assert_bank(bank, [0.4, 1.0, 2.0])
    assert meta["replacements"] == 1 and meta["patches_seen"] == 4


def test_replacements_feed_subsequent_decisions():
    # Fill [0, 1, 5]: 10.0 (distance 5) replaces index 0 of the closest pair
    # (0, 1), leaving bank [10, 1, 5] whose closest pair (1, 5) is 4.0 apart.
    # Patch 3.0 is 2.0 from the bank: 2 > the stale pre-replacement minimum 1
    # would replace, but 2 < the refreshed minimum 4 must not.
    batches = stream(0.0, 1.0, 5.0, 10.0, 3.0)
    bank, meta = sequential_coreset(batches, recipe(size=3, epochs=1), device=CPU)
    assert_bank(bank, [1.0, 5.0, 10.0])
    assert meta["replacements"] == 1 and meta["patches_seen"] == 5


def test_second_replacement_targets_lower_index_of_new_argmin_pair():
    # Fill [0, 1, 5]: 10.0 replaces index 0 -> [10, 1, 5] with closest pair
    # (1, 5) at indices (1, 2). 20.0 is 10.0 from the bank, 10 > 4: the lower
    # member index 1 is replaced -> [10, 20, 5]; replacing the upper member
    # instead would leave 1.0 in the bank.
    batches = stream(0.0, 1.0, 5.0, 10.0, 20.0)
    bank, meta = sequential_coreset(batches, recipe(size=3, epochs=1), device=CPU)
    assert_bank(bank, [5.0, 10.0, 20.0])
    assert meta == {**recipe(size=3, epochs=1), "bank_patches": 3,
                    "patches_seen": 5, "replacements": 2, "epochs_run": 1}


def test_early_stop_after_zero_replacement_epoch():
    # Epoch 1: fill [0, 1, 5], 10.0 replaces index 0. Epoch 2: every replayed
    # patch is at distance <= 1.0 < the refreshed closest pair 4.0: zero
    # replacements stop the passes well before the cap of 10.
    batches = stream(0.0, 1.0, 5.0, 10.0)
    bank, meta = sequential_coreset(batches, recipe(size=3, epochs=10), device=CPU)
    assert_bank(bank, [1.0, 5.0, 10.0])
    assert meta == {**recipe(size=3, epochs=10), "bank_patches": 3,
                    "patches_seen": 8, "replacements": 1, "epochs_run": 2}


def test_epoch_cap_truncates_before_early_stop():
    # Epoch 1 replaces once; a cap of 1 stops there (no zero-replacement epoch
    # has been seen), while a cap of 2 runs the (empty-handed) second pass.
    batches = stream(0.0, 1.0, 5.0, 10.0)
    _, capped = sequential_coreset(batches, recipe(size=3, epochs=1), device=CPU)
    assert capped["epochs_run"] == 1 and capped["replacements"] == 1
    assert capped["patches_seen"] == 4
    batches = stream(0.0, 1.0, 5.0, 10.0)
    _, two = sequential_coreset(batches, recipe(size=3, epochs=2), device=CPU)
    assert two["epochs_run"] == 2 and two["replacements"] == 1
    assert two["patches_seen"] == 8


def test_recipe_missing_coreset_size_fails_loudly():
    with raises(KeyError, match="coreset_size"):
        sequential_coreset(stream(0.0, 1.0), {"coreset_epochs": 1}, device=CPU)


def test_new_point_becomes_nearest_neighbor_of_a_later_patch_in_the_same_batch():
    # One batch: fill [0, 1, 5]; 10.0 (distance 5 > 1) replaces index 0 ->
    # [10, 1, 5], closest pair (1, 5) at 4.0. Patch 9.5 is 0.5 from the new
    # point 10: no replacement. Against the pre-replacement bank it would be
    # 4.5 away (> 4) — a decision on stale distances would replace.
    for chunk in (1, 2, 4096):
        batches = stream(0.0, 1.0, 5.0, 10.0, 9.5, rows_per_batch=5)
        bank, meta = sequential_coreset(batches, recipe(size=3, epochs=1), device=CPU,
                                        chunk=chunk)
        assert_bank(bank, [1.0, 5.0, 10.0])
        assert meta["replacements"] == 1 and meta["patches_seen"] == 5


def test_evicted_point_stops_being_a_later_patchs_nearest_neighbor():
    # One batch: fill [0, 0.1, 3], closest pair (0, 0.1) at 0.1 -> index 0.
    # 6.0 (distance 3 > 0.1) replaces index 0 -> [6, 0.1, 3], closest pair
    # (0.1, 3) at 2.9 -> index 1. Patch -2.85 is 2.95 from the bank (its old
    # nearest neighbor 0 is gone): 2.95 > 2.9 replaces index 1 -> [6, -2.85, 3].
    # Against the evicted point it would be 2.85 away (< 2.9): no replacement.
    for chunk in (1, 2, 4096):
        batches = stream(0.0, 0.1, 3.0, 6.0, -2.85, rows_per_batch=5)
        bank, meta = sequential_coreset(batches, recipe(size=3, epochs=1), device=CPU,
                                        chunk=chunk)
        assert_bank(bank, [-2.85, 3.0, 6.0])
        assert meta["replacements"] == 2 and meta["patches_seen"] == 5


def oracle(x, size, epochs):
    """Independent fp64 reference of the paper's rule, one patch at a time,
    recomputing every distance from scratch: fill with the first `size` rows,
    then replace the lower-index member of the closest pair whenever a patch
    is strictly farther from the bank than that pair; epochs until one
    makes no replacement, capped."""
    x = x.double()
    bank = x[:size].clone()
    if x.shape[0] <= size:
        return bank, 0, 1
    total, run = 0, 0
    for e in range(epochs):
        run += 1
        replaced = 0
        for p in (x[size:] if e == 0 else x):
            d = torch.cdist(bank, bank)
            d.fill_diagonal_(float("inf"))
            flat = int(d.argmin())
            if (bank - p).norm(dim=1).min() > d.view(-1)[flat]:
                bank[flat // size] = p
                replaced += 1
        total += replaced
        if replaced == 0:
            break
    return bank, total, run


def test_matches_fp64_oracle_on_random_streams_with_misaligned_chunks():
    # Batch (37) and chunk (5) boundaries do not line up with each other or
    # with the fill size (16), so replacements land mid-chunk, at chunk ends
    # and across batches; several epochs replay the stream.
    for seed in (0, 1, 2):
        g = torch.Generator().manual_seed(seed)
        centers = torch.randn(6, 8, generator=g)
        x = centers[torch.randint(0, 6, (300,), generator=g)] + 0.3 * torch.randn(300, 8, generator=g)
        want_bank, want_reps, want_run = oracle(x, size=16, epochs=4)
        assert want_reps > 0 and want_run >= 2  # the stream exercises the replace phase
        bank, meta = sequential_coreset(list(x.split(37)), recipe(size=16, epochs=4),
                                        device=CPU, chunk=5)
        assert torch.equal(bank.double(), want_bank), f"seed {seed}"
        assert meta["replacements"] == want_reps and meta["epochs_run"] == want_run
        assert meta["patches_seen"] == 16 + (want_run * 300 - 16)


class LeakCheckingStream:
    """Re-iterable stream that fails if the builder still references the
    previous batch when it asks for the next one (on the GPU the previous
    batch would stack on the next forward's peak)."""

    def __init__(self, batches):
        self.batches = batches

    def __iter__(self):
        prev = None
        for b in self.batches:
            assert prev is None or prev() is None, "builder still holds the previous batch"
            out = b.clone()
            prev = weakref.ref(out)
            yield out
            del out


def test_builder_releases_each_batch_before_pulling_the_next():
    for size in (2, 64):  # replace phase and fill-only
        batches = stream(0.0, 1.0, 5.0, 10.0, 9.5, 3.0, rows_per_batch=2)
        bank, meta = sequential_coreset(LeakCheckingStream(batches), recipe(size=size, epochs=2),
                                        device=CPU)
        assert meta["patches_seen"] >= 6
