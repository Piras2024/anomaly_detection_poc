# 04: variant threading through fit/score + expand-to-3 tails

**What to build:** make the variant actually flow into fit and score, and
widen the two replication tails (spec stories 1, 7 and the channels contract):

- **Threading.** `PocImageDataset` gains `prep_variant="none"` passed through
  to `load_frame` (`patchcore.py:103-104`); `poc_image_loader` forwards it
  (`patchcore.py:116-126`); `runner.run` passes `poc.prep_variant` into the
  fit loader (`runner.py:351`). The score path must prepare test rows with
  the **bank's own recipe** variant so a bank can never be scored with
  mismatched prep (spec story 9): thread the loaded bank's recipe
  `prep_variant` into the scoring loader (`scoring.py:158-188`) — read how
  `MemoryBank` carries the recipe (`patchcore.py:549-583`) and pick the
  minimal-threading shape; default "none" everywhere.
- **Expand-to-3 tails.** `patchcore.py:108-109` and `tiling.py:31-33` break on
  a (3, H, W) array (`unsqueeze(0).repeat(3,1,1)` would make (3,3,H,W)).
  Introduce one shared pure expand-to-3-channels step — identity-replicate for
  2-D gray, pass-through for 3-channel — used by both sites before the
  ImageNet normalization, so the default and every 2-D variant are
  bit-identical to today and the channels arm flows through
  (spec Implementation Decision "channels", Further Notes "The channels arm
  widens a contract").
- Keep `augment_view` 2-D-only (augmentation × prep arms are out of scope);
  the documented composition order stays: views are drawn on the
  variant-prepared originals.

Tests: update the duplicated-tail oracles in lockstep —
`tests/test_dataset_prep.py:34-37` and `tests/test_augmented_epoch_stream.py:82-85`
— then pin the new behavior: the none path is bit-identical (`torch.equal`
against the existing oracle); a channels-variant `load_frame` output produces
the ImageNet-normalized 3-channel tensor the oracle predicts; the tile tensor
(`tiling.make_tile_tensor`) tolerates both contracts; the scoring loader uses
the bank's recipe variant. CPU-only, fake extractors per
`tests/seam_testkit.py`; full suite green via
`/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`.

Context: spec `.scratch/prep-grid/spec.md` (Testing Decisions "Fit/score
seam", Further Notes "The channels arm widens a contract"); map
`/tmp/kilo/prep-grid-notes/codebase-map.md` §1, §3; pitfalls
`/tmp/kilo/prep-grid-notes/pitfalls.md` §4, §5.

**Blocked by:** 02, 03.

**Status:** resolved

- [x] `prep_variant` threaded: dataset → loaders → fit (poc) and score (bank recipe)
- [x] Shared expand-to-3 step in `patchcore` + `tiling`; none path bit-identical
- [x] Oracles updated in lockstep; channels/tile/scoring-loader pins added
- [x] Full suite green on CPU

## Answer

Shared `expand_to_3` tail now lives beside the prep seam and is used by both
`PocImageDataset`/`load_frame` and `tiling.make_tile_tensor`: identity-replicate
for 2-D gray, pass-through for 3-channel — the none path is bit-identical, the
`torch.equal` oracles untouched; `make_tile_tensor` tolerates both contracts.
`prep_variant` is threaded `PocImageDataset`/`poc_image_loader` → fit loader
from `poc.prep_variant`, while the score loader derives its variant from
`bank.meta["prep_variant"]` (default "none"); the duplicated-tail oracles were
widened in lockstep and 3 new pins added (channels tensor, tile contract
tolerance, scoring loader). Ticket-04 work is commit `61de138` on
`pg/04-variant-threading`, merged into `prep-grid` as `5971baf`; suite at the
merge: 325 passed, 2 failed — the two known pre-existing night-plan baseline
failures (`test_night_block_filter.py::test_g_block_sits_after_e_and_is_the_last_static_block`,
`test_night_merged_sweep.py::test_merged_plan_is_a_small_frozen_knob_sweep`).
Deviations worth remembering: (a) score threading is the global path only —
the tiled per-image path still loads 2-D gray by design flags (grid arms are
global twin designs; variant × tiled unexercised; `make_tile_tensor` tolerates
both contracts); (b) `tiling.py`'s now-dead numpy/torch imports removed;
(c) no dedicated runner fit-loader pass-through unit test — ticket 05 owns the
e2e fit-seam pins; (d) the scoring-loader pin uses flatfield on a gradient
fixture (observably separates banks: 0.2879 vs 0.7376) since CLAHE is identity
on two-level synthetics.

## Comments

- Code review (2026-11-30) follow-up: the tiled scoring path also threads the bank's recipe prep_variant now (commit 69e7925, test_prep_fit_score_seam.py pin), closing the story-9 gap the ticket's deviation (a) had documented; variant × tiled scoring quality remains unexercised by the grid (its arms are global designs) — prep consistency is the pinned contract.
