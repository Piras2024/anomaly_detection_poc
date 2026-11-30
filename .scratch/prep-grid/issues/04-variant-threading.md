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

**Status:** claimed

- [ ] `prep_variant` threaded: dataset → loaders → fit (poc) and score (bank recipe)
- [ ] Shared expand-to-3 step in `patchcore` + `tiling`; none path bit-identical
- [ ] Oracles updated in lockstep; channels/tile/scoring-loader pins added
- [ ] Full suite green on CPU
