# 02: prep seam — channels + polar512 variants

**What to build:** the two contract-touching variants in `preprocessing.py`,
registered in the same module-level table ticket 01 created:

- **channels**: the gray-replication tail's input becomes a real 3-channel
  stack — (grayscale, CLAHE, absolute Sobel magnitude). Crop first (per the
  fixed composition order), build the stack at native crop resolution, then
  resize each channel to `resize` with the same resampling as today's path
  (bilinear) and stack. Channel 0 must equal the grayscale input after the
  shared resize. CLAHE reuses the ticket-01 implementation and constants;
  the Sobel magnitude convention is a named registry constant — pin one
  (e.g. per-axis `scipy.ndimage.sobel`, `np.hypot`, scaled so a full-scale
  step edge maps to 255, clip-then-truncate), deterministic, documented in the
  registry. The seam's return contract widens from grayscale 2-D array to
  "grayscale or (3, H, W) uint8 array" for this variant only
  (spec Further Notes "The channels arm widens a contract"); every consumer's
  replication tail is made to tolerate both in ticket 04 — not here.
- **polar512**: full-disc polar unwrap — 512 uniform angles × 512 uniform
  radii, bilinear sampling, from the measured piece center out to the crop
  radius. For this variant the unwrap **replaces the crop+resize pair
  entirely** (the crop is the disc): `load_frame` skips the registered-rect
  crop and the `resize` argument, and unwraps the decoded (canonically
  rotated) full frame. Center/radius from the row's bbox columns as in
  ticket 01's flatbg (full-frame coords, `pixel_baseline._piece_center`
  precedent), radius = the row's registered crop side / 2. Rows without a
  measured bbox or crop → loud error naming the missing measurement (polar
  needs the disc; the flatbg passthrough precedent does not extend here).
  Rows = radius from the center outward (row 0 = innermost), columns = angle —
  pin this ordering in a test. Registry constants: 512 angles, 512 radii.
  Output uint8 512×512. Bilinear sampling via `scipy.ndimage.map_coordinates`
  (pure function of pixels, no RNG).

Tests: extend `tests/test_prep_variants.py` — channels returns the 3-channel
contract with the grayscale channel equal to the resized input gray and the
CLAHE channel equal to the ticket-01 CLAHE of the same input; polar returns a
512×512 array whose sampling is radius→row ordered from the center (synthetic
disc with a distinctive ring at a known radius appears at the corresponding
row) and replaces the crop+resize pair (a row whose crop rect would cut the
disc still unwraps the full disc); loud error on missing bbox/crop. Full
suite green on CPU:
`/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`.

Context: spec `.scratch/prep-grid/spec.md` (Implementation Decisions
"channels"/"polar512", Further Notes "Polar and the twins' geometry" and "The
channels arm widens a contract", Testing Decisions); map
`/tmp/kilo/prep-grid-notes/codebase-map.md` §1, §5; pitfalls
`/tmp/kilo/prep-grid-notes/pitfalls.md` §3, §4.

**Blocked by:** 01.

**Status:** resolved

- [x] channels variant: (gray, CLAHE, |Sobel|) stack, per-channel resize, contract widening
- [x] polar512 variant: 512×512 unwrap replacing crop+resize, radius→row ordering
- [x] Loud failure on missing measurements for polar
- [x] Registry constants pinned for the Sobel convention and polar grid
- [x] Tests + full suite green on CPU

## Answer

`preprocessing.py` gained the `channels` variant — (grayscale, CLAHE, |Sobel|)
stack built at native crop resolution, then per-channel bilinear resize to the
square, with `sobel_scale = 0.25` as the named registry constant so a
full-scale step edge maps to exactly 255 (clip-then-truncate) — and the
`polar512` variant — `scipy.ndimage.map_coordinates(order=1)` unwrap of the
decoded full frame, row 0 = the measured piece center, rows = radius
`crop_w/2 · i/511` outward, columns = angle; it replaces the crop+resize pair
entirely and ignores `resize`. Missing bbox or missing crop raise loud
`ValueError`s naming the missing measurement. Merged as `48bbfdb` into
`prep-grid` (commits `aa8bb2d` + `2ad4dc7` on `pg/02-channels-polar`); suite
322 passed, 2 failed — the two known pre-existing night-plan baseline failures.
Two deviations worth remembering: (a) polar samples past the frame bounds clamp
to the frame edge (`map_coordinates` `mode="nearest"`, documented in the
registry — the spec left sampling-past-bounds unpinned and "never black"
applies to warps, not coordinate sampling); (b) the synthetic-disc ring-band
assertions carry a ±1 LSB tolerance under the study's clip-then-truncate
convention. Consumers still replicate gray — the expand-to-3 tails are ticket
04's.

## Comments

- Code review (2026-11-30, integration branch) recorded two spec tensions for the record, no code change: (1) spec story 8 says '512×512 θ×r map' (angles × radii) while the Testing Decision says 'sampling is radius→row ordered from the center' — the spec self-contradicts; the implementation follows the Testing Decision (rows = radius from the center, columns = angle), pinned by tests. (2) The Sobel scale (sobel_scale 0.25) and polar's out-of-frame clamp (mode='nearest') live as registry constants per story 30 ('enumerable by tests') rather than in the spec text — spec story 20's 'written down in one place (this spec)' is satisfied by the registry being that one place for implementation constants.
