# 01: prep seam — variant registry, `prep_variant` knob, none identity, flatfield/clahe/flatbg/lanczos

**What to build:** in `preprocessing.py`, beside `load_frame`:

- A module-level **variant registry**: one ordered table of allowed prep-variant
  names mapping each name to its named parameter constants (spec story 30). It
  starts with `"none"`, `"flatfield"`, `"clahe"`, `"flatbg"`, `"lanczos"`
  (`"channels"`, `"polar512"` land in ticket 02 — design the table so the
  check/dispatch read it, nothing hardcodes a name list).
- `load_frame(path, row, *, rotation=False, crop=True, resize=None,
  prep_variant="none")` — the seam widens by one keyword (spec Implementation
  Decision "One widened seam"). Composition order is fixed:
  decode → rotation → crop → **variant** → square resize. The variant operates
  on the prepared grayscale crop at native resolution, before the resize, as a
  pure stateless pixel-to-pixel function; exceptions below.
- **"none" is bit-identical to today's path**: the zero-copy
  `np.asarray(img)` uint8 return, the exact PIL bilinear resize call, no
  float round-trips, no copies. This identity is the invariant every other
  test leans on — see pitfalls §1.
- **flatfield**: high-pass illumination correction — subtract
  `scipy.ndimage.gaussian_filter` of the crop at σ = 60 px, restore the crop's
  own mean, clip to the 8-bit range. Float64 compute, then the study's
  clip-then-truncate uint8 convention (pitfalls §2).
- **clahe**: contrast-limited adaptive histogram equalization, clip limit 2.0,
  tile grid 8×8, on the 8-bit crop. Hand-rolled numpy/scipy — **no OpenCV, no
  scikit-image** (neither is installed; scikit-image would be a new
  dependency, use it only if hand-rolling truly proves burdensome and say so).
  Bilinear interpolation between tile CDFs; deterministic.
- **flatbg**: pixels outside the measured piece disc set to the image's own
  background median via the shared `framing.background_median_fill`
  convention, never black. Disc center = `(bbox_x + bbox_d/2, bbox_y +
  bbox_d/2)` full-frame, radius `bbox_d/2`, translated by the crop origin into
  crop coordinates (precedent `pixel_baseline._piece_center`,
  `pixel_baseline.py:47-60`). Rows without a measured bbox (NaN `bbox_d`) pass
  through unchanged. Beware: the variant must not assume the crop happened
  (NaN-crop sentinel / crop=False still exist) — pitfalls §3.
- **lanczos**: replaces the resampler of the *same* square resize call with
  `Image.LANCZOS` — not a pre-resize followed by bilinear (pitfalls §1).
- Unknown variant name → loud `ValueError` listing the allowed names from the
  registry, in the style of the `VIEW_POLICIES` rejection
  (`preprocessing.py:87-89`).
- Registry + variants import-safe: no work at import, no env mutation
  (pitfalls §7). `augment_view` stays 2-D-only and untouched.

Tests: new `tests/test_prep_variants.py` in the style of
`tests/test_preprocessing.py` (CPU-only, synthetic gray PNGs in temp dirs,
dual row styles, decode oracles, `raises(..., match=...)`). Spec Testing
Decisions cases: unknown name rejected loudly listing allowed values; default
variant bit-identical to the no-variant call (`np.array_equal` against the
decode oracle for both row styles and a resize call); flatfield flattens a
synthetic smooth gradient to near-constant keeping shape/dtype; clahe keeps
shape/dtype and expands local contrast; flatbg sets outside-disc pixels to the
background median on a synthetic disc and never to black (and passes NaN-bbox
rows through); lanczos differs from bilinear on a synthetic high-frequency
pattern and keeps shape. Full suite must pass:
`/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`.

Context: spec `.scratch/prep-grid/spec.md` (Implementation Decisions,
Testing Decisions); codebase map `/tmp/kilo/prep-grid-notes/codebase-map.md`
§1, §5; pitfalls `/tmp/kilo/prep-grid-notes/pitfalls.md` §1, §2, §3, §7, §8.

**Blocked by:** None.

**Status:** resolved

- [x] Registry table of names + parameter constants beside `load_frame`
- [x] `prep_variant` keyword with none-path bit-for-bit identity
- [x] flatfield / clahe / flatbg / lanczos as pure stateless steps in the seam
- [x] Unknown name fails loudly listing allowed values
- [x] `tests/test_prep_variants.py` + full suite green on CPU

## Answer

`preprocessing.py` gained the `PREP_VARIANTS` registry (ordered name →
parameter-constant dict: flatfield `sigma: 60.0`, clahe `clip_limit: 2.0,
tile_grid: (8, 8)`, flatbg/lanczos/none empty) and a `_PREP_STEPS` dispatch the
registry drives; `load_frame` widened by one `prep_variant="none"` keyword with
the fixed composition decode → rotation → crop → variant → square resize, the
none path staying byte-identical to the old code. The four variants are pure
stateless steps at native crop resolution; unknown names raise a loud
`ValueError` listing `list(PREP_VARIANTS)`. Commit `5ef9dc7` on
`pg/01-seam-variants`, merged as `a666647` into `prep-grid`; suite at the merge
310 passed / 2 failed — the 2 known pre-existing night-plan failures
(test_night_block_filter g-block-last, test_night_merged_sweep frozen-plan),
unrelated. Deviations to remember: (a) CLAHE's clip_limit 2.0 follows the
OpenCV convention (2× mean tile bin height), hand-rolled on numpy, no
scikit-image; (b) test thresholds were calibrated empirically (flatfield
89-LSB gradient → 14 ptp; CLAHE tested on a mid-band texture since a two-level
synthetic is provably CLAHE-identity); (c) ticket 02 must extend both
`PREP_VARIANTS` and `_PREP_STEPS` and update the registry test's pinned name
tuple.
