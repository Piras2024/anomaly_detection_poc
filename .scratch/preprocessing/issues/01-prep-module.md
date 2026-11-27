# 01: preprocessing module — load_frame owns the prep-time rule (+ suite)

**What to build:** one new module owning the prep-time rule for pixels, with ONE public
function: `load_frame(path, row, *, rotation=False, crop=True, resize=None) → grayscale
numpy array`. A researcher frames any image the same way everywhere: decode to gray,
canonical rotation to the bolt-hole orientation, registered crop, optional square resize —
one call, visible in one line. Composition, not absorption: the function calls into the
framing module for the canonical-rotation warp (`framing.load_aligned`, which owns the
angle-0 fallback for unregistered rows and fills warped-out regions with the image's own
background median, never black), the crop accessor (`framing.crop_of`, which owns the NaN
sentinel: a row without crop columns means no crop) and the frame dimensions. The seam
ends at the grayscale array plus optional square bilinear resize; normalization and tensor
construction stay with the consumers. `crop=False` skips cropping entirely;
`rotation=False` is a passthrough decode — no consumer warps unless it asks. The module
adds no warp version of its own (no free parameters beyond its arguments), so the framing
pipeline version keeps covering measurement + warp as one unit. Naming split, recorded in
the module docstring: the module is named after the CV-standard term (preprocessing); the
domain concept remains the prep-time rule as defined in GLOSSARY.md — prose and specs keep
saying prep-time rule.

Tests (the suite from the spec's Testing Decisions, black-box through the module's
function only): tiny synthetic gray PNGs written to a temporary directory; CPU, no GPU, no
dataset tree, no real frames, no inspection of internals. Cases: rotation warp about the
measured piece center moves pixels as geometry predicts (engineer an asymmetric fixture
and assert the destination from rotation geometry, not by eyeballing); crop honors the
row's rectangle and clamps at frame bounds; a NaN crop means no crop; resize yields the
exact square; rotation-off is a passthrough decode (exact equality with the decoded
array); the fill of warped-out regions comes from the image's own background (never
black). `row` is a manifest row (pandas Series or itertuples row) carrying the framing
columns — both attribute styles must work.

**Blocked by:** None (can start immediately).

**Status:** resolved

- [x] `preprocessing.py` new module: public `load_frame(path, row, *, rotation=False,
      crop=True, resize=None)`; module docstring owns the prep-time-rule statement and
      records the naming split (module name vs GLOSSARY concept)
- [x] Semantics: decode → gray; rotation=True → framing.load_aligned (angle-0/NaN
      fallback passthrough, background-median fill); crop=True → row's rect via
      framing.crop_of (NaN sentinel → no crop), clamped to frame bounds; resize=int →
      exact square, bilinear; crop=False → no crop; returns numpy grayscale array
- [x] Warp stays in framing (no PIPELINE_VERSION or version logic added here); no
      normalization or tensor construction in the module
- [x] tests/test_preprocessing.py: all six spec cases, black-box, synthetic PNGs in a
      temp dir, CPU
- [x] Full suite green via the direct command (see Comments)

## Comments

- Context: spec `.scratch/preprocessing/spec.md`; glossary `GLOSSARY.md` (prep-time rule,
  bank recipe). Current code: `framing.py` (crop_of, load_aligned, FRAME_W/FRAME_H —
  compose these, do not absorb them), consumers today: `patchcore.py`
  (PocImageDataset.__getitem__), `tiling.py` (load_gray), `pixel_baseline.py`
  (median_template), both notebooks (load_crop helpers) — those adapters migrate in
  tickets 02–04, do NOT touch them here.
- Prior art for test style: `tests/test_scoring_seam.py` + `tests/seam_testkit.py`
  (write_lr_png), `tests/test_bank_recipe.py` (mini_pytest import shim pattern).
- Runtime: conda env `anomaly-poc`; suite runs via
  `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`
  (`just` crashes in this sandbox — DBus transient-scope; pytest is not pip-installable).
  Tests are written in canonical pytest style and collected by tests/mini_pytest.py.
- Resolved (implementer, ticket 01): new `preprocessing.py` owning the prep-time rule
  behind one public function `load_frame(path, row, *, rotation=False, crop=True,
  resize=None) -> grayscale numpy array`, composing `framing.load_aligned` (canonical
  warp, angle-0 fallback, background-median fill), `framing.crop_of` (NaN sentinel → no
  crop) and `framing.FRAME_W/FRAME_H` (crop clamp); bilinear exact-square resize; no
  version logic, no normalization/tensor code, import-safe. Tests
  `tests/test_preprocessing.py`: all six spec cases black-box on synthetic gray PNGs in a
  temp dir, CPU, both row styles (pandas Series + itertuples). Suite: 42 passed / 0
  failed, re-run green after the integration merge. Red-first held for
  passthrough/crop/resize; sentinel and fill cases proven discriminating by mutation
  checks.
