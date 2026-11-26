# 01: Scoring seam module (score_rows, both paths, unified warmup + latency, seam tests)

**What to build:** A new scoring module that owns scoring images against a memory bank,
with ONE public function: `score_rows(rows, root, extractor, bank, cfg, poc) -> records`.
`rows` is one bucket's manifest rows (pandas DataFrame); `cfg` is the design entry as it
exists (tiling flag, tile_size/tile_stride or input_size, rotation, crop); `poc` supplies
tile top-k, tile pad and score sigma (a PocConfig — duck-typed: only those three fields
are read). Six parameters, no presets. Dispatch on `cfg["tiling"]`: the global path
(dataset → loader → batched forward → k-NN → upsample → smooth → max) and the tiled path
(tiles → batches → forward → k-NN → upsample → smooth → canvas max → top-k) become
internal; the tiled per-image function moves into this module and loses public status
(tiling.py keeps only the tile geometry/prep helpers: tile_positions, load_gray,
make_tile_tensor, tile_keeps).

Records are plain dicts in the exact shape the runner consumes today — keys exactly
{"row", "score", "cmap", "latency_ms"}: the manifest row, the image score (float), the
full anomaly map (global: the smoothed map at (input_size, input_size); tiled: the
native-resolution canvas at the loaded image's (H, W)), and the latency in ms. The map is
ALWAYS present; the caller decides keep or discard (scores.csv stores the max; the maps
sample stays the runner's, ticket 02).

Warmup rule unified: the FIRST scored image of every `score_rows` call (one bucket = one
call) is warmup (NaN latency), in both modes; the old global per-batch amortized timing
disappears. Latency measures model forward + k-NN scoring + map aggregation only, per
image — decode, rotation warp, crop, resize and tensor prep are excluded (the prep-time
rule exemption). A batched forward is attributed evenly across its images (forward time /
batch size) plus each image's own k-NN + map-aggregation time. Same cfg + same bank
produce the same scores as today: this ticket changes only where the numbers come from
and which records carry NaN latency.

The runner keeps working this ticket with exactly ONE changed line: its
`score_image_tiled` import now comes from the scoring module. Nothing else in runner.py
moves (the migration is ticket 02).

Tests: black-box through the seam only — CPU, fake extractor (features may depend on the
input), tiny synthetic memory bank, tiny gray PNGs in a temp dir; no GPU, no dataset
tree, no inspection of internal helpers. Rows need only the columns the seam reads
(rel_path; crop_x/crop_y/crop_w NaN; bbox_x/bbox_y/bbox_d NaN; crop=False,
rotation=False). The suite must cover: record shape (exact keys; cmap shape per mode);
warmup NaN on the first record of EVERY call in both modes and non-NaN (> 0) latency from
the second record on; global map smoothing honoring sigma (a sigma=0 run as the oracle:
`ndimage.gaussian_filter(map_sigma0, s)`); tiled canvas max-aggregation and the image
score being the mean of the top-k tile scores (poc.tile_topk; engineer per-tile map
differences via an input-dependent fake extractor; cover non-overlapping and overlapping
tiles).

**Blocked by:** None (can start immediately).

**Status:** resolved

- [x] scoring.py new module: public `score_rows(rows, root, extractor, bank, cfg, poc)`;
      its module docstring OWNS the latency scope + warmup rule (today the rule lives in
      three docstrings — runner.py, tiling.py and the tiled function's — this becomes the
      one authoritative statement)
- [x] Dispatch on cfg["tiling"]; both paths internal (underscore-private); the tiled
      per-image function moved in from tiling.py and no longer public
- [x] tiling.py keeps tile_positions, load_gray, make_tile_tensor, tile_keeps and drops
      score_image_tiled and its latency-rule docstring text
- [x] runner.py changes exactly one line (the score_image_tiled import); suite stays
      green; `import runner, scoring, tiling` clean
      → NOTE: that one line is `from scoring import _score_image_tiled as
      score_image_tiled` — the function is underscore-private in scoring.py (previous
      checkbox), so the runner's single changed import line aliases the private name for
      the transitional state; the tiling import block simply drops the old name. The
      migration away from the private function is ticket 02.
- [x] Records: exact keys {row, score, cmap, latency_ms}; global cmap at
      (input_size, input_size); tiled cmap at native (H, W); score is a float; the map is
      always present
- [x] Warmup: the first record of every score_rows call is NaN in both modes; per-image
      latency from the second record on; timed region = forward + k-NN + map aggregation
      only
- [x] Seam tests (tests/test_scoring_seam.py): record shape per mode; warmup NaN per call
      in both modes + non-NaN from the second record on; global smoothing honors sigma via
      the sigma=0 oracle; tiled canvas max-aggregation + top-k mean image score; black-box,
      CPU, fake extractor, tiny synthetic bank, no dataset tree
- [x] Full suite green via the direct command (see Comments)

## Comments

- Context: spec `.scratch/scoring-seam/spec.md`; glossary `GLOSSARY.md` (bank recipe,
  prep-time rule). Current code: `runner.py` (global scoring loop ~lines 328–344; tiled
  scoring branch ~lines 293–305), `tiling.py` (score_image_tiled + geometry helpers),
  `patchcore.py` (MemoryBank.score_image, PocImageDataset, DEVICE), `framing.py`
  (crop_of, load_aligned). Prior art for test style: `tests/test_bank_recipe.py`
  (FakeExtractor pattern, mini_pytest import shim).
- Runtime: conda env `anomaly-poc`; suite runs via
  `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`
  (`just` crashes in this sandbox — DBus transient-scope; no network — pytest is not
  pip-installable). Tests are written in canonical pytest style and collected by
  tests/mini_pytest.py.
- Note: score_rows receives rows "with prep decided" (the image-prep module is out of
  scope): the global path's crop/rotation prep goes through the PocImageDataset row
  columns as today; the tiled path applies `crop_of(row)` when cfg["crop"] and the
  rotation warp via `load_gray(align_row=row)` — the same scattered adapters, relocated
  behind the seam.
- Resolved (implementer, ticket 01): new `scoring.py` owning scoring behind one public
  seam, `score_rows(rows, root, extractor, bank, cfg, poc)` → records with keys exactly
  {row, score, cmap, latency_ms} (global cmap at (input_size, input_size), tiled cmap at
  the loaded image's native (H, W), score = max of the returned map). Its module
  docstring is the single authoritative latency scope + warmup rule: forward + k-NN + map
  aggregation only (prep excluded), batched forwards attributed evenly (forward / batch
  size + each image's own k-NN + aggregation), first scored image of EVERY score_rows
  call = NaN in both modes. Dispatch on cfg["tiling"] between `_score_rows_global`
  (dataset → loader → batched forward → k-NN → upsample → smooth → max — the runner's
  loop verbatim, so scores are unchanged) and `_score_rows_tiled` → `_score_image_tiled`
  (moved from tiling.py, now underscore-private; tiling.py keeps only tile_positions,
  load_gray, make_tile_tensor, tile_keeps and dropped the latency-rule docstring text).
  runner.py changed in exactly the one score_image_tiled import line (see NOTE above).
  Tests: `tests/test_scoring_seam.py`, 6 black-box seam tests on CPU (record shape per
  mode; warmup NaN per call in both modes + latency > 0 from the second record on;
  global smoothing via the sigma=0 `ndimage.gaussian_filter` oracle; tiled
  non-overlapping canvas + top-3 mean; overlapping tiles max-aggregation + top-5 mean;
  input-dependent fake extractor, tiny synthetic one-patch bank, tiny gray PNGs in a
  temp dir). Suite:
  `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`
  — baseline 13 passed / 0 failed; red phase verified (6 failed on the NotImplementedError
  stub); after implementation 19 passed / 0 failed; `import runner, scoring, tiling`
  verified clean.
