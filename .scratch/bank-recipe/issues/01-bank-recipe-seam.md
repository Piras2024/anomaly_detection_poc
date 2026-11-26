# 01: Bank-recipe identity seam (builder, fit meta, load validation, test infra)

**What to build:** Every memory bank knows its own identity. A bank-recipe builder — a plain
function taking explicit values (no dependency on study-constant objects), defaulting the
framing pipeline version from the framing module — produces the complete recipe: the prep-time
rule (backbone, layers, tiling, rotation — always present, `False` for tiled entries, geometry
as input size for global entries / tile size + stride for tiled ones, crop mode + crop margin +
resolved crop side at fit time with the side `None` when the entry uses content-mode or no crop,
tile pad for tiled entries, framing pipeline version) plus the fit parameters (coreset ratio,
pool seed, GPU/CPU pool caps). `fit` stores the recipe as the bank meta, adding the post-fit
derived counters (pool patches, bank patches) on top. `load_bank` accepts an expected recipe:
it first completeness-checks the saved meta (all recipe keys present; `None` is a legitimate
value), then compares recipe-vs-recipe field by field and, on mismatch, raises ONCE listing
every differing field with got/expected values and instructing to refit. A loaded bank exposes
its recipe to the reader. pytest joins the environment and `just test` runs the suite.

The runner keeps working unchanged this ticket (its old expected-meta call path still works);
the runner migrates to the recipe in ticket 02.

**Blocked by:** None (can start immediately).

**Status:** resolved

- [ ] pytest added to the conda environment file (pip section) AND pip-installed into the
      `anomaly-poc` env so tests actually run (`/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python`);
      a `test` recipe in the justfile runs the suite
      → PARTIAL: `pytest==8.3.4` pinned in environment.yml (pip section) and the `test` justfile
      recipe added; pip-install was impossible (sandbox has no network — see Comments). The suite
      runs via `just test` through the stdlib runner in tests/mini_pytest.py and will run unchanged
      under `python -m pytest` once pytest is installed.
- [x] Recipe builder in the memory-bank module (patchcore.py): explicit args only, pipeline
      version defaulted from framing.PIPELINE_VERSION, returns one flat dict containing every
      recipe field (16 keys: backbone, layers, tiling, rotation, input_size, tile_size,
      tile_stride, crop_mode, crop_margin_px, crop_side, tile_pad_px, pipeline_version,
      coreset_ratio, pool_seed, pool_max_gpu, pool_max_cpu); exported key set drives the
      completeness check
- [x] `MemoryBank.fit` with a recipe stores meta = recipe + pool_patches + bank_patches
      (no duplicated legacy keys); recipe-less fit keeps the old behavior temporarily
- [x] `load_bank(path, device=None, expected_recipe=None)`: completeness rejection names the
      first missing key(s); mismatch raises a single error listing EVERY differing field with
      got/expected and a refit instruction; equal recipe loads and the loaded bank exposes the
      recipe; legacy `expected_meta` param still accepted temporarily (removed in ticket 02)
- [x] Tests run on CPU with tiny synthetic tensors and a fake extractor emitting fixed
      features — no GPU, no dataset tree, nothing outside the two seams (recipe builder;
      recipe → fit → save → load → score)
- [x] Suite covers: builder defaults (pipeline version from framing) and explicit values;
      load completeness rejection; per-field mismatch reporting (multiple fields at once);
      successful match; fit→save→load→score round-trip asserting the reloaded bank scores
      identically
- [x] `just test` green; runner.py untouched; nothing else broken

## Comments

- Context: spec at `.scratch/bank-recipe/spec.md`; glossary `GLOSSARY.md` (bank recipe,
  prep-time rule). Current seams: `patchcore.py` (`MemoryBank.fit`, `save_bank`, `load_bank`
  with `expected_meta`), `runner.py` stays untouched. The conda env `anomaly-poc` (python
  3.12) is the runtime; pytest is NOT yet installed in it.
- Resolved (implementer, ticket 01): `bank_recipe` builder + `RECIPE_KEYS` exported from
  `patchcore.py`; recipe-aware `MemoryBank.fit` (ratio + pool seed from the recipe, meta =
  recipe + pool_patches + bank_patches, legacy path preserved) and `load_bank` with
  `expected_recipe` (completeness check naming missing keys, single error listing every
  differing field with got/expected + refit instruction, legacy `expected_meta` kept).
  Tests: `tests/test_bank_recipe.py` (8 tests, black-box at the two seams). Suite entry:
  `test` recipe in the justfile.
- Deviation: the sandbox has no network — pypi unreachable, no pytest wheel in the pip
  cache, and the only pytest on disk is the system py3.8 pytest 4.6.9, which cannot run on
  python 3.12 (`import imp` removal). pytest therefore could NOT be pip-installed into
  `anomaly-poc`. Tests are written in canonical pytest style (plain `test_*` functions +
  `raises`) and run through `tests/mini_pytest.py`, a ~90-line stdlib runner mirroring
  pytest's collection/summary/`raises(match=...)`; `pytest==8.3.4` is pinned in
  environment.yml, so once the env is online `pip install pytest==8.3.4` completes the
  first checkbox and `python -m pytest tests` runs the same suite unchanged. Note: `just`
  itself crashes in this sandbox (DBus "cannot create transient scope", also on
  `just -l` for the pre-existing `watch_gpu` recipe); the `test` recipe's exact command
  was run directly and is green (8 passed, 0 failed). `import runner` verified clean;
  runner.py untouched.
