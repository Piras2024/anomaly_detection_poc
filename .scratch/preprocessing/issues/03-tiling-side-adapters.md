# 03: Tiling-side adapters — scoring seam, runner tile fit and pixel baseline call the seam; load_gray deleted

**What to build:** the tiling module's gray loader is deleted and every caller calls the
prep seam directly. The tiled scorer loads each frame through `load_frame(path, row,
rotation=…, crop=…)` with the design's flags passed straight through — tile positions,
tile-keep geometry (crop-origin offsets), canvas stitching, tile tensor construction and
the latency rule are untouched. The runner's tiled bank-fit loop loads through the seam
(rotation stays off: tiling entries never rotate). The pixel baseline's median template
loads its sampled crops through the seam (rotation flag straight through; rows without a
registered rect contribute their full frame, exactly as the NaN sentinel dictates) — so
the baseline and the tile pipeline provably share the same decode/rotate/crop path. The
runner's defensive crop-fallback re-application stays in the runner: rows arrive at the
seam with prep columns already resolved. Scores and templates are identical for existing
configs — only the ownership moved. The tiling module keeps the tile geometry/tensor
helpers and drops the loader plus its now-dead decode/warp imports.

**Blocked by:** 01 (preprocessing module).

**Status:** resolved

- [x] `scoring.py` tiled path: frame loading via `load_frame`; crop/rotation flags from
      cfg as today; tile geometry, offsets, canvas, top-k, latency attribution unchanged
- [x] `runner.py` tiled bank-fit loop: frame loading via `load_frame` (rotation off);
      the defensive crop-fallback block stays; nothing else moves
- [x] `pixel_baseline.py` median_template: frame loading via `load_frame` (rotation flag
      straight through); region/project logic untouched
- [x] `tiling.py`: load_gray deleted; dead imports removed; module docstring no longer
      claims prep ownership
- [x] Existing suites stay green unchanged (scoring-seam, median-template, runner
      artifacts) via the direct command (see Comments)

## Comments

- Context: spec `.scratch/preprocessing/spec.md` (Implementation Decisions: all four
  adapters collapse, no compatibility shims); ticket 01 for the seam's semantics;
  `scoring.py` (_score_rows_tiled, _score_image_tiled), `runner.py` (tiled fit branch),
  `pixel_baseline.py` (median_template), `tiling.py` (load_gray).
- The pixel-baseline module and notebooks live on the `pixel-baseline` integration branch
  — this spec's integration branch is based on it, so all callers are in-tree.
- Runtime: conda env `anomaly-poc`; suite via
  `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`.

- Resolved (implementer, ticket 03): every load_gray caller switched to `preprocessing.load_frame` — scoring.py's tiled path (flags straight through, row always travels; tile-keep offsets re-derived as `rect = crop_of(row) if crop else None`, equivalent pairing), runner.py's tiled bank-fit loop (rotation off, defensive crop-fallback block untouched), pixel_baseline.py's median_template (rotation flag straight through, NaN sentinel → full frame inside the seam). tiling.py: load_gray deleted with its dead PIL/load_aligned imports; docstring claims only tile geometry/tensor helpers. New tests/test_tiled_crop_prep.py: 2 characterization tests for the previously uncovered tiled crop=True path (registered rect + crop-origin bbox translation), pinned green on pre-migration code first. Suite: 47 passed / 0 failed post-merge, existing test files unchanged. Note: flags-straight-through means a hypothetical tiled cfg with rotation=True now warps unresolved-crop rows too — unreachable, validate_design rejects rotation on tiling entries.
