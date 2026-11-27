# 06: regional notebook — two rings, three scores, one design knob

**Status:** ready-for-agent

**What to build:** the regional-notebook change of the spec (`.scratch/anelli-regions-night-config/spec.md`, §Implementation Decisions "Notebook scored set", "Notebook QC and check", "Method configuration (notebook)", "Rerun protocol") in `patchcore_regionale.ipynb`. Notebook prose is Italian (house style). Keep `scoring.score_rows`, `evaluation`, `plots.score_distributions`, `runner` untouched (module surface already covers everything).

**Map of the current notebook** (cell indexes): 1 imports · 3 knobs · 5 framing/bank/load · 7 REGIONS/map_masks/aggregate/argmax_location · 8 MASK_COLORS/show_masks (mask check) · 9 scoring loop + records · 10 QC "odd" cell · 12 res_for + max consistency check · 14 argmax crosstab · 16 VARIANTS table (quantile + rank rules, per-family AUROC) · 17 FPR sweep · 19/20 distribution plots · 22/23 confound (tray/session) on CONFOUND_VARIANT · 26 overlay on OVERLAY_VARIANT (hand-composed `variant_mask`).

1. **One design knob** (cell 3). Replace `BANK_CFG`/`CFG`/`HOLE_DILATION` with:
   ```python
   DESIGNS = {
       "c6":      dict(cfg={"input_size": 768,  "layers": ("layer1", "layer2"), "crop": True, "rotation": False, "tiling": False}, coreset_size=4096, bank="bank_forate_c6_07edc3f3.pt"),
       "c4g1696": dict(cfg={"input_size": 1696, "layers": ("layer2", "layer3"), "crop": True, "rotation": False, "tiling": False}, coreset_size=8192, bank="bank_forate_c4g1696_82e998bd.pt"),
   }
   DESIGN_CFG = "c6"   # | "c4g1696"
   POC = PocConfig(crop_margin_px=120, coreset_mode="sequential", coreset_size=DESIGNS[DESIGN_CFG]["coreset_size"])
   CFG = DESIGNS[DESIGN_CFG]["cfg"]
   TOPK_MAP = int(round(16 * (CFG["input_size"] / 448) ** 2))   # 229 @ 1696, 47 @ 768
   MASK_KW = dict(r_in=0.85, r_out=1.06, h_in=0.21, h_out=0.27, hole_gray_max=80, sat_margin_px=16)  # = pixel_baseline canonical defaults, named so the check shows what is scored
   ```
   `coreset_epochs=5` and `score_sigma=4.0` are `PocConfig` defaults = night values (say so in a comment). The bank file is **pinned by name** — the newest-mtime glob would pick the wrong night banks (`bank_forate_c6_f408b3d4.pt`, `bank_forate_c4g1696_c35d7d02.pt` are newer but not the night winners). Cell 5: load the pinned file, keep the existing recipe-vs-config assert (`expect` dict) as the guard; the reference-run lookup keeps globbing `*_{CONDITION}_{DESIGN name}` (finds the night runs). No refit anywhere: rescore only. The retired `c4notiles` entry leaves the notebook.
2. **Scored set** (cells 7, 16). `REGIONS`/scores reduced to exactly three columns: `max` (raw smoothed-map max), `masked_topk` (mean of the top-`k` smoothed values inside the valid mask; valid = the `anelli` composition via `pixel_baseline.region_variant_mask(m, "anelli")` — the notebook never hand-composes), `region_anelli` (smoothed-map max inside the `anelli` mask; empty-mask fallbacks as today: whole-map max / map min, counted). `VARIANTS = ["max", "masked_topk", "region_anelli"]`; `masked_max` and the per-region columns disappear; the FPR sweep (cell 17) moves to the headline `region_anelli`; `OVERLAY_VARIANT = CONFOUND_VARIANT = "region_anelli"` (headline; intro table, distributions and overlays all point at it).
3. **QC and check** (cells 3, 7, 8, 9, 10). QC keeps only `valid_empty` and `square_crop` + their one-line printout: `n_holes` disappears from the mask dict (`map_masks`), the records, the printouts, the mask-check titles; `EXPECTED_HOLES` knob goes; the "odd" selection filters on `valid_empty` only. `MASK_COLORS`/`show_masks`/legend/suptitle show exactly the three masks in play (`anello_esterno`, `anello_interno`, `satellite`) with updated Italian color words. The mask keyword set is the `MASK_KW` above (gains `h_in`/`h_out`, loses the dilation knob).
4. **Taxonomy** (cells 7, 14). `LOCATIONS = ("satellite", "anello_esterno", "anello_interno", "fuori")` — `argmax_location` checks satellite first, then the two rings, else `fuori`; the crosstab reindexes on it.
5. **Overlay/variant plumbing** (cell 26). `variant_mask(m, v)`: `"max"` → ones; `"masked_topk"`/`"region_anelli"` → `region_variant_mask(m, "anelli")`; no hand-composed unions.
6. **Intro/section markdown** updated to the new language (two geometric rings about the piece center, the night's two designs rescore-only, `region_anelli` headline, the comparability warning that `masked_topk` changed its valid mask while raw `max` stays comparable — spec §Further Notes). Title (cell 0) no longer says "bank 1696" only.
7. **Execution verification** (spec §Testing Decisions): verify by execution, not unit tests — one top-to-bottom run per `DESIGN_CFG` value on this machine if a GPU is present (`nvidia-smi`; the user's sessions report `cuda`), e.g. `jupyter nbconvert --to notebook --execute --stdout … > /tmp/kilo/…` per design (write nothing into the repo or `poc_output/`). Expected: minutes per config (val+test+gray rescore); the c6 `max` column must reproduce the reference run's AUROC/threshold consistency check; the mask-check figure is the calibration gate (inner band hugging the hole rim). If execution is impossible in the sandbox, say so in your Answer — the reruns then happen in the user's session. Either way, **committed notebook outputs are not produced**: leave the file's stored outputs as they are (historical) or clear them, never paste fresh run outputs into the committed notebook.

**Blocked by:** 01, 02, 03 (all three module seams).

**Worktree/branch protocol:** see ticket `01-region-set.md` — branch `an/06-regionale-notebook` off `anelli-regions-night-config` in worktree `.worktrees/an-06`; full suite green via `/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`; merge the integration tip into your branch before reporting.
