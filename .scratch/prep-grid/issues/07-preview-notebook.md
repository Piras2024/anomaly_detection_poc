# 07: preview notebook — variants on good/gray-zone/scrap samples

**What to build:** one notebook (e.g. `prep_preview.ipynb`) applying every
variant through the same seam as the banks (spec Implementation Decision
"Preview notebook", stories 24-27):

- **Zero duplicated prep logic**: import `preprocessing` and use
  `load_frame(..., prep_variant=...)` + the registry; nothing re-implements a
  variant. Follow the study notebook style (title + module-role table, "##
  Knobs — the things we turn" constants cell, numbered `## N. Section`
  markdown headers — see `run_experiments.ipynb` source lines 7-114 for the
  pattern).
- **Sampling**: per condition (forate, non_forate), 4 good, 4 gray-zone and 4
  scrap images from the manifest at fixed seed 42 — bucket membership via
  `intake.split_rows`, picks via `pandas ... sample(n=..., random_state=42)`
  (precedent `plots.py:39-60`). Read the manifest with the
  `intake.load_manifest` ritual. Worktree note: `dataset/` and `poc_output/`
  are git-ignored — symlink them from the main checkout into your worktree so
  the notebook executes (`ln -s /home/matteopiras/anomaly_detection_poc/dataset dataset`
  and likewise for `poc_output`).
- **Prep shown**: the full prep-time rule including the twin's input resize —
  forate at 768, non_forate at 1024, polar at its native 512×512 — for every
  variant plus the none anchor (`prep_variant="none"`).
- **Layout**: per condition, variant rows × example columns; the channels arm
  rendered as a composite (its three channels shown so the stack is readable),
  the rest grayscale; axes/labels minimal but the variant + bucket visible.
- Executed end to end on CPU before reporting (the dataset tree is available
  through the symlinks); clear outputs before commit but keep the executed
  notebook in the worktree for verification. Commit the notebook with outputs
  cleared. No fit, no bank, no GPU — display only.

Context: spec `.scratch/prep-grid/spec.md` (Solution "preview notebook",
Implementation Decision "Preview notebook", stories 24-27); map
`/tmp/kilo/prep-grid-notes/codebase-map.md` §7; pitfalls
`/tmp/kilo/prep-grid-notes/pitfalls.md` §8, §9.

**Blocked by:** 02.

**Status:** claimed

- [ ] Notebook imports seam + registry, zero duplicated prep logic
- [ ] 4×3 samples per condition at seed 42, twin input sizes, polar at 512
- [ ] Variant rows × example columns, channels composite
- [ ] Executed on CPU; committed with outputs cleared
