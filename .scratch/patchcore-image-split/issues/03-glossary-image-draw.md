# 03: glossary — the per-image draw on its own terms

**What to build:** the glossary keeps the two split designs apart. As a
future engineer I can read `GLOSSARY.md` and see that **Resplit** is and
stays tray-scoped ("never a new split design") while the twin experiment's
per-image draw is described as its own split design in a NEW entry
(candidate name per the spec: **Image draw** / per-image resplit) — the
existing entry is NOT widened (spec Further Notes "Glossario", User Story
24).

The new entry describes the delivered design on its own terms: the
randomization unit is the image (i.i.d., trays may straddle train/val —
the leakage is deliberate and is the measured effect), one seeded draw at
`SPLIT_SEED = 42`, sizes pinned to the on-disk split via the derived
val_frac, pure seam `resplit_good_per_image` in `intake.py`, audit CSV
`split_assignments_image_seed42.csv` (deliberately outside the
split-consistency glob). Mirror the existing entry style (definition +
_Avoid_ line). Do not touch the Resplit entry beyond verifying it stayed
tray-scoped.

Context: spec `.scratch/patchcore-image-split/spec.md` (Further Notes
"Glossario"); `GLOSSARY.md` (Resplit entry, entry style); the implemented
seam from ticket 01 and the twin notebook from ticket 02 (merged into the
integration branch).

**Blocked by:** 02.

**Status:** resolved

- [x] New glossary entry for the per-image draw, on its own terms
- [x] Resplit entry verified tray-scoped, unchanged in meaning

## Answer

Landed on `pcis/03-glossary-image-draw` (based on `patchcore-image-split`; merge of the
integration tip before resolution: "Already up to date", no-op as expected).

- `GLOSSARY.md`: new **Image draw** entry (after **Draw**, before **Operating
  threshold**), mirroring the existing entry style (definition paragraph + _Avoid_ line,
  spec cross-reference like the other entries). It describes the delivered design on its
  own terms: one seeded draw at `SPLIT_SEED = 42`, a knob distinct from the global
  `runner.set_seed`; the randomization unit is the image (i.i.d., no tray constraint,
  same-tray images may straddle train and val — the tray-correlation effect is exactly
  what the twin measures); sizes pinned to the on-disk split via the derived val_frac;
  the pure seam `resplit_good_per_image` in `intake.py`; the audit CSV
  `poc_output/split_assignments_image_seed42.csv` deliberately outside the
  `split_assignments_seed*.csv` glob `split_consistency.ipynb` audits. _Avoid_ line:
  "per-image resplit, image resplit, shuffled split" (keeping "resplit" tray-scoped).
- **Resplit** entry: verified unchanged in the diff and still tray-scoped ("never a new
  split design") — touched nothing else in the file.

Commit: `2e7b5cc` "glossary: Image draw entry, per-image split design on its own terms
(ticket 03)".
