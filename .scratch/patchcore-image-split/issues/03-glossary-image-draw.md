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

**Status:** ready-for-agent

- [ ] New glossary entry for the per-image draw, on its own terms
- [ ] Resplit entry verified tray-scoped, unchanged in meaning
