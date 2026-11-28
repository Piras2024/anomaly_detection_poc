# 02: gray-split row selection — pure function on the gray bucket

**What to build:** one pure row-selection function in `intake.py` (beside
`split_rows`) for the gray-zone tag split: gray-bucket rows in →
`(train_additions, holdout, excluded)` partition, deterministic from the
manifest rows, no seed, no randomness. Spec:
`.scratch/bank-augmentation/spec.md` (Implementation Decisions → "Gray-zone tag
split"). Codebase map: `/tmp/kilo/bank-aug-notes/codebase-map.md` §7.

- Rows are classified by their **filename verdict suffixes re-parsed from the
  filename stem** (`rel_path`), mirroring `prepare_dataset.parse_rows`
  (prepare_dataset.py:92-103). Do NOT use `manifest.all_tags`:
  `canon_tag` collapses buono/buona AND dubbia into "dubbio"
  (prepare_dataset.py:53-63), so the canonical tags cannot distinguish
  acceptable from doubtful.
- buono/buona/accettabile → train additions; dubbio/dubbia/sporco and rows
  without any verdict token → holdout; ammaccatura rows (identifiable via
  `defect == "ammaccatura"` and/or the `defect_tagged_in_good` qa flag, set at
  prepare_dataset.py:105-108) → join NEITHER side — returned as the excluded
  partition for the data-QA finding (count and identities must be reportable).
- The function is pure: no dataset tree, no I/O, takes the gray rows frame
  (as produced by `intake.split_rows`'s "gray" bucket) and returns frames/copies
  in the same style as `split_rows` does.
- The runner wiring, recipe key and scoring of the holdout are separate tickets
  — this ticket is the eligibility logic only, testable without the dataset
  tree.

Tests: synthetic borderline rows covering every verdict class (buono, buona,
accettabile, dubbio, dubbia, sporco), the untagged case and the ammaccatura
exclusion; the expected (train, holdout, excluded) partition asserted as data;
determinism (same rows → identical partition). Prior art:
`tests/test_intake_val_scrap.py` + `tests/test_manifest_intake.py` (synthetic
manifest fixtures, mini_pytest fallback import). Runner:
`/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`.

**Blocked by:** None (can start immediately).

**Status:** resolved

- [x] Pure function in `intake.py`; deterministic partition, no seed
- [x] Verdict suffixes re-parsed from filenames (not `all_tags`)
- [x] ammaccatura rows on neither side; identities reportable for the QA finding
- [x] CPU-only test suite passes (new suite in the intake prior-art style, plus
      the full existing suite)

## Answer

`intake.split_gray_by_tag(gray) -> (train_additions, holdout, excluded)` beside
`split_rows` — pure, deterministic, no seed; gray bucket in, three disjoint
manifest-order copies out. Verdict suffixes are re-parsed from the filename
stem via a read-side copy of the write-side verdict grammar
(`FNAME_RE`/`REAL_DEFECTS`/`canon_tag`, following the `restore_manifest.py`
duplication precedent; the canonicalization nuance is pinned by tests —
buono/buona rows wearing `all_tags="dubbio"` land in train). Acceptable =
buon*/accettabile; dubb*/sporco + untagged → holdout; real-defect rows
(ammaccatura via filename token, `defect` column or `defect_tagged_in_good` qa
flag) → excluded with `defect`/`qa_flags` travelling for the QA finding. The
exclusion generalizes slightly beyond the ticket's literal wording (any
real-defect signal excludes, not only ammaccatura) — identical on the real
data and it enforces story 19. Tests: `tests/test_intake_gray_split.py` (5).
Commits `f4c8e78`, `063409e` on `ba/02-gray-split`; merged as `4374a62`;
suite 270 passed at the branch tip.
