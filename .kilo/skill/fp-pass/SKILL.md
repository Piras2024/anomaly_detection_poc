---
name: fp-pass
description: Demote §7-ranked false positives (cell 20) or false negatives (cell 21) from a PatchCore notebook's overlay pass into borderline (or qa_excluded for geometry-broken rings): read the printed FP/FN name list, verify in the manifest, re-key manifest/framing in place, move the files, re-pin RESPLIT_GOOD_COUNTS and the test replicas, run the suite. Use when asked to "move false positives/negatives", "demote to borderline", "FP/FN pass", or to move specific §7-ranked FPs/FNs to another folder.
---

# FP pass: demote §7 false positives / false negatives

One ritual, in order. Every pass reads its input off a **saved, executed notebook's
§7 overlays** — cell 20 lists the FPs (descending score), cell 21 the FNs
(ascending score: top row = closest to threshold); the print line names the bank,
variant, soglia and counts; never assume the variant, the best-masked selection
flips between runs (`masked_toppct` ↔ `masked_max`).

"First / second / third FP or FN" = the figure's top-row-first order, i.e. the
printed `FP #1, FP #2, …` / `FN #1, FN #2, …` list order.

## 1. Collect the FP/FN list

Read the cells' stream output: the count line ("N falsi positivi su M good di
validazione" / "N falsi negativi su M scrap") followed by the printed list
`FP #i | <score> | <full rel_path>` (cell 20) or `FN #i | …` (cell 21) — full
rel_paths, no OCR, no truncation.

Notebooks printed before the name list existed (sources edited 2026-12-01) have
no list: extract cell 20/21's `image/png` output (base64 → PIL), crop the left
quarter of each row band, read the titles, and prefix-match — the filename in
the title is truncated to **60 chars**.

Completion criterion: the print-line count matches the number of listed rows.

## 2. Resolve to exact rel_paths

The printed list already carries the full rel_path. Verify every hit against
in-POC rows in `poc_output/manifest.csv` (FPs: `condition=<cond>, subset=good,
in_poc=true`; FNs: `subset=scrap`): rel_path matches the manifest row, drawn-split
membership in the notebook's own `poc_output/split_assignments_image_seed<SEED>.csv`
(SPLIT_SEED is in cell 5's output — `fp_pick` is drawn-val only; scrap FNs stay
`test`), file exists, not already borderline.

Only for legacy notebooks without the printed list (title truncated to 60 chars):
prefix-match the basename and disambiguate same-prefix siblings (same tray+Pos,
different timestamp) by drawn-split membership, falling back to re-scoring the
candidates against the bank if the split does not separate them.

Completion criterion: every FP maps to exactly one verified rel_path. A mismatch
against the print-line count is a stop-and-reread, not a guess.

## 3. Back up

`cp` both files with the pass suffix `bak_YYYYMMDD<letter>_fp_<slug>` (next free
letter of today's sequence):

- `poc_output/manifest.csv`
- `poc_output/framing.csv`

## 4. Re-key and move

Rewrite both CSVs with the `csv` module (text-level: untouched lines must stay
byte-identical; never round-trip through pandas). Re-key by basename match.

Borderline demotion — per row, exactly three field changes:

| file | field | change |
|---|---|---|
| manifest | `rel_path` | → `dataset/<condition>/borderline/<name>` |
| manifest | `subset` | `good` → `borderline` |
| manifest | `split` | → `gray` |
| framing | `rel_path` | → `dataset/<condition>/borderline/<name>` |

Everything else passes through untouched. Then `mv` the files into
`dataset/<condition>/borderline/`.

Geometry-broken ring (out of position, mask off the part) — the qa-excluded
variant, following the `dataset/qa_excluded/<flag>/<condition>/` tree:

| file | field | change |
|---|---|---|
| manifest | `rel_path` | → `dataset/qa_excluded/out_of_position/<condition>/<name>` |
| manifest | `qa_flags` | → `out_of_position` |
| manifest | `in_poc` | → `False` |
| manifest | `split` | → `excluded` (`subset` stays `good`) |
| framing | `rel_path` | → same as manifest |

Completion criterion: all requested rows re-keyed (assert the per-file count) and
all files moved.

## 5. Verify

Against the real manifest+framing+disk:

- every manifest `rel_path` resolves on disk; no duplicate `rel_path`
- row count unchanged (2005)
- framing keys == in-POC manifest keys (excluded rows have no framing row —
  `framing.ensure` regenerates the cache from in-POC rows on every notebook run,
  so an excluded image dropping its framing row is expected, not data loss)
- bucket counts: good in-POC per condition, gray, excluded

Completion criterion: all checks printed and green.

## 6. Re-pin

- `seqpatchcore/intake.py`: `RESPLIT_GOOD_COUNTS` + one dated pass comment in the
  existing chain (what was read off which notebook, soglia, how many demoted,
  on-disk train/val profile, count delta, verification). Count math: borderline
  demotion −1 good; qa_excluded −1 good **and** −1 in-POC total.
- `tests/test_resplit_good_per_image.py` and `tests/test_split_resplit.py`:
  the `NON_FORATE_GOOD` / `FORATE_GOOD` tray dicts (sizes = pinned counts),
  `NON_FORATE_HIST_VAL` comment sum, the docstring tray list + one appended
  history sentence, and the `(("forate", N), ("non_forate", M))` assertions.

Completion criterion: no stale pinned count left in the three files.

## 7. Test

`/home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests`
(repo root). Full suite green — report any failure that predates the pass as
pre-existing, only after checking it is untouched by this change. Report the
count deltas in the final summary.
