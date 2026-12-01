---
name: fp-pass
description: Demote false positives from a PatchCore notebook's §7 overlay pass into borderline (or qa_excluded for geometry-broken rings): resolve the FP filenames, re-key manifest/framing in place, move the files, re-pin RESPLIT_GOOD_COUNTS and the test replicas, run the suite. Use when asked to "move false positives", "demote to borderline", "FP pass", or to move specific §7-ranked FPs to another folder.
---

# FP pass: demote §7 false positives

One ritual, in order. Every pass reads its input off a **saved, executed notebook's
§7 overlays** (cell 20) — the print line names the bank, variant, soglia and counts;
never assume the variant, the best-masked selection flips between runs
(`masked_toppct` ↔ `masked_max`).

"First / second / third FP" = `fp_pick` order: descending score, top row first.

## 1. Collect the FP list

Extract cell 20's `image/png` output from the saved notebook (base64 → PIL), crop
the left quarter of each row band, and read the titles: `good(val) | <variant>
<score> (ALLARME) | bank <bank>` plus the filename. The filename is truncated to
**60 chars** — a prefix, not a full name.

Completion criterion: the print-line count ("N falsi positivi su M good di
validazione") matches the number of rows read.

## 2. Resolve to exact rel_paths

Prefix-match each truncated filename against in-POC `non_forate` good rows in
`poc_output/manifest.csv` (`condition=non_forate, subset=good, in_poc=true`).
Then verify every hit: drawn-val in `split_assignments_image_seed42.csv`
(same folder as this SKILL.md — moved out of `poc_output/`)
(`fp_pick` is drawn-val only), file exists, not already borderline.

Same-prefix siblings (same tray+Pos, different timestamp) cannot be disambiguated
from the title — the visible tail is identical. Disambiguate by drawn-val
membership in the split CSV (exactly one sibling is drawn-val), falling back to
re-scoring the candidates against the bank if the split does not separate them.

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
