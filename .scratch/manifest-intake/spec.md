# Spec — The manifest gets an intake owner

Data: 2026-11-26 · Provenienza: architecture review 2026-11-26 (candidate 6) + grilling (Q1–Q6 + avviso fallback, tutte confermate)
Status: ready-for-agent

---

## Problem Statement

The manifest — one row per image with provenance, condition, label, split and the framing
geometry — is the spine of the study: the runner, both notebooks and the verification
script all read it. But reading it requires a copy-pasted two-line ritual: the CSV
round-trip turns the `in_poc` column into the strings "True"/"False", so every reader must
remember `keep_default_na=False` and re-parse the column into real booleans. The ritual is
duplicated in three places. Forgetting it fails silently: a string column used as a mask is
truthy for every row, so QA-excluded images would flow into training and scoring with no
error. The study's bucket selection (which images train, validate, test, or land in the
gray zone) lives as four filter lines inside the runner, and the condition-fixed crop
fallback for unmeasured rows is applied twice — written by the framing augmentation,
re-applied defensively in the runner's global branch, and not at all in the tiled branch,
so an unmeasured row is cropped in global mode but uncropped in tiled mode today.

## Solution

A small read-side intake module: `load_manifest(root)` performs the ritual once and
validates the schema loudly; `split_rows(manifest, condition, crop_rects=None)` owns the
bucket selection and the fallback crop, warning by name about every image scored on a
fallback crop. Callers get clean rows with real dtypes; the writers stay frozen. The
silence around fallback crops ends: it is always visible which images were scored on the
condition-fixed rectangle instead of their own measurement.

## User Stories

1. As a notebook author, I want to load the manifest with one call, so that the dtype ritual stops being a copy-paste step I can forget.
2. As a researcher, I want `in_poc` to come back as real booleans, so that QA-excluded images can never silently enter a filter.
3. As a researcher, I want a missing or renamed manifest column to fail at load, so that schema drift is caught before minutes of GPU work.
4. As a researcher, I want the train/val/test/gray selection as one call, so that every consumer applies the study's bucket definitions identically.
5. As a researcher, I want unmeasured rows to receive the condition-fixed crop in every scoring mode, so that global and tiled runs treat the same image the same way.
6. As a QA reviewer, I want a warning naming exactly which images scored on the fallback crop, so that positioning-error rows are visible, not just counted.
7. As a maintainer, I want the runner's defensive fallback block deleted, so that the fallback has one owner.
8. As a maintainer, I want the verification script on the same seam, so that the restore workflow validates the same intake path used by runs.
9. As a maintainer, I want the two manifest writers untouched, so that the disaster-recovery script keeps its deliberate independence.
10. As an experimenter, I want intake tests on a synthetic CSV, so that dtype parsing, bucket membership and fallback behavior are pinned without the dataset tree.
11. As an agent implementing the scoring seam, I want rows to arrive prepared, so that the seam can trust its input contract.

## Implementation Decisions

- **Read-side only.** The intake module owns reading and selecting. The two writers
  (`prepare_dataset` and the standalone disaster-recovery script) stay frozen — the
  recovery tool must not depend on repo code, so its duplicated parser remains by design.
- **`load_manifest(root)`**: reads the manifest CSV with the sentinel-preserving flag,
  re-parses the in-POC column into real booleans, and asserts the required columns exist —
  a missing or renamed column raises at load, naming the missing columns.
- **`split_rows(manifest, condition, crop_rects=None)`**: applies the study's bucket
  selection — training-good excluding frame-clipped images, validation-good, scraps, and
  the gray-zone bucket — and returns them as a dict keyed by bucket (the exact shape the
  runner already loops over).
- **Fallback crop with a named warning:** when crop rects are passed, rows without a
  measured rectangle receive their condition's fixed rect; a warning lists the affected
  images by path, per condition; an assert guarantees no NaN crops remain in the
  crop-enabled path. This unifies the framing-written fallback and the runner's defensive
  duplicate, and removes the tiled/global divergence on unmeasured rows.
- **Consumers refactored onto the seam:** the runner, the verification script, and both
  notebooks' setup cells. The runner's four filter lines and defensive block collapse into
  one call; no compatibility shims.
- **No behavioral change to buckets or scoring:** the selection logic is transcribed, not
  redesigned — same rows in, same buckets out.

## Testing Decisions

- **A good test asserts external behavior only:** a synthetic manifest CSV written to a
  temp directory covers every bucket and both boolean encodings; assertions run against the
  returned rows. No GPU, no dataset tree.
- **Cases:** `in_poc` returns as real booleans (a "False" string must never act as truthy);
  bucket membership matches the study's definitions exactly (including the frame-clipped
  exclusion from training-good); a missing required column raises naming it; the fallback
  fills an unmeasured row from the condition rect, emits the warning naming that image, and
  the assert holds; with no rects passed, rows pass through untouched.
- **Prior art:** the five preceding suites (pytest, CPU, synthetic inputs, one seam per
  test).

## Out of Scope

- Any change to the two writers or the manifest schema itself.
- Sharing the column list with the writers: the recovery script keeps its own copy by
  design; only the read side validates.
- The regional notebook (its approved spec stands; it calls this seam in its setup).
- Downstream spec modules (bank recipe, scoring seam, pixel baseline, preprocessing,
  threshold): independent, no ordering constraints — though this intake is the natural
  input edge of the scoring seam.
- Caching or persistence of loaded manifests: the CSV remains the single source of truth.

## Further Notes

- GLOSSARY.md gains **manifest** and **gray-zone**.
- Sequencing: lands whenever picked up; pairs naturally with the scoring-seam spec, whose
  "rows arrive prepared" contract this module enforces.
