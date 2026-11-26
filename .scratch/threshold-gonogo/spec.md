# Spec — One owner for the operating threshold and go/no-go

Data: 2026-11-26 · Provenienza: architecture review 2026-11-26 (candidate 5) + grilling (Q1–Q6, tutte confermate)
Status: ready-for-agent

---

## Problem Statement

The operating threshold — the score above which an image is rejected — is the study's
central decision rule, yet it has no owner. The quantile computation is inlined in three
evaluation functions, re-derived in a notebook FPR sweep, and inline again in the main
notebook's baseline cells with different rounding. The go/no-go judgment (AUROC ≥ 0.95,
recall ≥ 0.90 per defect family, FPR ≤ 2 %) lives only in a notebook cell, where a renamed
metric column makes the recall check vacuously PASS with no error. The approved regional
spec adds a second, official rule — rank-based, "the 4th highest validation-good score" —
plus per-region thresholds, today existing only as spec arithmetic that every consumer
would re-derive. Some paths even produce a silent NaN threshold when validation-good is
empty. Nothing is testable without hand-building a scores frame in a notebook.

## Solution

The evaluation module owns the operating threshold: one function, two rules (quantile —
today's default — and the rank-based rule the regional study makes official), loud on
empty input. The go/no-go criteria become a function from metrics to per-criterion
verdicts, with the study constants as defaults and the vacuous case failing loudly. All
internal threshold users call the shared function; the regional notebook's per-region and
rank-based thresholds become parameters instead of notebook arithmetic. Historical metric
output is bit-identical.

## User Stories

1. As a researcher, I want the threshold computed by one function, so that a rule change applies to every report at once.
2. As a researcher, I want the rank-based rule implemented once, so that the regional study's official threshold is not notebook arithmetic re-derived per region.
3. As a researcher, I want per-region thresholds from the same function, so that regional scores are judged with exactly the study's rule.
4. As a researcher, I want empty validation-good to raise, so that I never read metrics computed from a NaN threshold.
5. As a maintainer, I want the go/no-go criteria as a function, so that the study's acceptance rule is testable instead of living in a cell.
6. As a maintainer, I want zero recall families to fail loudly, so that a metric-key rename can never produce a vacuous PASS.
7. As a maintainer, I want the three evaluation functions to share the threshold function, so that rounding and edge handling stop diverging.
8. As a maintainer, I want historical metric dicts unchanged, so that existing summaries, comparisons and verification scripts stay valid.
9. As a QA reviewer, I want verdicts per criterion, so that an audit shows which criterion failed rather than a single opaque pass/fail.
10. As an experimenter, I want threshold tests on synthetic arrays, so that the rank rule's k derivation and the quantile behavior are pinned.
11. As an experimenter, I want a regression test on evaluate_run's output shape, so that refactors can't silently change metric keys or rounding.
12. As an agent implementing the regional study, I want the official rule as a parameter, so that spec Q6 becomes a call, not copied code.

## Implementation Decisions

- **No new module.** The evaluation module deepens: it already owns metrics and hosts most
  of the scattered recomputations; the threshold is its concept.
- **One threshold function:** `threshold(val_scores, fpr_target, rule="quantile")`.
  Rule "quantile" is the existing `(1 − fpr_target)` quantile. Rule "rank" returns the
  k-th highest validation-good score with `k = floor(fpr_target · n)` (213 good at 2 % →
  k = 4 → empirical FPR 1.88 %, per the regional spec). Empty input raises; no silent NaN.
- **Go/no-go as a function from metrics to verdicts:** per-criterion PASS/FAIL for AUROC,
  per-family recall, and empirical FPR, with the study constants as defaults (0.95 / 0.90 /
  0.02) overridable by the caller. Finding zero recall families is a loud failure, never a
  vacuous pass.
- **evaluate_run gains `rule="quantile"`** as a trailing parameter: default output is
  bit-identical to today (same keys, same rounding); the rank rule is opt-in per call. The
  regional notebook calls it per rule and per region for its comparison tables.
- **Internal unification:** the sensitivity and gray-zone reports switch to the shared
  threshold function internally; their outputs are unchanged. The notebook sweep loops
  over the shared function.
- **Rounding stays at the metric-dict edges** (as today); the threshold function returns
  the unrounded value, and the reporting layer rounds for display.

## Testing Decisions

- **A good test asserts external behavior only:** synthetic score arrays and a hand-built
  scores frame in; threshold values, metrics dicts and verdicts out. No GPU, no dataset,
  no real runs.
- **Cases:** quantile rule matches a hand-computed quantile on a known array; rank rule
  returns exactly the k-th highest with k = floor(fpr · n); empty input raises; the
  sensitivity and gray-zone reports produce unchanged outputs on a synthetic frame;
  evaluate_run's default output keys, values and rounding match a recorded snapshot on a
  synthetic scores frame; go/no-go maps boundary cases correctly and the zero-families
  case fails loudly.
- **Prior art:** the bank-recipe, scoring-seam, pixel-baseline and preprocessing suites
  (pytest, CPU, synthetic inputs, one seam per test).

## Out of Scope

- Changing any headline number: default outputs are bit-identical; the rank rule is opt-in.
- The regional notebook itself (its approved spec consumes this as parameters).
- A rank-rule variant other than k = floor(fpr · n); if QA's ResB reconciliation changes
  the official rule, that is a future decision on the same seam.
- The manifest intake candidate (the last one from the architecture review).
- Rescoring historical runs or migrating past artifacts.

## Further Notes

- GLOSSARY.md gains **operating threshold** and **go/no-go**; the regional spec's Q6
  ("ufficiale = rank-based") is satisfied by the rule parameter, and its per-region
  thresholds by calling evaluate_run per region.
- Sequencing: independent of the other published specs; lands whenever picked up.
