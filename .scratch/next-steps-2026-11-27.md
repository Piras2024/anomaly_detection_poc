# Status and next steps (written 2026-11-26, for 2026-11-27)

## TL;DR

- **The sequential coreset now works at full resolution.** At 1024 it matches FPS
  or does slightly better, and scoring is about 11× faster.
- **Resolution helps most of the metrics, but not bave.** From 448 → 1696 the
  global model goes from AUROC 0.775 → 0.876 and ammaccatura recall from
  0.20 → 0.53. Bave stays at 0.02–0.07.
- **Regional scoring on the 1696 bank shows one big effect.**
  - Excluding the satellite holes changes nothing.
  - Scoring only the **central-hole rim (`region_bordino`)** takes bave AUROC
    from 0.81 to **0.995** and bave recall from 0.07 to **0.93–0.95** at
    FPR ≤ 2.35%.
- **We don't trust that yet.** Graffio also scores high on the rim (recall 0.82)
  even though its anomaly-map maximum never lies there. That suggests scraps and
  goods may differ by acquisition session, not by defect.
- **The first job tomorrow** is to run the new confound check (section 5c) and
  the rim zoom overlays (section 7).

## First thing tomorrow (GPU box)

```bash
git switch pr/01-regional-1696
git status                         # if patchcore_regionale.ipynb is modified (outputs only):
git restore patchcore_regionale.ipynb   # (copy it outside the repo first if you want the outputs)
git pull
git log --oneline -3               # expect "docs: status and next steps for 2026-11-27" at the top,
                                   # with "feat: regional notebook checks the acquisition confound ..." just below
```

Restart the kernel, then run `patchcore_regionale.ipynb` top to bottom.

**Before running, check the notebook has:**
- the knobs `OVERLAY_VARIANT`, `CONFOUND_VARIANT`, `ZOOM_PX`;
- a section **5c**;
- section **7** titled "Overlay sulla variante…".

**What to record:**
1. **Section 1:** the printed `replacement rate` of the 1696 bank. We still
   need it to decide whether replacements need to be made faster.
2. **Section 5c:**
   - the tray table;
   - the line `vassoi … misti: N | scrap in vassoi misti: …`;
   - the within-mixed-trays AUROC table, if N > 0;
   - the score-vs-acquisition-time scatter.
3. **Section 7:** in the zooms of the **graffio** rows, does the `+` (the rim's
   maximum) sit on something visible on the hole edge, or on a clean edge? Do
   the same for a few bave rows and the worst false alarms (the good rows).

## How to read the confound check

| what you see | meaning | next |
|---|---|---|
| Mixed trays exist and rim AUROC stays high **within** them (≈ the 0.99 / 0.90 seen overall) | The rim signal is the defect | Go on to the combined score (below) |
| Mixed trays exist but rim AUROC **drops** toward 0.5 within them | The rim separates sessions, not defects | The rim result is an artefact. Look again at what differs at the hole between sessions |
| **No** mixed trays (scraps only in trays without validation-good) | The confound can't be ruled out with this data | Decide from the zooms and the scatter. For a definitive answer, we need goods and scraps from the same sessions |
| Scatter: scraps and goods in separate time clusters, rim score shifting by cluster | Strong sign of a session effect | Same as the row above |
| Zooms: graffio `+` on clean rims | Session or appearance effect | — |
| Zooms: graffio `+` on visible damage | Scraps really carry rim defects too | — |

## Results so far (forate, FPR target 2%, quantile rule on validation-good)

### Resolution and coreset mode (global model, layer2+3, crop)

| config | input | coreset | AUROC | ammaccatura (59) | bave (91) | graffio (27) | median / p95 ms |
|---|---|---|---|---|---|---|---|
| c5 | 448 | FPS | 0.775 | 0.203 | 0.044 | 0.333 | 44 / 46 |
| c5r (rotation) | 448 | FPS | 0.772 | 0.237 | 0.022 | 0.593 | 46 / 48 |
| c4 (tiled, native) | 512 tiles | FPS | 0.706 | 0.339 | 0.022 | 0.333 | 1472 / 1500 |
| c4g1024 | 1024 | FPS | 0.834 | 0.373 | 0.022 | 0.185 | 701 / 894 |
| c4g1024 | 1024 | sequential 8192 | 0.853 | 0.356 | 0.033 | 0.185 | 61 / 260 |
| c4notiles | 1696 | sequential 8192 | **0.876** | **0.525** | 0.066 | 0.370 | 122 / 635 |

- **Sequential vs FPS at 1024:** results are no worse and latency is about 11×
  better at the median. That meets the spec's acceptance condition for this one
  config. Making sequential the default still needs the rest of the matrix and
  coreset sizes 2048 and 4096.
- **Native resolution works far better as one global image than as tiles**
  (0.876 vs 0.706).
- **The p95 latency tail is large** (about 5× the median at 1696). Look into it
  before latency is used as a go/no-go criterion.

### Regional stage A on the 1696 bank (`patchcore_regionale.ipynb`)

The consistency check passed: `max` reproduces the c4notiles run exactly.
There are 213 validation-good images, so the rank rule uses k = 4
(FPR 1.88%).

| variant | rule | AUROC | ammaccatura | bave | graffio | FPR |
|---|---|---|---|---|---|---|
| max (= run) | quantile | 0.876 | 0.525 | 0.066 | 0.370 | 2.35% |
| masked_max (satellites out) | quantile | 0.876 | 0.525 | 0.066 | 0.370 | 2.35% |
| masked_topk | quantile | 0.883 | 0.475 | 0.066 | 0.296 | 2.35% |
| region_faccia | quantile | 0.886 | 0.542 | 0.088 | 0.407 | 2.35% |
| region_anello | quantile | 0.607 | 0.203 | 0.055 | 0.370 | 2.35% |
| **region_bordino** | quantile | **0.946** | **0.780** | **0.945** | **0.815** | 2.35% |
| **region_bordino** | rank k=4 | 0.946 | 0.780 | 0.934 | 0.741 | 1.88% |

AUROC per family:

| variant | ammaccatura | bave | graffio |
|---|---|---|---|
| max | 0.935 | 0.814 | 0.957 |
| region_bordino | 0.890 | **0.995** | 0.901 |

Where the raw map maximum falls (section 4):

| group | satellite | bordino | anello | faccia | n |
|---|---|---|---|---|---|
| good (val) | 0.00 | 0.00 | 0.40 | 0.59 | 213 |
| ammaccatura | 0.00 | 0.17 | 0.27 | 0.56 | 59 |
| bave | 0.01 | 0.05 | 0.18 | 0.76 | 91 |
| graffio | 0.04 | **0.00** | 0.44 | 0.52 | 27 |

**How to read it:**
- **The satellite hypothesis is refuted.** The goods' maximum never falls on
  the satellite holes, so masking them changes nothing.
- **The goods' rim is always quiet** (their maximum is never there). That is why
  a modest rise on the rim is enough to pass its low threshold (19.8 vs 26.6
  for the whole map).
- **Bave on the rim is plausible.** The pixel baseline BORDI also localized bave
  there (AUROC 0.953).
- **Graffio on the rim isn't.** 22 of 27 graffi pass the rim threshold while
  their maximum is never on the rim. That's why we run the confound check.
- **There is selection bias.** The rim was picked after looking at test results
  (6 variants tried), so even if the confound check passes, the number needs
  confirming on data that wasn't used to choose it.

## Go/no-go status (study §4: AUROC ≥ 0.95, recall ≥ 90% per family, FPR ≤ 2%)

The best candidate is `region_bordino` under the rank rule:

| criterion | result | verdict |
|---|---|---|
| FPR | 1.88% | PASS |
| AUROC | 0.946 | FAIL (just below 0.95) |
| bave recall | 0.934 | PASS |
| ammaccatura recall | 0.780 | FAIL |
| graffio recall | 0.741 | FAIL |

All of this is provisional until the confound check is done.

## Next steps after the confound check (if the rim signal holds)

1. **Combined score.** Rim OR rest of the piece, each region with its own
   threshold, calibrated together for FPR ≤ 2% on validation-good. This is
   spec Q5, aimed at ammaccatura and graffio.
2. **Confirm on data that wasn't used to choose.** Use `non_forate`, or new
   acquisitions with goods and scraps from the same sessions.
3. **1696 with `rotation: True`.** At 448, rotation took graffio from 0.333 to
   0.593. One fit of about 10–25 min.
4. **The p95 latency tail.**

## Code and branches

| branch | state | contains |
|---|---|---|
| `sequential-coreset` | at `8158d4b`, pushed | tickets 05 (stream features, no host-RAM pool), 06 (chunked replace phase: 1696 epoch 6.2 h → ~1–4 min), the OOM fix (no batch held across forwards), progress bars, `bench_sequential_coreset.py` |
| `pr/01-regional-1696` | at `59fc1d9`, pushed, **not merged** | `patchcore_regionale.ipynb`, `pixel_baseline.py` + tests (ported from `pixel-baseline`), the regional spec amendment, ticket `patchcore-regionale/01` (ready-for-human), your `run_experiments.ipynb` edits |

**Still unmerged** into `sequential-coreset`: `pixel-baseline`,
`threshold-gonogo` (has `evaluation.threshold` with the rank rule, plus
`go_no_go`), `preprocessing`, `manifest-intake`. Merge them one at a time:
the notebooks conflict.

**Open technical items:**
- Make replacements faster with a per-row minimum, if the 1696 replacement
  rate turns out high. Replacements cost about 1–3 ms each on the 3080 Ti.
- The extractor always runs `layer4`, which no config uses. Skipping it would
  save about 10–20% of each forward, but changes latency numbers vs past runs.
  Not done.
- Possibly call `torch.cuda.empty_cache()` at the end of each `run()`, for
  long designs with mixed sizes.

**Reminders:**
- **After any CUDA OOM, restart the kernel.** The traceback keeps the crashed
  run's GPU memory alive.
- **Before `git pull`,** discard or copy out notebook outputs (`git restore <notebook>`).
