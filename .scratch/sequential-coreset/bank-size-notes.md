# Would a bigger sequential bank help?

Notes, 2026-11-26. Context: the `c4notiles` run (forate, 1696, layer2+3, crop, sequential
coreset 8192) has image AUROC 0.876 against the 0.95 go/no-go target.

## Short answer

Probably, but only up to a point. The 8192 bank shows signs of being too small. Whether
size is what is holding back the AUROC is a separate question, and one cheap check
(below) answers it before any refit.

## Evidence the bank is too small

From the `c4notiles` bank meta:

| counter | value | reading |
|---|---|---|
| `patches_seen` | 106.3M over 5 epochs | ~21M patches per epoch; the bank keeps ~1 in 2,600 |
| `replacements` | 104,904 | the bank was still changing |
| `epochs_run` | 5 (= `coreset_epochs`) | stopped on the epoch cap, never on a zero-replacement epoch |

For comparison, an FPS bank is up to 500k pooled patches × ratio 0.1, about 50k points,
so the sequential bank is about 6× smaller.

Not converging means every pass still found patches farther from the bank than the
bank's own closest pair.

## Why size matters

- The replacement rule maximizes the bank's closest-pair distance `d_min`, which spreads
  the bank evenly over the nominal patches.
- Once it settles, each good patch is within about `d_min` of some bank point.
- An image's score is the max of its patch distances, so good images score around
  `d_min` from bank coarseness alone.
- A bigger bank lowers `d_min`, which lowers good scores and with them the threshold at
  FPR ≤ 2 %.

Who gains most:
- **Bave**: subtle defects that sit close to normal appearance get lost under a coarse
  bank.
- **Satellite holes**: they rotate, so they need many bank points to cover.

## Where a bigger bank won't help

- **Genuinely new good patches.** If validation-good images come from trays or sessions
  whose appearance is not in training (the confound checked in section 5c of
  `patchcore_regionale.ipynb`), a denser bank does not cover them. Their scores stay high
  whatever the size.
- **Defects in the training set.** The rule keeps any patch farther than `d_min`, so a
  mislabeled defect among the training goods almost certainly enters the bank. Size does
  not change this.
- **Order dependence.** The bank never converged, so a bigger one will likely churn even
  more. The meta stores only total replacements; logging them per epoch would show
  whether the churn is dying down.

## Cost

| bank size | distance matrix (size² fp32) |
|---|---|
| 8192 | 268 MB |
| 16384 | 1.07 GB |
| 32768 | 4.3 GB |

- **Fit memory**: all three fit on the 3080 Ti. The spec's 8192 cap was a deliberate
  choice, so going past it needs a spec amendment.
- **Scoring**: latency grows linearly with bank size. Even 32k stays below the FPS bank
  size, so the latency acceptance rule leaves room.
- **Fit time**: extracting features at 1696 for every epoch is probably the bulk of it,
  more than the builder itself.

## Check this first

Compute the 8192 bank's `d_min`:

```python
import torch, patchcore
b = patchcore.load_bank(bank_file).bank            # 8192 x D
d = torch.cdist(b, b); d.fill_diagonal_(float("inf"))
d_min = d.min().item()
```

Then compare it with the validation-good image scores already in the run's
`scores.csv`, especially the scores near the 2 % FPR threshold:

- **Good scores near `d_min`**: the bank's coarseness sets the threshold. Try 16384 or
  32768.
- **Good scores well above `d_min`**: the offending patches are new appearance, not
  under-sampled appearance. A bigger bank won't fix this; region masking or the
  confound check will.

The bank never converged, so real coverage may be worse than `d_min` suggests. Treat
`d_min` as a lower bound.

The spec's planned {2048, 4096, 8192} sweep shows the same trend. So far only the 8192
result exists. If a 4096 run is added, compare recall at 2 % FPR between the two: a
clear gain suggests 16384 is worth trying, and no change says size is not the
bottleneck.

## Proposed next steps

1. Run the `d_min` check above on the `c4notiles` bank (no refit needed).
2. Log replacements per epoch in the sequential builder's meta.
3. Depending on step 1:
   - if good scores sit near `d_min`, amend the spec cap and fit 16384 on `c4notiles`;
   - if they sit well above it, drop bank size and pursue regions or the confound check.
