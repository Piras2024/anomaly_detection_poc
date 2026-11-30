#!/usr/bin/env python3
"""Standalone OFAT screening of the prep-time rule's prep_variant knob
(spec "Grid script"): one command, no arguments, one night — forate then
non_forate, each condition run as its night anchor design re-scored (the
anchor run) plus six prep arms, everything else frozen, and a Δ-table against
the anchor in the log at the end. Numbers only: no verdict, no flip, no
history rewrite (spec story 21) — study_flips.json / apply_flip are never
touched and the study defaults are never read or written.

Anchor: the condition's night anchor design (forate c6 = 768/L12, non_forate
c4g1024 = 1024/L23) under its exact design name, so the bank cache is served
when it holds — rescoring only; a missing cache pays the refit, accepted
(spec "Further Notes"). Whether the bank file existed is logged before each
run via a pre-check through runner.bank_path. The anchor design dicts are
built locally with the same keys the night's g() helper produces — night_run
is never imported (it asserts dataset/ at module level, so it is not
import-safe).

Arms: the anchor design renamed with a per-variant suffix "-pv{variant}"
(c6 -> c6-pvflatfield, c6-pvclahe, c6-pvflatbg, c6-pvlanczos, c6-pvchannels,
c6-pvpolar512), same frozen PocConfig with the arm's prep_variant. The suffix
scheme is safe by construction against evaluation.latest_run_dir's anchored
matching (run dirs are {stamp}_{condition}_{config}; the leading stamp is
stripped and the remainder must equal {condition}_{config} exactly, to the
end of the name): an anchor lookup can never match an arm dir
("forate_c6-pvflatfield" fails the exact-tail comparison against
"forate_c6"), an arm lookup can never match the anchor or a sibling arm (the
suffix is unique per variant and the registry's names are distinct), and no
other plan in the study has ever used the "-pv" separator (night configs:
c5/c6/c4g*, the factorial geo/geophoto/gray* suffixes, K's c6L123, R's
c6var0-2, merged_*, the resplit s1-s3) — so the newest match for an arm name
is always tonight's run, and the newest match for the anchor design's name is
the anchor run itself: tonight's re-run or the historical night run the cache
was baked from.

Frozen study knobs (spec story 19): the anchor designs' night values —
PocConfig(crop_margin_px=120) with sequential 8192x5 (coreset_size=8192,
coreset_epochs=5) and the code defaults elsewhere (score_pool "max",
patch_num_neighbors 1, augmentation "none", gray_split "none"); framing.ensure
runs with the same margin 120, because the crop rects feed crop_side ->
recipe -> cache key.

Flow: runner.set_seed(42), the manifest read through intake.load_manifest,
then per condition one runner.run_design([entry]) at a time with VRAM freed
after each (a local free_vram mirroring the night's helper — night_run is not
importable) and the residual VRAM logged. At the end of each condition the
Δ-table lands in the log: anchor first, then the arms in registry order, as
absolute AUROC / FPR / recall per defect family plus the deltas against the
anchor, read from each run's metrics.json, with the FPR at the study's 5%
operating threshold recomputed from each run's scores.csv
(evaluation.threshold on the validation-good scores — the
night_results.ipynb leaderboard convention). The night summary CSV carries
the rows as usual once prep_variant joins its extras tuple (night_run.py /
night_report.py — edited there, not imported here).

Import-safe and headless: importing this module runs nothing except the
headless-Agg pin — matplotlib.use("Agg") executed before runner is imported,
the score_outliers.py precedent (runner imports pyplot at module level) —
while every module-level name is a plain constant and all work lives in
main() under the __main__ guard: importing touches no directory and needs no
dataset tree. A failed run is logged with its
traceback and skipped in the table (the night continues); the table itself
prints only when its anchor run completed — deltas need their anchor.

Log: poc_output/prep_grid_{stamp}.log, same ritual as the night's log.
"""
import dataclasses
import gc
import json
import time
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd
import torch

import evaluation
import framing
import intake
import patchcore
import preprocessing
import runner
from runner import PocConfig

CONDITIONS = ("forate", "non_forate")

L23, L12 = ("layer2", "layer3"), ("layer1", "layer2")


def g(name, size, layers=L23):
    return {"name": name, "input_size": size, "layers": layers,
            "crop": True, "rotation": False, "tiling": False}


TWIN = {"forate": g("c6", 768, L12), "non_forate": g("c4g1024", 1024)}

GRID_POC = PocConfig(crop_margin_px=120, coreset_size=8192, coreset_epochs=5)

PREP_ARMS = tuple(v for v in preprocessing.PREP_VARIANTS if v != "none")

FPR_SCREEN = 0.05


def arm_name(twin_name, variant):
    """An arm's config name: the anchor design's name + the per-variant suffix
    (see the module docstring for why "-pv{variant}" can never confuse
    evaluation.latest_run_dir's anchored matching)."""
    return f"{twin_name}-pv{variant}"


def condition_plan(condition):
    """One condition's screening plan in run order, as (design entry, poc)
    pairs: the anchor first — the night anchor design's exact entry under the
    frozen GRID_POC with prep_variant "none", the exact name + recipe keeping
    the anchor design's bank cache key so a present cache serves the re-run
    rescoring-only — then the six arms in registry order, the anchor design
    renamed with arm_name and the same frozen PocConfig carrying the arm's
    prep_variant."""
    twin = TWIN[condition]
    plan = [(dict(twin), GRID_POC)]
    for variant in PREP_ARMS:
        plan.append(({**twin, "name": arm_name(twin["name"], variant)},
                     dataclasses.replace(GRID_POC, prep_variant=variant)))
    return plan


def run_row(run_dir, fpr_target=FPR_SCREEN):
    """One Δ-table row for one run dir: the metrics.json absolutes (config,
    auroc, fpr_gonogo — the go/no-go FPR metrics.json computed at the study's
    PocConfig.fpr_target — and recall per defect family) plus the FPR
    recomputed from the run's scores.csv at fpr_target, labelled
    fpr_{fpr_target:g} so the column names the target it was recomputed at
    (evaluation.threshold on the validation-good scores, the
    night_results.ipynb leaderboard convention; fpr_0.05 at the default).
    Rounding follows the metric-dict conventions
    (evaluation.evaluate_run): the recomputed FPR 4 decimals, the recall_*
    values already come rounded from metrics.json. Missing files or an empty
    validation-good pool raise loudly instead of tabulating a vacuous
    number."""
    run_dir = Path(run_dir)
    with open(run_dir / "metrics.json") as f:
        m = json.load(f)
    scores = pd.read_csv(run_dir / "scores.csv")
    val = evaluation.val_good_scores(scores)
    thr = evaluation.threshold(val, fpr_target)
    row = {"config": m["config"], "auroc": m["auroc"], "fpr_gonogo": m["fpr"],
           f"fpr_{fpr_target:g}": round(float((val >= thr).mean()), 4)}
    row.update({k: m[k] for k in sorted(k for k in m if k.startswith("recall_"))})
    return row


def delta_table(rows, fpr_target=FPR_SCREEN):
    """The per-condition Δ-table as a DataFrame: one row per run, the first
    row is the anchor. Columns: the absolutes (config, auroc, fpr_gonogo, the
    recomputed fpr_{fpr_target:g} — run_row's labels, so fpr_target must be
    the one the rows were read at — and recall per defect family, the sorted
    union of the rows' recall_* keys) then the deltas against the anchor
    (d_auroc, d_fpr_gonogo, d_fpr_{fpr_target:g}, d_recall_*), rounded to the
    metric-dict conventions (evaluation.evaluate_run): fpr and auroc deltas 4
    decimals, recall deltas 3. A family a run did not report stays NaN on its
    row. Pure: rows in, DataFrame out, no I/O — the caller reads each run's
    files through run_row."""
    fpr_screen = f"fpr_{fpr_target:g}"
    anchor = rows[0]
    families = sorted({k for r in rows for k in r if k.startswith("recall_")})
    table = []
    for r in rows:
        row = {"config": r["config"], "auroc": r["auroc"],
               "fpr_gonogo": r["fpr_gonogo"], fpr_screen: r[fpr_screen],
               **{f: r.get(f) for f in families},
               "d_auroc": round(r["auroc"] - anchor["auroc"], 4),
               "d_fpr_gonogo": round(r["fpr_gonogo"] - anchor["fpr_gonogo"], 4),
               f"d_{fpr_screen}": round(r[fpr_screen] - anchor[fpr_screen], 4),
               **{f"d_{f}": round(r[f] - anchor[f], 3)
                  if f in r and f in anchor else None
                  for f in families}}
        table.append(row)
    return pd.DataFrame(table)


def free_vram():
    """The night's VRAM hygiene, reimplemented locally because night_run is
    not importable: gc plus the cuda synchronize/empty-cache/peak-reset, a
    no-op off the GPU."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def bank_precheck(condition, entry, manifest, crop_rects, root, banks_dir, poc):
    """The cache path runner.run will decide on, for the pre-run log line:
    the same recipe construction runner.bank_recipe_for derives (the resolved
    crop side included) and the same training rows (intake.split_rows on the
    framing-augmented manifest) as runner.run, so runner.bank_path names the
    exact file the run is about to reuse or refit. Informational only:
    runner.run stays the sole decider, and a bank file that exists but
    predates the recipe schema fails its load-time completeness check into an
    explicit refit."""
    cfg = {k: v for k, v in entry.items() if k != "name"}
    buckets = intake.split_rows(manifest, condition, crop_rects if cfg["crop"] else None)
    recipe = runner.bank_recipe_for(condition, cfg, crop_rects, poc)
    return runner.bank_path(banks_dir, condition, entry["name"],
                            buckets["train"].rel_path.tolist(), recipe)


def main():
    root = runner.find_root()
    out = root / "poc_output"
    runs_dir = out / "runs"
    banks_dir = out / "banks"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = out / f"prep_grid_{stamp}.log"

    def log(line):
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    manifest = intake.load_manifest(root)
    manifest, crop_rects = framing.ensure(
        manifest, root, out_csv=out / "framing.csv", force_remeasure=False,
        crop_margin_px=GRID_POC.crop_margin_px, crop_mode=GRID_POC.crop_mode)
    runner.set_seed(42)
    log(f"prep grid {stamp} | conditions {', '.join(CONDITIONS)} | "
        f"variants {', '.join(PREP_ARMS)}")
    for cond in CONDITIONS:
        log(f"{time.strftime('%H:%M:%S')} | ===== {cond} =====")
        rows = []
        for entry, poc in condition_plan(cond):
            name = entry["name"]
            bp = bank_precheck(cond, entry, manifest, crop_rects, root, banks_dir, poc)
            log(f"{time.strftime('%H:%M:%S')} | {cond} | {name} | bank "
                f"{'in cache (rescoring only)' if bp.exists() else 'MISSING (the refit will be paid)'}"
                f" -> {bp.name}")
            t0, status = time.time(), "ok"
            try:
                runner.run_design([entry], cond, manifest, crop_rects, root=root,
                                  banks_dir=banks_dir, poc=poc, force_refit=False)
            except Exception:
                status = "FAILED\n" + traceback.format_exc()
            free_vram()
            resid = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0
            log(f"{time.strftime('%H:%M:%S')} | {cond} | {name} | {time.time()-t0:.0f}s | "
                f"vram residua {resid:.2f} GB | {status}")
            if status != "ok":
                continue
            rows.append(run_row(evaluation.latest_run_dir(runs_dir, cond, name)))
        log(f"{time.strftime('%H:%M:%S')} | ===== {cond} delta table "
            f"(anchor: {TWIN[cond]['name']}) =====")
        if any(r["config"] == TWIN[cond]["name"] for r in rows):
            log(delta_table(rows).to_string(index=False))
        else:
            log("anchor run did not complete — no delta table (deltas need their anchor)")
    log(f"{time.strftime('%H:%M:%S')} | fine | log -> {log_path.name}")


if __name__ == "__main__":
    main()
