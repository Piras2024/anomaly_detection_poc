#!/usr/bin/env python3
"""Experiment runner for the PatchCore POC (POC §5 experiment matrix).

One `run()` call executes a single (condition, config) experiment end to end:
split rows (under gray_split="tag" the acceptable gray rows join training and
the holdout keeps the gray bucket) -> memory bank (cached) -> score the
val/test/gray row sets through the scoring seam -> per-run artifacts. Study
constants live in `PocConfig`;
experiment parameters come in fully specified via the design (no presets, no
defaults: an empty design runs nothing); nothing is read from notebook globals.
The coreset size + epoch cap of the sequential fit and the augmentation
policy + seed + gray split are study constants, not design keys: sweep them
by passing modified PocConfigs. Tiled experiments fail
loudly (not implemented: the tiled builder was retired with the FPS coreset)
before any run dir exists.

Artifacts (per run dir poc_output/runs/{stamp}_{condition}_{config}/):
  config.json   resolved config: design entry + PocConfig + bank recipe
                (+ rotation_register stats)
  scores.csv    per-image condition/config/bucket/subset/defect/score/latency
  metrics.json  evaluate_run() output (threshold, FPR, AUROC, recall, latency)
                + train-good/validation-good tail metrics (p95/p99/max), and
                under gray_split="tag" the diagnostic-only "gray_holdout"
                section (n + tail of the held-out gray scores; per-image
                scores in scores.csv bucket=gray) and the "gray_excluded"
                data-QA finding (count + identities of the real-defect gray
                rows excluded from both sides)
  maps.npz(+_index.json)  deterministic sample of test anomaly maps + top val-good maps
Banks are cached across runs in poc_output/banks/, keyed by
bank_{condition}_{config}_{hash8}.pt where the hash covers the condition,
config name, the sorted training file list and the bank recipe — changed
knobs, splits or framing changes produce a new key automatically, so stale
banks can't be reused. `load_bank` validates the expected bank recipe:
completeness of the saved meta first, then a field-by-field comparison.

Latency + warmup rule: owned by the scoring module — see `scoring`
(`score_rows`): model forward + k-NN scoring + map aggregation only, prep
excluded; the first scored image of every bucket is warmup (NaN latency).

Import-safe: no module-level side effects beyond the torch device query.
"""
import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from evaluation import (
    TRAIN_GOOD_TAILS,
    TAIL_STATS,
    VAL_GOOD_TAILS,
    evaluate_run,
    tail_metrics,
    val_good_scores,
)
import framing
import intake
import plots
import preprocessing
from patchcore import (
    DEVICE,
    MemoryBank,
    PatchFeatureExtractor,
    RETIRED_FPS_KEYS,
    bank_recipe,
    load_bank,
    poc_image_loader,
    save_bank,
    set_seed,  # noqa: F401 -- re-exported: the notebook calls runner.set_seed
)
from scoring import score_rows

GOOD_MAPS_TOP_N = 20  # maps.npz also keeps the top-N val-good maps (worst false positives)


@dataclass
class PocConfig:
    """Study-level constants (POC §4/§6). Splits themselves are baked into the
    dataset/ tree by prepare_dataset.py (val_fraction there is informational)."""
    fpr_target: float = 0.02       # go/no-go: FPR <= 2% on validation-good
    coreset_size: int = 4096       # absolute bank size (dense |M|^2 fp32 distance matrix)
    coreset_epochs: int = 5        # epoch cap (early stop on a zero-replacement epoch)
    stream_cache: bool = True      # fit-time fp16 replay cache (StreamCache): backbone extracts once, builder passes replay; recipe key stream_cache="fp16"
    augmentation: str = "none"     # fit-time view policy: none | geo | geo_photo
    aug_seed: int = 0              # seed the fit-time views derive from (unused when none)
    gray_split: str = "none"       # gray-zone split feeding training: none | tag
    prep_variant: str = "none"     # prep-time image variant (preprocessing.PREP_VARIANTS)
    val_fraction: float = 0.2      # 80% good -> memory bank, 20% -> validation-good
    crop_margin_px: int = 220      # Lever 0 margin: jitter + defect radius at piece border
    crop_mode: str = "auto"        # auto | fixed | content
    backbone: str = "wide_resnet50_2"
    score_sigma: float = 4.0       # gaussian smoothing of the anomaly map (px at model input)
    score_pool: str = "max"        # image score from the global map: max | topk | toppct (robustness to single-patch noise)
    score_topk: int = 100          # topk pool: mean of the k hottest map pixels (defect-scale area)
    score_toppct: float = 0.01     # toppct pool: mean of the hottest score_toppct fraction of map pixels (AnomalyDINO mean_top1p)
    patch_num_neighbors: int = 1   # patch score: mean distance to the k nearest bank rows (1 = min-only classic; 9 = anomalib PatchCore m=9 default)
    tile_topk: int = 3             # image score = mean of top-k tile scores (tiling config)
    tile_pad_px: int = 100         # piece-bbox pad for tile filtering (tiling config)
    contact_sheet_n: int = 50      # heatmap contact sheet size (study: ~50 sampled scraps)


AUGMENTATIONS = ("none", "geo", "geo_photo")
GRAY_SPLITS = ("none", "tag")


def check_fit_support(name, cfg, poc):
    """Fail loudly before any fitting work when no builder can serve this
    experiment: the tiled fit loop was retired with the FPS coreset it fed,
    so tiling design entries have no fit path (never a silent global refit) —
    and the augmented epoch stream is the global fit path only, so an
    augmented tiled entry names its policy in the same failure."""
    if cfg.get("tiling"):
        if poc.augmentation != "none":
            raise NotImplementedError(
                f"{name}: tiled experiments do not support "
                f"augmentation={poc.augmentation!r} — the fit-time view stream is "
                "the global fit path only; use augmentation='none' or a global entry")
        raise NotImplementedError(
            f"{name}: tiled experiments have no fit path — the tiled builder was "
            "retired with the FPS coreset; use a global (non-tiling) entry")


def check_study_values(poc):
    """Fail loudly on unknown study-level augmentation/gray-split/prep-variant
    policies, on a study configuration still carrying a retired FPS key, and
    on an augmentation policy without the integer seed its views draw from,
    before any fitting work (the old mode-check style: name the value, list
    the allowed ones)."""
    retired = sorted(k for k in RETIRED_FPS_KEYS if hasattr(poc, k))
    if retired:
        raise ValueError(f"retired FPS study key(s) {', '.join(retired)}: "
                         "FPS mode was removed (use sequential)")
    if poc.augmentation not in AUGMENTATIONS:
        raise ValueError(f"unknown augmentation {poc.augmentation!r} "
                         f"(allowed: {list(AUGMENTATIONS)})")
    if poc.gray_split not in GRAY_SPLITS:
        raise ValueError(f"unknown gray_split {poc.gray_split!r} "
                         f"(allowed: {list(GRAY_SPLITS)})")
    if poc.prep_variant not in preprocessing.PREP_VARIANTS:
        raise ValueError(f"unknown prep_variant {poc.prep_variant!r} "
                         f"(allowed: {list(preprocessing.PREP_VARIANTS)})")
    if poc.augmentation != "none" and (not isinstance(poc.aug_seed, int)
                                       or isinstance(poc.aug_seed, bool)):
        raise ValueError(f"augmentation {poc.augmentation!r} draws its fit-time views "
                         f"from aug_seed: set an integer aug_seed, got {poc.aug_seed!r}")
    if not isinstance(poc.stream_cache, bool):
        raise ValueError(f"stream_cache must be a bool study constant, "
                         f"got {poc.stream_cache!r}")


def check_study_keys(study):
    """Fail loudly on a study-configuration mapping (the persisted flip
    overrides, a hand-written study dict) still carrying a retired FPS key:
    FPS mode was removed (use sequential) — no silent fallback exists."""
    retired = sorted(RETIRED_FPS_KEYS & set(study))
    if retired:
        raise ValueError(f"retired FPS study key(s) {', '.join(retired)}: "
                         "FPS mode was removed (use sequential)")


def find_root():
    """Walk up from cwd until the dataset/ tree (created by prepare_dataset.py)."""
    p = Path.cwd()
    while p != p.parent and not (p / "dataset").exists():
        p = p.parent
    assert (p / "dataset").exists(), "dataset/ tree not found — run prepare_dataset.py first"
    return p


def new_run_dir(runs_dir, condition, name):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    d = Path(runs_dir) / f"{stamp}_{condition}_{name}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def bank_path(banks_dir, condition, name, train_rel_paths, recipe):
    """Cache path keyed by everything the bank depends on: the condition, the
    config name, the sorted training file list and the bank recipe (the same
    value stored in the bank meta), so the cache key and the meta can never
    disagree — any prep or fit knob change produces a new key."""
    payload = json.dumps([condition, name, sorted(train_rel_paths), recipe],
                         sort_keys=True, default=str)
    h = hashlib.sha256(payload.encode()).hexdigest()[:8]
    return Path(banks_dir) / f"bank_{condition}_{name}_{h}.pt"


DESIGN_KEYS = {"name", "input_size", "layers", "crop", "rotation", "tiling", "tile_size", "tile_stride"}


def validate_design(design):
    """Validate a design (list of fully-specified experiment entries) and
    return [(name, cfg), ...] in order, failing before anything runs. No
    defaults: every applicable parameter must be explicit. Errors on unknown
    or missing keys, non-bool flags, non-string/empty/duplicate/filesystem-
    unsafe names, and mode-mismatched parameters (`input_size` only for global
    entries, `tile_size`/`tile_stride` only for tiling ones, with
    1 <= tile_stride <= tile_size, and `rotation` only for global entries —
    tiling has no rotation-registered scoring yet).
    """
    if not isinstance(design, (list, tuple)):
        raise TypeError("design must be a list of experiment entries (dicts)")
    runs, names = [], set()
    for entry in design:
        if not isinstance(entry, dict):
            raise TypeError(f"design entry must be a dict, got: {entry!r}")
        unknown = sorted(set(entry) - DESIGN_KEYS)
        if unknown:
            raise ValueError(f"unknown design keys {unknown} (allowed: {sorted(DESIGN_KEYS)})")
        name = entry.get("name")
        if not isinstance(name, str) or not name or "/" in name or "\\" in name:
            raise ValueError(f"design entry needs a filesystem-safe 'name' string, got: {name!r}")
        if name in names:
            raise ValueError(f"duplicate design name: {name}")
        names.add(name)
        if not isinstance(entry.get("tiling"), bool):
            raise TypeError(f"{name}: 'tiling' must be a bool")
        if not isinstance(entry.get("crop"), bool):
            raise TypeError(f"{name}: 'crop' must be a bool")
        if not isinstance(entry.get("rotation"), bool):
            raise TypeError(f"{name}: 'rotation' must be a bool")
        layers = entry.get("layers")
        if (not isinstance(layers, (list, tuple)) or not layers
                or not all(isinstance(l, str) and l for l in layers)):
            raise ValueError(f"{name}: 'layers' must be a non-empty list of layer names")
        cfg = {k: v for k, v in entry.items() if k != "name"}
        if cfg["tiling"]:
            if "input_size" in cfg:
                raise ValueError(f"{name}: 'input_size' does not apply to a tiling entry")
            if cfg["rotation"]:
                raise ValueError(f"{name}: 'rotation' does not apply to a tiling entry")
            ts, stride = cfg.get("tile_size"), cfg.get("tile_stride")
            if not isinstance(ts, int) or isinstance(ts, bool) or ts <= 0:
                raise ValueError(f"{name}: 'tile_size' must be a positive int")
            if (not isinstance(stride, int) or isinstance(stride, bool)
                    or not 1 <= stride <= ts):
                raise ValueError(f"{name}: 'tile_stride' must be an int in 1..tile_size")
        else:
            if "tile_size" in cfg or "tile_stride" in cfg:
                raise ValueError(f"{name}: 'tile_size'/'tile_stride' do not apply to a non-tiling entry")
            size = cfg.get("input_size")
            if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
                raise ValueError(f"{name}: 'input_size' must be a positive int")
        runs.append((name, cfg))
    return runs


def run_design(design, condition, manifest, crop_rects, root, banks_dir,
               runs_dir=None, poc=None, force_refit=False, keep_maps=None):
    """Run a whole design: a list of fully-specified experiments (see
    validate_design); returns {(condition, name): scores DataFrame}.

    No presets and no defaults: an empty design prints a notice, runs nothing
    and creates no run dirs. Each entry carries every parameter explicitly;
    its `name` labels the run dir/bank/reports (reusing an existing label with
    identical parameters reuses the cached bank). Every entry is checked for
    fit support (tiling has no fit path) before any run dir exists.
    """
    runs = validate_design(design)
    if not runs:
        print("no experiments in design")
        return {}
    poc = poc or PocConfig()
    check_study_values(poc)
    for name, cfg in runs:
        check_fit_support(name, cfg, poc)
    runs_dir = Path(runs_dir) if runs_dir else Path(root) / "poc_output" / "runs"
    results = {}
    for name, cfg in runs:
        run_dir = new_run_dir(runs_dir, condition, name)
        results[(condition, name)] = run(
            condition, name, cfg, manifest, crop_rects,
            root=root, run_dir=run_dir, banks_dir=banks_dir,
            poc=poc, force_refit=force_refit, keep_maps=keep_maps)
    return results


def bank_recipe_for(condition, cfg, crop_rects, poc):
    """The bank recipe of one (condition, cfg, poc) experiment: the resolved
    crop side (the fixed-mode crop rect's width, None otherwise) folded into
    bank_recipe with the study constants. The one derivation runner.run and
    prep_grid.bank_precheck both call, so a pre-check can never disagree with
    the run about the cache key. stream_cache maps the study bool onto the
    recipe's fp16 replay-cache policy — only for the deterministic clean
    stream (augmentation "none"): a view-policy stream changes every pass
    and is never cached."""
    rect = crop_rects.get(condition)
    crop_side = int(rect["w"]) if cfg["crop"] and rect is not None and rect["mode"] == "fixed" else None
    return bank_recipe(
        poc.backbone, list(cfg["layers"]), False, rotation=bool(cfg["rotation"]),
        input_size=cfg["input_size"], crop_mode=poc.crop_mode,
        crop_margin_px=poc.crop_margin_px, crop_side=crop_side,
        coreset_size=poc.coreset_size, coreset_epochs=poc.coreset_epochs,
        stream_cache="fp16" if poc.stream_cache and poc.augmentation == "none" else None,
        augmentation=poc.augmentation, aug_seed=poc.aug_seed, gray_split=poc.gray_split,
        prep_variant=poc.prep_variant)


def run(condition, name, cfg, manifest, crop_rects, root, run_dir, banks_dir,
        poc=None, force_refit=False, keep_maps=None):
    """Run one (condition, name) experiment from a fully-specified cfg (a
    design entry as accepted by run_design, minus its 'name' key); returns the
    scores DataFrame.

    manifest must be the framing-augmented one (framing.ensure output).
    Under gray_split="tag" the pure intake.split_gray_by_tag partitions the
    gray bucket at the training-row assembly: acceptable rows join training
    (a new bank cache key), the holdout is scored in-run and reported in its
    own diagnostic-only metrics section (never in evaluate_run/go-no-go), and
    the real-defect rows surface as a data-QA finding in log + summary. Every
    run's metrics also carry train-good and validation-good p95/p99/max tail
    metrics (train scored post-fit through the scoring seam).
    """
    poc = poc or PocConfig()
    check_fit_support(name, cfg, poc)
    check_study_values(poc)
    keep_maps = poc.contact_sheet_n if keep_maps is None else keep_maps
    root, run_dir, banks_dir = Path(root), Path(run_dir), Path(banks_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    banks_dir.mkdir(parents=True, exist_ok=True)

    banner = f"=== {condition}/{name} | backbone={poc.backbone} | cfg={cfg}"
    print(banner)

    sub = manifest[(manifest.condition == condition) & manifest.in_poc].copy()
    buckets = intake.split_rows(manifest, condition, crop_rects if cfg["crop"] else None)
    gray_excluded = None
    if poc.gray_split == "tag":
        additions, buckets["gray"], gray_excluded = intake.split_gray_by_tag(buckets["gray"])
        buckets["train"] = pd.concat([buckets["train"], additions], ignore_index=True)
        print(f"gray-split 'tag': {len(additions)} acceptable gray rows joined training, "
              f"{len(buckets['gray'])} held out for the contamination diagnostic, "
              f"{len(gray_excluded)} real-defect rows excluded")
        if len(gray_excluded):
            defects = ", ".join(sorted(gray_excluded.defect.astype(str).unique()))
            print(f"data-QA finding: {len(gray_excluded)} gray-zone row(s) are real-defect "
                  f"images ({defects}) — excluded from both sides: "
                  f"{', '.join(gray_excluded.rel_path)}")
    train_rows = buckets["train"]

    extractor = PatchFeatureExtractor(poc.backbone, tuple(cfg["layers"])).to(DEVICE).eval()
    rot_stats = {"requested": bool(cfg["rotation"])}
    if cfg["rotation"]:
        rot_ok = sub.rot_ok.astype(bool)
        rot_stats.update(n_aligned=int(rot_ok.sum()), n_fallback=int((~rot_ok).sum()))
        print(f"rotation register: {rot_stats['n_aligned']}/{len(sub)} images aligned | "
              f"{rot_stats['n_fallback']} fallback -> angle 0 (flagged in manifest)")
        if rot_stats["n_aligned"] == 0:
            print("WARNING: no image has a valid bolt-hole angle — this condition may have no "
                  "alignment reference (e.g. non_forate); every image is scored unaligned. "
                  "Drop 'rotation' from the design entry for such conditions.")
    recipe = bank_recipe_for(condition, cfg, crop_rects, poc)
    bp = bank_path(banks_dir, condition, name, train_rows.rel_path.tolist(), recipe)
    with open(run_dir / "config.json", "w") as f:
        json.dump({"condition": condition, "cfg_name": name, "config": cfg, "poc": asdict(poc),
                   "force_refit": force_refit, "bank": bp.name, "recipe": recipe,
                   "pipeline_version": framing.PIPELINE_VERSION, "rotation_register": rot_stats},
                  f, indent=2, default=str)

    recs = {}
    S = cfg["input_size"]
    if not cfg["crop"]:
        for df_ in buckets.values():
            df_.loc[:, ["crop_x", "crop_y", "crop_w"]] = np.nan

    if bp.exists() and not force_refit:
        bank = load_bank(bp, expected_recipe=recipe)
    else:
        fit_loader = poc_image_loader(train_rows, S, root,
                                      rotation=bool(cfg["rotation"]),
                                      prep_variant=poc.prep_variant,
                                      layers=tuple(cfg["layers"]))
        bank = MemoryBank().fit(extractor, fit_loader, recipe=recipe,
                                stream_cache_dir=banks_dir)
        save_bank(bank, bp)

    for bucket in ("val", "test", "gray"):
        recs[bucket] = score_rows(buckets[bucket], root, extractor, bank, cfg, poc)

    out_rows = []
    for bucket, bucket_recs in recs.items():
        for r in bucket_recs:
            row = r["row"]
            out_rows.append({"condition": condition, "config": name, "bucket": bucket,
                             "subset": row.subset, "split": row.split, "defect": row.defect,
                             "rel_path": row.rel_path, "score": r["score"],
                             "latency_ms": r["latency_ms"]})
    res = pd.DataFrame(out_rows)
    res.to_csv(run_dir / "scores.csv", index=False)

    # Per-run score-distribution figure (validation-good vs scrap, dashed
    # operating threshold): the panel the notebooks plot by hand, saved as a
    # run artifact. Built from the already-scored records — zero extra
    # forwards; the gray bucket is neither pool, so it never distorts the
    # panel. Rescoring runs get their own PNG at their own pool (the night's
    # I/J blocks share config names but not run dirs).
    fig = plots.score_distributions([(f"{condition}/{name}", res)],
                                    fpr_target=poc.fpr_target)
    fig.savefig(run_dir / "score_distributions.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Good-score tails (spec "Tail metrics"): train-good scored post-fit
    # through the same seam (one extra pass over the train set — accepted
    # cost), validation-good already a by-product of threshold setting. The
    # train scores stay out of scores.csv/res — the tail lives in metrics.json.
    # Keys from the shared evaluation constants, never re-spelled here.
    train_good = score_rows(train_rows, root, extractor, bank, cfg, poc)
    train_stats = tail_metrics([r["score"] for r in train_good])
    tail = {key: train_stats[stat]
            for key, stat in zip(TRAIN_GOOD_TAILS, TAIL_STATS)}
    val_stats = tail_metrics(val_good_scores(res))
    tail.update({key: val_stats[stat] for key, stat in zip(VAL_GOOD_TAILS, TAIL_STATS)})

    if keep_maps and recs.get("test"):
        test_recs = recs["test"]
        if len(test_recs) > keep_maps:
            rng = random.Random(42)
            test_recs = [test_recs[i] for i in sorted(rng.sample(range(len(test_recs)), keep_maps))]
        good_recs = sorted(recs.get("val") or [], key=lambda r: r["score"], reverse=True)[:GOOD_MAPS_TOP_N]
        map_recs = test_recs + good_recs
        np.savez_compressed(run_dir / "maps.npz",
                            **{f"map_{i:03d}": r["cmap"].astype(np.float16)
                               for i, r in enumerate(map_recs)})
        with open(run_dir / "maps_index.json", "w") as f:
            json.dump([r["row"].rel_path for r in map_recs], f)

    metrics = {"condition": condition, "config": name, **evaluate_run(res, poc.fpr_target),
               **tail}
    if poc.gray_split == "tag":
        # The holdout's own summary section — diagnostic only (the gray rows
        # are neither val-good negatives nor scrap positives, so they never
        # enter evaluate_run), its per-image scores in scores.csv under
        # bucket=gray; the excluded real-defect rows were never scored, so
        # their identities live only here.
        holdout = [r["score"] for r in recs["gray"]]
        stats = (tail_metrics(holdout) if holdout
                 else {"p95": None, "p99": None, "max": None})
        metrics["gray_holdout"] = {"n": len(holdout), **stats}
        metrics["gray_excluded"] = {"n": len(gray_excluded),
                                    "defects": sorted(gray_excluded.defect.astype(str).unique()),
                                    "paths": list(gray_excluded.rel_path)}
        print(f"gray holdout (diagnostic only, outside go/no-go): n={metrics['gray_holdout']['n']} | "
              f"p95 {stats['p95']} | p99 {stats['p99']} | max {stats['max']}")
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    lat = res.latency_ms.dropna()
    if len(lat):
        print(f"images scored: {len(res)} | median latency {lat.median():.0f} ms | p95 {lat.quantile(0.95):.0f} ms")
    return res
