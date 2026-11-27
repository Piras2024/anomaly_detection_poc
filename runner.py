#!/usr/bin/env python3
"""Experiment runner for the PatchCore POC (POC §5 experiment matrix).

One `run()` call executes a single (condition, config) experiment end to end:
split rows -> memory bank (cached) -> score the val/test/gray row sets through
the scoring seam -> per-run artifacts. Study constants live in `PocConfig`;
experiment parameters come in fully specified via the design (no presets, no
defaults: an empty design runs nothing); nothing is read from notebook globals.
The coreset mode (fps | sequential) with its size/epoch cap is a study
constant, not a design key: sweep it by passing modified PocConfigs. Tiled
experiments in sequential mode fail loudly (not implemented) before fitting.

Artifacts (per run dir poc_output/runs/{stamp}_{condition}_{config}/):
  config.json   resolved config: design entry + PocConfig + bank recipe
                (+ tile_overlap_px when the entry is a tiling one,
                + rotation_register stats)
  scores.csv    per-image condition/config/bucket/subset/defect/score/latency
  metrics.json  evaluate_run() output (threshold, FPR, AUROC, recall, latency)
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
import torch
from tqdm.auto import tqdm

from evaluation import evaluate_run
import framing
from framing import crop_of
from patchcore import (
    DEVICE,
    MemoryBank,
    PatchFeatureExtractor,
    bank_recipe,
    default_pool_max,
    finalize_pool,
    load_bank,
    poc_image_loader,
    pool_cap,
    save_bank,
    set_seed,  # noqa: F401 -- re-exported: the notebook calls runner.set_seed
)
from preprocessing import load_frame
from scoring import score_rows
from tiling import (
    make_tile_tensor,
    tile_keeps,
    tile_positions,
)

CANVAS_DOWNSAMPLE = 4  # maps.npz stores the tiled canvas at this downsample factor
GOOD_MAPS_TOP_N = 20  # maps.npz also keeps the top-N val-good maps (worst false positives)


@dataclass
class PocConfig:
    """Study-level constants (POC §4/§6). Splits themselves are baked into the
    dataset/ tree by prepare_dataset.py (val_fraction there is informational)."""
    fpr_target: float = 0.02       # go/no-go: FPR <= 2% on validation-good
    coreset_mode: str = "fps"      # fps (pool + farthest-point) | sequential (streaming builder)
    coreset_size: int = 4096       # sequential: absolute bank size (dense |M|^2 fp32 distance matrix)
    coreset_epochs: int = 5        # sequential: epoch cap (early stop on a zero-replacement epoch)
    coreset_ratio: float = 0.1     # fps: coreset 0.1 of the pool
    val_fraction: float = 0.2      # 80% good -> memory bank, 20% -> validation-good
    crop_margin_px: int = 220      # Lever 0 margin: jitter + defect radius at piece border
    crop_mode: str = "auto"        # auto | fixed | content
    backbone: str = "wide_resnet50_2"
    score_sigma: float = 4.0       # gaussian smoothing of the anomaly map (px at model input)
    score_pool: str = "max"        # image score from the global map: max | topk | p99 (robustness to single-patch noise)
    score_topk: int = 100          # topk pool: mean of the k hottest map pixels (defect-scale area)
    tile_topk: int = 3             # image score = mean of top-k tile scores (tiling config)
    tile_pad_px: int = 100         # piece-bbox pad for tile filtering (tiling config)
    contact_sheet_n: int = 50      # heatmap contact sheet size (study: ~50 sampled scraps)
    pool_max_gpu: int = 500_000    # fps: patch-pool RAM guards
    pool_max_cpu: int = 100_000
    vram_fraction: float = 0.45    # fps: GPU pool guard, fraction of total VRAM for the pool


CORESET_MODES = ("fps", "sequential")


def check_coreset_mode(name, cfg, poc):
    """Fail loudly before any fitting work when the study's coreset mode can't
    serve this experiment: an unknown mode, or a tiled experiment in
    sequential mode (the tiled loop does not feed the sequential builder yet —
    never a silent FPS fallback masquerading as sequential)."""
    if poc.coreset_mode not in CORESET_MODES:
        raise ValueError(f"unknown coreset_mode {poc.coreset_mode!r} (allowed: {list(CORESET_MODES)})")
    if cfg.get("tiling") and poc.coreset_mode == "sequential":
        raise NotImplementedError(
            f"{name}: tiled experiments do not support coreset_mode='sequential' yet — "
            "use coreset_mode='fps' for tiling entries")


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
    identical parameters reuses the cached bank). Tiling entries report their
    derived overlap (tile_size - tile_stride) in the banner and in the run's
    config.json. runs_dir defaults to {root}/poc_output/runs. The study's
    coreset mode is checked against every entry before any run dir exists.
    """
    runs = validate_design(design)
    if not runs:
        print("no experiments in design")
        return {}
    poc = poc or PocConfig()
    for name, cfg in runs:
        check_coreset_mode(name, cfg, poc)
    runs_dir = Path(runs_dir) if runs_dir else Path(root) / "poc_output" / "runs"
    results = {}
    for name, cfg in runs:
        run_dir = new_run_dir(runs_dir, condition, name)
        results[(condition, name)] = run(
            condition, name, cfg, manifest, crop_rects,
            root=root, run_dir=run_dir, banks_dir=banks_dir,
            poc=poc, force_refit=force_refit, keep_maps=keep_maps)
    return results


def run(condition, name, cfg, manifest, crop_rects, root, run_dir, banks_dir,
        poc=None, force_refit=False, keep_maps=None):
    """Run one (condition, name) experiment from a fully-specified cfg (a
    design entry as accepted by run_design, minus its 'name' key); returns the
    scores DataFrame.

    manifest must be the framing-augmented one (framing.ensure output).
    """
    poc = poc or PocConfig()
    check_coreset_mode(name, cfg, poc)
    keep_maps = poc.contact_sheet_n if keep_maps is None else keep_maps
    root, run_dir, banks_dir = Path(root), Path(run_dir), Path(banks_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    banks_dir.mkdir(parents=True, exist_ok=True)

    overlap = cfg["tile_size"] - cfg["tile_stride"] if cfg.get("tiling") else None
    banner = f"=== {condition}/{name} | backbone={poc.backbone} | cfg={cfg}"
    if overlap is not None:
        banner += f" | tile overlap {overlap} px"
    print(banner)

    sub = manifest[(manifest.condition == condition) & manifest.in_poc].copy()
    train_rows = sub[(sub.subset == "good") & (sub.split == "train") & ~sub.frame_clipped].copy()
    val_rows = sub[(sub.subset == "good") & (sub.split == "val")].copy()
    test_rows = sub[sub.subset == "scrap"].copy()
    gray_rows = sub[sub.split == "gray"].copy()

    pool_max = default_pool_max(poc.pool_max_gpu, poc.pool_max_cpu)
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
    rect = crop_rects.get(condition)
    crop_side = int(rect["w"]) if cfg["crop"] and rect is not None and rect["mode"] == "fixed" else None
    tiling = bool(cfg["tiling"])
    recipe = bank_recipe(
        poc.backbone, list(cfg["layers"]), tiling,
        rotation=False if tiling else bool(cfg["rotation"]),
        input_size=None if tiling else cfg["input_size"],
        tile_size=cfg["tile_size"] if tiling else None,
        tile_stride=cfg["tile_stride"] if tiling else None,
        crop_mode=poc.crop_mode, crop_margin_px=poc.crop_margin_px, crop_side=crop_side,
        tile_pad_px=poc.tile_pad_px if tiling else None,
        coreset_mode=poc.coreset_mode, coreset_size=poc.coreset_size,
        coreset_epochs=poc.coreset_epochs,
        coreset_ratio=poc.coreset_ratio, pool_seed=0,
        pool_max_gpu=poc.pool_max_gpu, pool_max_cpu=poc.pool_max_cpu,
        vram_fraction=poc.vram_fraction)
    bp = bank_path(banks_dir, condition, name, train_rows.rel_path.tolist(), recipe)
    with open(run_dir / "config.json", "w") as f:
        json.dump({"condition": condition, "cfg_name": name, "config": cfg, "poc": asdict(poc),
                   "force_refit": force_refit, "bank": bp.name, "recipe": recipe,
                   "pipeline_version": framing.PIPELINE_VERSION, "rotation_register": rot_stats,
                   **({"tile_overlap_px": overlap} if overlap is not None else {})},
                  f, indent=2, default=str)

    recs = {}
    if cfg.get("tiling"):
        if bp.exists() and not force_refit:
            bank = load_bank(bp, expected_recipe=recipe)
        else:
            bank = MemoryBank()
            pool_feats, pool_budget = [], None
            rng = np.random.default_rng(recipe["pool_seed"])
            for _, row in tqdm(list(train_rows.iterrows()), desc="train tiles", leave=False):
                crop = crop_of(row) if cfg["crop"] else None
                img = load_frame(root / row.rel_path, row, rotation=False,
                                 crop=bool(cfg["crop"]))
                ts, stride = cfg["tile_size"], cfg["tile_stride"]
                ys, xs = tile_positions(*img.shape, ts, stride)
                ox, oy = (int(row.crop_x), int(row.crop_y)) if crop else (0, 0)
                tiles = [(ty, tx, img[ty:ty + ts, tx:tx + ts]) for ty in ys for tx in xs
                         if tile_keeps(row, ty, tx, ts, ox, oy, pad_px=poc.tile_pad_px)]
                if not tiles:
                    tiles = [(ty, tx, img[ty:ty + ts, tx:tx + ts]) for ty in ys for tx in xs]
                n_tiles_est = max(1, len(ys) * len(xs))
                for i in range(0, len(tiles), 8):
                    batch = torch.cat([make_tile_tensor(t[2]) for t in tiles[i:i + 8]]).to(DEVICE)
                    f = extractor(batch)
                    if pool_budget is None:
                        pool_budget = pool_cap(f.shape[1], pool_max, vram_fraction=poc.vram_fraction)
                    k = max(1, min(ts * ts // 64, pool_budget // max(1, len(train_rows) * n_tiles_est)))
                    for j in range(f.shape[0]):
                        fm = f[j].permute(1, 2, 0).reshape(-1, f.shape[1])
                        idx = rng.choice(fm.shape[0], size=min(k, fm.shape[0]), replace=False)
                        pool_feats.append(fm[idx].cpu().numpy())
            bank.bank, bank.meta = finalize_pool(pool_feats, recipe, pool_budget, DEVICE)
            save_bank(bank, bp)

        for bucket, rows in [("val", val_rows), ("test", test_rows), ("gray", gray_rows)]:
            recs[bucket] = score_rows(rows, root, extractor, bank, cfg, poc)
    else:
        S = cfg["input_size"]
        for df_ in (train_rows, val_rows, test_rows, gray_rows):
            if cfg["crop"]:
                rect = crop_rects.get(condition)
                unmeasured = df_.crop_w.isna()
                if rect is not None and rect["mode"] == "fixed":
                    df_.loc[unmeasured, ["crop_x", "crop_y", "crop_w"]] = [rect["x"], rect["y"], rect["w"]]
                assert not df_.crop_w.isna().any(), "missing crop rects — rerun framing.ensure"
            else:
                df_.loc[:, ["crop_x", "crop_y", "crop_w"]] = np.nan

        if bp.exists() and not force_refit:
            bank = load_bank(bp, expected_recipe=recipe)
        else:
            fit_loader = poc_image_loader(train_rows, S, root,
                                          rotation=bool(cfg["rotation"]))
            bank = MemoryBank().fit(extractor, fit_loader, recipe=recipe,
                                    pool_max=pool_max)
            save_bank(bank, bp)

        for bucket, rows in [("val", val_rows), ("test", test_rows), ("gray", gray_rows)]:
            recs[bucket] = score_rows(rows, root, extractor, bank, cfg, poc)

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

    if keep_maps and recs.get("test"):
        test_recs = recs["test"]
        if len(test_recs) > keep_maps:
            rng = random.Random(42)
            test_recs = [test_recs[i] for i in sorted(rng.sample(range(len(test_recs)), keep_maps))]
        good_recs = sorted(recs.get("val") or [], key=lambda r: r["score"], reverse=True)[:GOOD_MAPS_TOP_N]
        map_recs = test_recs + good_recs
        # The seam returns maps at native/working resolution; tiled runs store
        # the canvas downsampled by CANVAS_DOWNSAMPLE, global runs the full
        # working-resolution map.
        np.savez_compressed(run_dir / "maps.npz",
                            **{f"map_{i:03d}":
                               (r["cmap"][::CANVAS_DOWNSAMPLE, ::CANVAS_DOWNSAMPLE]
                                if tiling else r["cmap"]).astype(np.float16)
                               for i, r in enumerate(map_recs)})
        with open(run_dir / "maps_index.json", "w") as f:
            json.dump([r["row"].rel_path for r in map_recs], f)

    metrics = {"condition": condition, "config": name, **evaluate_run(res, poc.fpr_target)}
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    lat = res.latency_ms.dropna()
    if len(lat):
        print(f"images scored: {len(res)} | median latency {lat.median():.0f} ms | p95 {lat.quantile(0.95):.0f} ms")
    return res
