#!/usr/bin/env python3
"""Experiment runner for the PatchCore POC (POC §5 experiment matrix).

One `run()` call executes a single (condition, config) experiment end to end:
split rows -> memory bank (cached) -> score val/test/gray buckets -> per-run
artifacts. All knobs live in `PocConfig` + the EXPERIMENTS matrix; nothing is
read from notebook globals.

Artifacts (per run dir poc_output/runs/{stamp}_{condition}_{config}/):
  config.json   resolved config: EXPERIMENTS entry + overrides + PocConfig
  scores.csv    per-image condition/config/bucket/subset/defect/score/latency
  metrics.json  evaluate_run() output (threshold, FPR, AUROC, recall, latency)
  maps.npz(+_index.json)  deterministic sample of test anomaly maps
Banks are cached across runs in poc_output/banks/, keyed by
bank_{condition}_{config}_{hash8}.pt where the hash covers the resolved
config, backbone, coreset ratio and the training file list — changed knobs or
splits produce a new key automatically, so stale banks can't be reused.
`load_bank` additionally validates backbone/layers/tiling metadata.

Latency rule (unified for tiling and global configs): model forward + k-NN
scoring + map aggregation only; PNG decode/crop/resize/tensor prep excluded;
the first scored image (or batch) is warmup (NaN latency).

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
import torch.nn.functional as F
from scipy import ndimage
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from patchcore import (DEVICE, MemoryBank, PatchFeatureExtractor, PocImageDataset,
                       default_pool_max, greedy_coreset, load_bank, pool_cap,
                       save_bank, set_seed)
from framing import crop_of
from tiling import load_gray, make_tile_tensor, score_image_tiled, tile_keeps, tile_positions
from evaluation import evaluate_run

EXPERIMENTS = {
    "c1": dict(input_size=448, layers=("layer2", "layer3"), crop=False, tiling=False),
    "c2": dict(input_size=768, layers=("layer2", "layer3"), crop=False, tiling=False),
    "c3": dict(input_size=768, layers=("layer1", "layer2"), crop=False, tiling=False),
    "c4": dict(layers=("layer2", "layer3"), tiling=True, tile_size=512, tile_stride=384, crop=True),
    "c5": dict(input_size=768, layers=("layer2", "layer3"), crop=True,  tiling=False),
    "c6": dict(input_size=768, layers=("layer1", "layer2"), crop=True,  tiling=False),
}


@dataclass
class PocConfig:
    """Study-level constants (POC §4/§6). Splits themselves are baked into the
    dataset/ tree by prepare_dataset.py (val_fraction there is informational)."""
    fpr_target: float = 0.02       # go/no-go: FPR <= 2% on validation-good
    coreset_ratio: float = 0.1     # study: coreset 0.1
    val_fraction: float = 0.2      # 80% good -> memory bank, 20% -> validation-good
    crop_margin_px: int = 220      # Lever 0 margin: jitter + defect radius at piece border
    crop_mode: str = "auto"        # auto | fixed | content
    backbone: str = "wide_resnet50_2"
    score_sigma: float = 4.0       # gaussian smoothing of the anomaly map (px at model input)
    tile_topk: int = 3             # image score = mean of top-k tile scores (tiling config)
    tile_pad_px: int = 100         # piece-bbox pad for tile filtering (tiling config)
    contact_sheet_n: int = 50      # heatmap contact sheet size (study: ~50 sampled scraps)
    pool_max_gpu: int = 500_000    # patch-pool RAM guards
    pool_max_cpu: int = 100_000


def find_root():
    """Walk up from cwd until the dataset/ tree (created by prepare_dataset.py)."""
    p = Path.cwd()
    while p != p.parent and not (p / "dataset").exists():
        p = p.parent
    assert (p / "dataset").exists(), "dataset/ tree not found — run prepare_dataset.py first"
    return p


def new_run_dir(runs_dir, condition, cfg_name):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    d = Path(runs_dir) / f"{stamp}_{condition}_{cfg_name}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def bank_path(banks_dir, condition, cfg_name, cfg, poc, train_rel_paths):
    """Cache path keyed by everything the bank depends on (config, backbone,
    coreset ratio, pool caps, training file list)."""
    payload = json.dumps([condition, cfg_name, cfg, poc.backbone, poc.coreset_ratio,
                          poc.pool_max_gpu, poc.pool_max_cpu, sorted(train_rel_paths)],
                         sort_keys=True, default=str)
    h = hashlib.sha256(payload.encode()).hexdigest()[:8]
    return Path(banks_dir) / f"bank_{condition}_{cfg_name}_{h}.pt"


def migrate_banks(manifest, root, poc=None, old_banks_dir=None, banks_dir=None, dry_run=False):
    """One-time import of the flat banks written by the exploratory notebook
    (poc_output/bank_{condition}_{cfg}.pt) into the hash-keyed banks/ layout
    used by run(), upgrading their metadata (the old banks predate the
    backbone/tiling fields that load_bank validates).

    Only bank tensors are migrated — scores/maps stay where they are and are
    not needed. Requires a framing-augmented manifest (bank keys include the
    train file list). Idempotent: already-migrated or unknown files are
    skipped.

    Verification (recommended): rerun one migrated config (e.g. c1) and
    compare its scores.csv score column with the old
    poc_output/scores_{tag}.csv — identical scores prove the old bank matches
    the current pipeline; any difference means that bank was stale (fit before
    the registration/bank-size change): delete the migrated file and refit
    with force_refit=True. Configs whose old scores are missing (e.g. c4) have
    no such proof — prefer refitting them.
    """
    poc = poc or PocConfig()
    root = Path(root)
    old_banks_dir = Path(old_banks_dir) if old_banks_dir else root / "poc_output"
    banks_dir = Path(banks_dir) if banks_dir else old_banks_dir / "banks"
    banks_dir.mkdir(parents=True, exist_ok=True)

    train_lists = {}
    for cond in manifest.condition.unique():
        sub = manifest[(manifest.condition == cond) & manifest.in_poc]
        rows = sub[(sub.subset == "good") & (sub.split == "train") & ~sub.frame_clipped]
        train_lists[cond] = sorted(rows.rel_path.tolist())

    moved = []
    for old in sorted(old_banks_dir.glob("bank_*.pt")):
        cond, cfg_name = old.stem[len("bank_"):].rsplit("_", 1)
        if cond not in train_lists or cfg_name not in EXPERIMENTS:
            print("skip (unknown name):", old.name)
            continue
        cfg = EXPERIMENTS[cfg_name]
        old_meta = torch.load(old, map_location="cpu").get("meta", {})
        if cfg.get("tiling") and not old_meta.get("tiles"):
            print(f"skip (meta not a tiling bank): {old.name}")
            continue
        if not cfg.get("tiling"):
            if "layers" not in old_meta:
                print(f"skip (meta missing layers): {old.name}")
                continue
            if list(old_meta["layers"]) != list(tuple(cfg["layers"])):
                print(f"skip (layers mismatch {old_meta['layers']} vs {list(cfg['layers'])}): {old.name}")
                continue
        bp = bank_path(banks_dir, cond, cfg_name, cfg, poc, train_lists[cond])
        if bp.exists():
            print("skip (already migrated):", old.name)
            continue
        new_meta = dict(pool_patches=old_meta.get("pool_patches"),
                        bank_patches=old_meta.get("bank_patches"),
                        ratio=old_meta.get("ratio", poc.coreset_ratio),
                        layers=list(old_meta["layers"]) if "layers" in old_meta else list(tuple(cfg["layers"])),
                        backbone=poc.backbone, tiling=bool(cfg.get("tiling")))
        if cfg.get("tiling"):
            new_meta.update(tile_size=cfg["tile_size"], tile_stride=cfg["tile_stride"])
        else:
            new_meta.update(input_size=cfg["input_size"])
        if not dry_run:
            torch.save({"bank": torch.load(old, map_location="cpu")["bank"], "meta": new_meta}, bp)
        moved.append((old.name, bp.name))
        print(f"{'dry-run: ' if dry_run else ''}migrated {old.name} -> {bp.name}")
    if not moved:
        print("nothing to migrate")
    return moved


def run(condition, cfg_name, manifest, crop_rects, root, run_dir, banks_dir,
        poc=None, overrides=None, force_refit=False, keep_maps=None):
    """Run one (condition, cfg_name) experiment; returns the scores DataFrame.

    manifest must be the framing-augmented one (framing.ensure output).
    overrides, when given, are merged on top of EXPERIMENTS[cfg_name] (a
    changed override changes the bank hash automatically).
    """
    poc = poc or PocConfig()
    keep_maps = poc.contact_sheet_n if keep_maps is None else keep_maps
    root, run_dir, banks_dir = Path(root), Path(run_dir), Path(banks_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    banks_dir.mkdir(parents=True, exist_ok=True)

    cfg = {**EXPERIMENTS[cfg_name], **(overrides or {})}
    print(f"=== {condition}/{cfg_name} | backbone={poc.backbone} | cfg={cfg}")

    sub = manifest[(manifest.condition == condition) & manifest.in_poc].copy()
    train_rows = sub[(sub.subset == "good") & (sub.split == "train") & ~sub.frame_clipped].copy()
    val_rows = sub[(sub.subset == "good") & (sub.split == "val")].copy()
    test_rows = sub[sub.subset == "scrap"].copy()
    gray_rows = sub[sub.split == "gray"].copy()

    pool_max = default_pool_max(poc.pool_max_gpu, poc.pool_max_cpu)
    extractor = PatchFeatureExtractor(poc.backbone, tuple(cfg["layers"])).to(DEVICE).eval()
    expected_meta = dict(backbone=poc.backbone, layers=list(tuple(cfg["layers"])),
                         tiling=bool(cfg.get("tiling")))
    bp = bank_path(banks_dir, condition, cfg_name, cfg, poc, train_rows.rel_path.tolist())
    json.dump(dict(condition=condition, cfg_name=cfg_name, config=cfg, poc=asdict(poc),
                   overrides=overrides or {}, force_refit=force_refit, bank=bp.name),
              open(run_dir / "config.json", "w"), indent=2, default=str)

    recs = {}
    if cfg.get("tiling"):
        if bp.exists() and not force_refit:
            bank = load_bank(bp, expected_meta=expected_meta)
        else:
            bank = MemoryBank()
            pool_feats, pool_budget = [], None
            rng = np.random.default_rng(0)
            for _, row in tqdm(list(train_rows.iterrows()), desc="train tiles", leave=False):
                crop = crop_of(row) if cfg["crop"] else None
                img = load_gray(root / row.rel_path, crop)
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
                        pool_budget = pool_cap(f.shape[1], pool_max)
                    k = max(1, min(ts * ts // 64, pool_budget // max(1, len(train_rows) * n_tiles_est)))
                    for j in range(f.shape[0]):
                        fm = f[j].permute(1, 2, 0).reshape(-1, f.shape[1])
                        idx = rng.choice(fm.shape[0], size=min(k, fm.shape[0]), replace=False)
                        pool_feats.append(fm[idx].cpu().numpy())
            if DEVICE.type == "cuda" and pool_feats:
                torch.cuda.empty_cache()
            pool = torch.from_numpy(np.concatenate(pool_feats)[:pool_budget].astype(np.float32)).to(DEVICE)
            bank.bank = greedy_coreset(pool, ratio=poc.coreset_ratio)
            bank.meta = dict(pool_patches=int(pool.shape[0]), bank_patches=int(bank.bank.shape[0]),
                             ratio=poc.coreset_ratio, pool_seed=0, backbone=poc.backbone,
                             layers=list(tuple(cfg["layers"])), tiling=True,
                             tile_size=cfg["tile_size"], tile_stride=cfg["tile_stride"])
            print("memory bank:", bank.meta)
            save_bank(bank, bp)

        for bucket, rows in [("val", val_rows), ("test", test_rows), ("gray", gray_rows)]:
            out = []
            for k_img, (_, row) in enumerate(tqdm(list(rows.iterrows()), desc=f"scoring {bucket}", leave=False)):
                crop = crop_of(row) if cfg["crop"] else None
                score, canvas, lat_ms = score_image_tiled(
                    extractor, bank, root / row.rel_path, cfg, crop=crop,
                    row=row if crop else None, tile_topk=poc.tile_topk,
                    pad_px=poc.tile_pad_px, score_sigma=poc.score_sigma)
                out.append(dict(row=row, score=score,
                                latency_ms=np.nan if k_img == 0 else lat_ms,
                                cmap=canvas[::4, ::4]))
            recs[bucket] = out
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

        def loader(rows):
            return DataLoader(PocImageDataset(rows, S, root), batch_size=8, num_workers=0, shuffle=False)

        if bp.exists() and not force_refit:
            bank = load_bank(bp, expected_meta=expected_meta)
        else:
            bank = MemoryBank().fit(extractor, loader(train_rows), coreset_ratio=poc.coreset_ratio,
                                    pool_max=pool_max, extra_meta=dict(tiling=False, input_size=S))
            save_bank(bank, bp)

        for bucket, rows in [("val", val_rows), ("test", test_rows), ("gray", gray_rows)]:
            out, seen = [], 0
            for x, idx in tqdm(loader(rows), desc=f"scoring {bucket}", leave=False):
                t0 = time.perf_counter()
                f = extractor(x.to(DEVICE))
                for j in range(f.shape[0]):
                    m = bank.score_image(f[j])
                    amap = F.interpolate(torch.from_numpy(m)[None, None], size=(S, S),
                                         mode="bilinear", align_corners=False)[0, 0].numpy()
                    amap = ndimage.gaussian_filter(amap, poc.score_sigma)
                    r = rows.iloc[int(idx[j])]
                    out.append(dict(row=r, score=float(amap.max()), cmap=amap, latency_ms=np.nan))
                per = (time.perf_counter() - t0) / x.shape[0] * 1000.0
                if seen >= 1:
                    for rec in out[-x.shape[0]:]:
                        rec["latency_ms"] = per
                seen += 1
            recs[bucket] = out

    out_rows = []
    for bucket, bucket_recs in recs.items():
        for r in bucket_recs:
            row = r["row"]
            out_rows.append(dict(condition=condition, config=cfg_name, bucket=bucket,
                                 subset=row.subset, split=row.split, defect=row.defect,
                                 rel_path=row.rel_path, score=r["score"],
                                 latency_ms=r["latency_ms"]))
    res = pd.DataFrame(out_rows)
    res.to_csv(run_dir / "scores.csv", index=False)

    if keep_maps and recs.get("test"):
        test_recs = recs["test"]
        if len(test_recs) > keep_maps:
            rng = random.Random(42)
            test_recs = [test_recs[i] for i in sorted(rng.sample(range(len(test_recs)), keep_maps))]
        np.savez_compressed(run_dir / "maps.npz",
                            **{f"map_{i:03d}": r["cmap"].astype(np.float16) for i, r in enumerate(test_recs)})
        json.dump([r["row"].rel_path for r in test_recs], open(run_dir / "maps_index.json", "w"))

    metrics = dict(condition=condition, config=cfg_name, **evaluate_run(res, poc.fpr_target))
    json.dump(metrics, open(run_dir / "metrics.json", "w"), indent=2)

    lat = res.latency_ms.dropna()
    if len(lat):
        print(f"images scored: {len(res)} | median latency {lat.median():.0f} ms | p95 {lat.quantile(0.95):.0f} ms")
    return res
