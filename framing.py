#!/usr/bin/env python3
"""Piece-framing analysis for the Area1 PatchCore POC (study §3.3 Lever 0, §8 steps 1-2).

Measures every in-POC image: piece bbox via Otsu threshold + largest connected
component, frame-clipped flag (content bbox touching the frame border ->
positioning error, excluded from training-good, reported to QA). From the
per-condition distributions it derives the fixed crop rectangle (mode "fixed")
or falls back to content-aware per-image crops (mode "content"):

    crop side = 2 * (p99 radius + margin)   centered on the median piece center

Each image's rectangle is centered on its own measured piece center
(per-image registration -> hole/rim positions align across images), stored in
the manifest as crop_x / crop_y / crop_w and applied identically at train and
inference time.

`ensure()` caches the expensive per-image measurement to a CSV: pass
force_remeasure=True (or delete the file) to measure again. Crop rectangles
are recomputed from the cached bboxes on every call, so margin/mode knobs take
effect without remeasuring.

Import-safe: no module-level side effects, no notebook state.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from tqdm.auto import tqdm

FRAME_W, FRAME_H = 2592, 1944


def otsu_threshold(gray):
    """Otsu threshold from the 256-bin histogram."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    w0 = np.cumsum(hist)
    w1 = gray.size - w0
    m0 = np.cumsum(hist * np.arange(256))
    mT = m0[-1]
    mu0 = m0 / np.maximum(w0, 1e-9)
    mu1 = (mT - m0) / np.maximum(w1, 1e-9)
    vb = np.where((w0 > 0) & (w1 > 0), w0 * w1 * (mu0 - mu1) ** 2, 0.0)
    return int(np.argmax(vb))


def content_bbox(img, downscale=4, border_tol_px=4):
    """Bounding box of the largest bright component; flips polarity if the
    background dominates. Returns (x0, y0, x1, y1, frame_clipped) or None."""
    small = img[::downscale, ::downscale]
    mask = small > otsu_threshold(small)
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    if border.mean() > 0.5:
        mask = ~mask
    lab, n = ndimage.label(mask)
    if n == 0:
        return None
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    ys, xs = np.where(lab == sizes.argmax())
    x0, x1 = xs.min() * downscale, (xs.max() + 1) * downscale
    y0, y1 = ys.min() * downscale, (ys.max() + 1) * downscale
    H, W = img.shape
    clipped = x0 <= border_tol_px or y0 <= border_tol_px or x1 >= W - border_tol_px or y1 >= H - border_tol_px
    return int(x0), int(y0), int(x1), int(y1), bool(clipped)


def measure_bboxes(manifest, root, frame_w=FRAME_W, frame_h=FRAME_H, downscale=4):
    """Measure piece bboxes for all in-POC rows -> DataFrame indexed by
    manifest index with cx, cy, diameter, frame_clipped, bbox_x/y/d.

    Every in-POC row gets a row in the output; images where no piece is found
    keep NaN bboxes (they fall back to the condition-fixed crop)."""
    records = []
    sub = manifest[manifest.in_poc]
    for idx, r in tqdm(sub.iterrows(), total=len(sub), desc="content bbox"):
        rec = dict(idx=idx, rel_path=r.rel_path, condition=r.condition,
                   cx=np.nan, cy=np.nan, diameter=np.nan, frame_clipped=False)
        img = np.asarray(Image.open(Path(root) / r.rel_path).convert("L"))
        bb = content_bbox(img, downscale=downscale)
        if bb:
            x0, y0, x1, y1, clipped = bb
            rec.update(cx=(x0 + x1) / 2, cy=(y0 + y1) / 2,
                       diameter=max(x1 - x0, y1 - y0), frame_clipped=clipped)
        records.append(rec)
    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame(columns=["rel_path", "condition", "cx", "cy", "diameter",
                                     "frame_clipped", "bbox_x", "bbox_y", "bbox_d"])
    df = df.set_index("idx")
    df["bbox_x"] = df.cx - df.diameter / 2
    df["bbox_y"] = df.cy - df.diameter / 2
    df["bbox_d"] = df.diameter
    return df


def compute_crop_rects(bbox_df, crop_margin_px=220, crop_mode="auto",
                       frame_w=FRAME_W, frame_h=FRAME_H):
    """Per-condition crop rectangles from the measured (non-clipped) bboxes.

    mode: "fixed" always fixed | "auto" fixed iff p99 center offset fits the
    margin | "content" always content-aware (rect w=None)."""
    rects = {}
    for cond, g in bbox_df[~bbox_df.frame_clipped].groupby("condition"):
        off = np.hypot(g.cx - frame_w / 2, g.cy - frame_h / 2)
        jitter = float(off.quantile(0.99))
        radius = float((g.diameter / 2).quantile(0.99))
        cx_med, cy_med = float(g.cx.median()), float(g.cy.median())
        mode = "fixed" if (crop_mode == "fixed" or (crop_mode == "auto" and jitter <= crop_margin_px)) else "content"
        side = int(min(frame_w, 2 * (radius + crop_margin_px)))
        x0 = int(np.clip(cx_med - side / 2, 0, frame_w - side))
        y0 = int(np.clip(cy_med - side / 2, 0, frame_h - side))
        rects[cond] = dict(mode=mode, x=x0, y=y0, w=side if mode == "fixed" else None,
                           jitter_p99=round(jitter), radius_p99=round(radius),
                           margin=crop_margin_px)
    return rects


def crop_of(row):
    """(x, y, w) crop tuple for a manifest row, or None. Single accessor for
    the crop sentinel (NaN = no crop) used by dataset, tiling and runner."""
    w = getattr(row, "crop_w", np.nan)
    if pd.isna(w) or w <= 0:
        return None
    return int(row.crop_x), int(row.crop_y), int(w)


def ensure(manifest, root, out_csv, force_remeasure=False,
           crop_margin_px=220, crop_mode="auto",
           frame_w=FRAME_W, frame_h=FRAME_H):
    """Load (or measure + cache) the per-image bboxes and return
    (manifest, crop_rects) with framing columns applied to the manifest.

    The cache stores raw measurements keyed by rel_path; if the manifest
    changed underneath it, it is remeasured. crop_rects are always recomputed
    from the bboxes, so margin/mode changes apply without remeasuring.
    """
    root = Path(root)
    out_csv = Path(out_csv)
    bbox_df = None
    if out_csv.exists() and not force_remeasure:
        cached = pd.read_csv(out_csv)
        if list(cached.rel_path) == list(manifest[manifest.in_poc].rel_path):
            bbox_df = cached.set_index("idx")
            bbox_df["frame_clipped"] = bbox_df.frame_clipped.astype(bool)
        else:
            print(f"framing cache stale (manifest changed) — remeasuring")
    if bbox_df is None:
        bbox_df = measure_bboxes(manifest, root, frame_w=frame_w, frame_h=frame_h)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        bbox_df.to_csv(out_csv, index=True)
        print(f"bbox measurements -> {out_csv}")

    for cond, g in bbox_df.groupby("condition"):
        off = np.hypot(g.cx - frame_w / 2, g.cy - frame_h / 2)
        print(f"{cond}: n={len(g)} | diameter p50/p99 = {g.diameter.quantile([.5, .99]).round(0).tolist()} px | "
              f"center offset p50/p99 = {off.quantile([.5, .99]).round(0).tolist()} px | "
              f"frame_clipped = {int(g.frame_clipped.sum())}/{len(g)}")
    n_clipped = int(bbox_df.frame_clipped.sum())
    print(f"frame-clipped among measured: {n_clipped} — excluded from training-good, sent to gray-zone eval, report to QA")

    crop_rects = compute_crop_rects(bbox_df, crop_margin_px=crop_margin_px,
                                    crop_mode=crop_mode, frame_w=frame_w, frame_h=frame_h)
    for cond, rect in crop_rects.items():
        print(cond, rect)
    rects_json = out_csv.parent / "crop_rects.json"
    json.dump(crop_rects, open(rects_json, "w"), indent=2)

    manifest = manifest.copy()
    manifest["frame_clipped"] = manifest.index.map(bbox_df.frame_clipped).fillna(False).astype(bool)
    for col in ("bbox_x", "bbox_y", "bbox_d", "crop_x", "crop_y", "crop_w"):
        manifest[col] = np.nan
    for idx, r in bbox_df.iterrows():
        manifest.loc[idx, ["bbox_x", "bbox_y", "bbox_d"]] = [r.bbox_x, r.bbox_y, r.bbox_d]
        rect = crop_rects.get(r.condition)
        if rect is not None and rect["mode"] == "fixed" and pd.notna(r.cx):
            side = int(rect["w"])
            manifest.loc[idx, ["crop_x", "crop_y", "crop_w"]] = [
                int(np.clip(r.cx - side / 2, 0, frame_w - side)),
                int(np.clip(r.cy - side / 2, 0, frame_h - side)), side]
    for cond, rect in crop_rects.items():
        if rect["mode"] == "fixed":
            unmeasured = (manifest.condition == cond) & manifest.crop_w.isna()
            manifest.loc[unmeasured, ["crop_x", "crop_y", "crop_w"]] = [rect["x"], rect["y"], rect["w"]]
            if unmeasured.any():
                print(f"{cond}: {int(unmeasured.sum())} images without measured bbox -> fallback to condition-fixed crop")
    return manifest, crop_rects
