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

Rotation registration (canonical bolt-hole alignment): the same downscaled
pass detects the bolt holes (dark components, img < HOLE_GRAY_MAX, centroids
radius-filtered to [0.2R, 0.9R] — drops the center hole and rim shadow) and
derives per-image `rot_deg`, the PIL-rotate angle that canonicalizes the
4-hole fold phase to 0 (the holes are interchangeable, so folding modulo 90°
needs no hole-index matching). Cached as rot_deg / rot_n_holes / rot_ok next
to the bbox columns; rows without a valid angle (unmeasured bbox, < 3 usable
holes) get angle 0 and rot_ok=False, and the runner reports them as
fallbacks. `load_aligned(path, row)` applies the full-frame warp about the
measured piece center at prep time (excluded from the latency rule, like
decode/crop/resize).

`ensure()` caches the expensive per-image measurement to a CSV: pass
force_remeasure=True (or delete the file) to measure again. Crop rectangles
are recomputed from the cached bboxes on every call, so margin/mode knobs take
effect without remeasuring. Rotation angles are backfilled incrementally for
cached rows missing them (caches created before this pipeline change).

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

# Bump on any measurement/warp pipeline change: enters the bank-cache hash
# (runner.bank_path) so stale banks can never be reused after a framing fix.
PIPELINE_VERSION = 2

# Rotation registration (forate bolt circle: 4 identical, equally spaced holes
# -> C4 fold). non_forate parts have no off-center holes and always fall back
# to angle 0 (rot_ok False), which the runner reports.
ROT_FOLD_DEG = 90.0  # fold phase modulo 90° — holes are interchangeable
ROT_TRIM_DEG = 20.0  # two-pass trim: drop hole angles deviating more than this
ROT_MIN_HOLES = 3    # fewer usable holes -> no angle (fallback, flagged)
HOLE_MIN_AREA = 100  # min dark-component area in downscaled px² (1600 native at downscale=4)
HOLE_GRAY_MAX = 80   # "holes are the only dark elements" (same prior as the baseline cells)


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


def content_bbox(img, downscale=4, border_tol_px=4, small=None):
    """Bounding box of the largest bright component; flips polarity if the
    background dominates. Returns (x0, y0, x1, y1, frame_clipped) or None.
    `small` accepts a pre-downscaled image to avoid re-sampling."""
    if small is None:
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


def _circular_mean_deg(deg):
    return float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(deg))))))


def hole_centroids(small, cx, cy, radius, downscale=4):
    """Bolt-hole centroids in full-res coordinates, from the downscaled
    grayscale frame: dark components inside the piece disc (rr <= 0.95 R) with
    area >= HOLE_MIN_AREA, centroid radius in [0.2 R, 0.9 R] (drops the center
    hole and rim shadow). Returns a list of (x, y)."""
    cxs, cys, Rs = cx / downscale, cy / downscale, radius / downscale
    yy, xx = np.mgrid[0:small.shape[0], 0:small.shape[1]]
    rr = np.hypot(xx - cxs, yy - cys)
    dark = (small < HOLE_GRAY_MAX) & (rr <= 0.95 * Rs)
    lab, n = ndimage.label(dark)
    if n == 0:
        return []
    areas = np.bincount(lab.ravel())
    keep = [int(c) for c in np.nonzero(areas >= HOLE_MIN_AREA)[0] if c > 0]
    if not keep:
        return []
    out = []
    for cyd, cxd in ndimage.center_of_mass(dark, lab, keep):  # (y, x) per component
        if 0.2 * Rs <= np.hypot(cxd - cxs, cyd - cys) <= 0.9 * Rs:
            out.append((cxd * downscale, cyd * downscale))
    return out


def rotation_from_holes(small, cx, cy, radius, downscale=4, fold_deg=ROT_FOLD_DEG,
                        trim_deg=ROT_TRIM_DEG, min_holes=ROT_MIN_HOLES):
    """Canonical rotation angle from the bolt-hole layout.

    Hole angles beta about the measured center (y-down atan2 convention) are
    folded modulo fold_deg — with 4 interchangeable holes, aligning the folded
    phase to 0 aligns every hole — then averaged over two passes: a first
    circular mean, a trim of angles deviating more than trim_deg (a
    bave-deformed centroid must not drag the mean), then a final mean.
    Returns (rot_deg, n_holes): rot_deg is the PIL-rotate angle (CCW, applied
    by load_aligned about the piece center) that canonicalizes the fold phase;
    nan when fewer than min_holes holes survive (the row stays unaligned,
    rot_ok False)."""
    if not np.isfinite(cx) or not np.isfinite(radius) or radius <= 0:
        return float("nan"), 0
    cents = hole_centroids(small, cx, cy, radius, downscale=downscale)
    if len(cents) < min_holes:
        return float("nan"), len(cents)
    beta = np.degrees(np.arctan2([y - cy for _, y in cents], [x - cx for x, _ in cents]))
    # Circular means on a folded circle fail when the true phase sits near the
    # cut (values split across the wrap). Try both cuts (0 and fold_deg/2);
    # only a genuinely ambiguous layout survives neither.
    for shift in (0.0, fold_deg / 2):
        folded = np.mod(beta - shift, fold_deg)
        off = _circular_mean_deg(folded)
        dev = np.abs((folded - off + fold_deg / 2) % fold_deg - fold_deg / 2)
        good = folded[dev <= trim_deg]
        if len(good) >= min_holes:
            return float((_circular_mean_deg(good) + shift) % fold_deg), len(good)
    return float("nan"), len(cents)


def measure_bboxes(manifest, root, frame_w=FRAME_W, frame_h=FRAME_H, downscale=4):
    """Measure piece bboxes and rotation angles for all in-POC rows ->
    DataFrame indexed by manifest index with cx, cy, diameter, frame_clipped,
    bbox_x/y/d and rot_deg/rot_n_holes/rot_ok.

    Every in-POC row gets a row in the output; images where no piece is found
    keep NaN bboxes (they fall back to the condition-fixed crop) and NaN
    rot_deg (angle-0 fallback filled by measure_angles). Pieces with a bbox
    but no usable hole layout persist the angle-0 fallback (rot_ok False)
    directly, so the cache never regresses to missing angles."""
    records = []
    sub = manifest[manifest.in_poc]
    for idx, r in tqdm(sub.iterrows(), total=len(sub), desc="content bbox"):
        rec = {"idx": idx, "rel_path": r.rel_path, "condition": r.condition,
               "cx": np.nan, "cy": np.nan, "diameter": np.nan, "frame_clipped": False,
               "rot_deg": np.nan, "rot_n_holes": 0, "rot_ok": False}
        img = np.asarray(Image.open(Path(root) / r.rel_path).convert("L"))
        small = img[::downscale, ::downscale]
        bb = content_bbox(img, downscale=downscale, small=small)
        if bb:
            x0, y0, x1, y1, clipped = bb
            rec.update(cx=(x0 + x1) / 2, cy=(y0 + y1) / 2,
                       diameter=max(x1 - x0, y1 - y0), frame_clipped=clipped)
            rot, n_holes = rotation_from_holes(small, rec["cx"], rec["cy"], rec["diameter"] / 2,
                                               downscale=downscale)
            rec.update(rot_deg=rot if np.isfinite(rot) else 0.0, rot_n_holes=n_holes,
                       rot_ok=bool(np.isfinite(rot)))
        records.append(rec)
    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame(columns=["rel_path", "condition", "cx", "cy", "diameter",
                                     "frame_clipped", "bbox_x", "bbox_y", "bbox_d",
                                     "rot_deg", "rot_n_holes", "rot_ok"])
    df = df.set_index("idx")
    df["bbox_x"] = df.cx - df.diameter / 2
    df["bbox_y"] = df.cy - df.diameter / 2
    df["bbox_d"] = df.diameter
    return df


def measure_angles(bbox_df, root, downscale=4):
    """Fill rot_deg/rot_n_holes/rot_ok for cached rows missing an angle (the
    incremental path for framing.csv caches created before rotation
    registration existed). One decode per image; bolt-hole detection runs on
    the downscaled frame. Rows without a measured bbox get the angle-0
    fallback without a decode; rows whose detection fails persist the same
    angle-0 fallback (rot_ok False) instead of NaN, so they are detected only
    once and the backfill never re-triggers for them."""
    root = Path(root)
    na = bbox_df.rot_deg.isna()
    if na.any() & bbox_df.cx.isna().any():
        fallback = na & bbox_df.cx.isna()
        bbox_df.loc[fallback, ["rot_deg", "rot_n_holes", "rot_ok"]] = [0.0, 0, False]
    missing = bbox_df[bbox_df.rot_deg.isna() & bbox_df.cx.notna()]
    for idx, r in tqdm(missing.iterrows(), total=len(missing), desc="hole angles"):
        img = np.asarray(Image.open(root / r.rel_path).convert("L"))
        small = img[::downscale, ::downscale]
        rot, n_holes = rotation_from_holes(small, r.cx, r.cy, r.diameter / 2, downscale=downscale)
        bbox_df.at[idx, "rot_deg"] = rot if np.isfinite(rot) else 0.0
        bbox_df.at[idx, "rot_n_holes"] = n_holes
        bbox_df.at[idx, "rot_ok"] = bool(np.isfinite(rot))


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
        rects[cond] = {"mode": mode, "x": x0, "y": y0, "w": side if mode == "fixed" else None,
                       "jitter_p99": round(jitter), "radius_p99": round(radius),
                       "margin": crop_margin_px}
    return rects


def crop_of(row):
    """(x, y, w) crop tuple for a manifest row, or None. Single accessor for
    the crop sentinel (NaN = no crop) used by dataset, tiling and runner."""
    w = getattr(row, "crop_w", np.nan)
    if pd.isna(w) or w <= 0:
        return None
    return int(row.crop_x), int(row.crop_y), int(w)


def background_median_fill(arr, center, diameter, downscale=16):
    """Fill value for warped-out regions of a grayscale array — the convention
    both warps share (this module's canonical-rotation warp and the fit-time
    views'): subsample the array, keep the pixels outside the inscribed circle
    (center, diameter in array coordinates), return their median as int
    (fallback 0 on an empty outside). The image's own background, never black
    — artificial dark arcs at the rim would fabricate exactly the rim
    anomalies hunted here. One helper for both call sites: the behavior of
    neither may drift from the other."""
    cx, cy = center
    sub = arr[::downscale, ::downscale]
    yy, xx = np.mgrid[0:sub.shape[0], 0:sub.shape[1]]
    rr = np.hypot(xx * downscale - cx, yy * downscale - cy)
    bg = sub[rr > diameter / 2]
    return int(np.median(bg)) if bg.size else 0


def load_aligned(path, row):
    """Grayscale full frame rotated to the canonical bolt-hole orientation
    about the measured piece center (prep-time warp: excluded from the
    latency rule like decode/crop/resize). Rows without a valid angle
    (rot_deg NaN/0 — unmeasured bbox or flagged fallback) return the
    unrotated image. The full frame is rotated, never a clipped crop, so the
    only synthetic pixels are far outside the piece; fill is the per-image
    background median (never black — artificial dark arcs at the rim would
    fabricate exactly the rim anomalies hunted here)."""
    img = Image.open(Path(path)).convert("L")
    ang = getattr(row, "rot_deg", np.nan)
    if pd.isna(ang) or float(ang) == 0.0:
        return img
    d = float(row.bbox_d)
    cx = float(row.bbox_x) + d / 2
    cy = float(row.bbox_y) + d / 2
    fill = background_median_fill(np.asarray(img), center=(cx, cy), diameter=d)
    return img.rotate(float(ang), resample=Image.BICUBIC, center=(cx, cy), fillcolor=fill)


def ensure(manifest, root, out_csv, force_remeasure=False,
           crop_margin_px=220, crop_mode="auto",
           frame_w=FRAME_W, frame_h=FRAME_H):
    """Load (or measure + cache) the per-image bboxes and rotation angles and
    return (manifest, crop_rects) with the framing columns applied to the
    manifest.

    The cache stores raw measurements keyed by rel_path; if the manifest
    changed underneath it, it is remeasured. crop_rects are always recomputed
    from the bboxes, so margin/mode changes apply without remeasuring.
    Rotation angles are backfilled incrementally into the cache for rows
    missing them (caches created before this pipeline change); failed hole
    detections persist the angle-0 fallback (rot_ok False), so the backfill
    pass runs only once and later calls skip it.
    """
    root = Path(root)
    out_csv = Path(out_csv)
    bbox_df = None
    if out_csv.exists() and not force_remeasure:
        cached = pd.read_csv(out_csv)
        if list(cached.rel_path) == list(manifest[manifest.in_poc].rel_path):
            bbox_df = cached.set_index("idx")
            bbox_df["frame_clipped"] = bbox_df.frame_clipped.astype(bool)
            if "rot_deg" not in bbox_df.columns:
                bbox_df["rot_deg"] = np.nan
                bbox_df["rot_n_holes"] = 0
                bbox_df["rot_ok"] = False
        else:
            print("framing cache stale (manifest changed) — remeasuring")
    if bbox_df is None:
        bbox_df = measure_bboxes(manifest, root, frame_w=frame_w, frame_h=frame_h)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        bbox_df.to_csv(out_csv, index=True)
        print(f"bbox measurements -> {out_csv}")
    if bbox_df.rot_deg.isna().any():
        n_back = int(bbox_df.rot_deg.isna().sum())
        measure_angles(bbox_df, root)
        bbox_df.to_csv(out_csv, index=True)
        print(f"rotation angles: backfilled {n_back} cached rows -> {out_csv}")

    for cond, g in bbox_df.groupby("condition"):
        off = np.hypot(g.cx - frame_w / 2, g.cy - frame_h / 2)
        print(f"{cond}: n={len(g)} | diameter p50/p99 = {g.diameter.quantile([.5, .99]).round(0).tolist()} px | "
              f"center offset p50/p99 = {off.quantile([.5, .99]).round(0).tolist()} px | "
              f"frame_clipped = {int(g.frame_clipped.sum())}/{len(g)}")
    n_clipped = int(bbox_df.frame_clipped.sum())
    print(f"frame-clipped among measured: {n_clipped} — excluded from training-good, sent to gray-zone eval, report to QA")
    n_rot_ok = int(bbox_df.rot_ok.sum())
    print(f"rotation reference: {n_rot_ok}/{len(bbox_df)} images with a valid bolt-hole angle "
          f"({len(bbox_df) - n_rot_ok} fallback -> angle 0, flagged | fold {ROT_FOLD_DEG:.0f}°, "
          f"trim {ROT_TRIM_DEG:.0f}°, min holes {ROT_MIN_HOLES})")

    crop_rects = compute_crop_rects(bbox_df, crop_margin_px=crop_margin_px,
                                    crop_mode=crop_mode, frame_w=frame_w, frame_h=frame_h)
    for cond, rect in crop_rects.items():
        print(cond, rect)
    rects_json = out_csv.parent / "crop_rects.json"
    with open(rects_json, "w") as f:
        json.dump(crop_rects, f, indent=2)

    manifest = manifest.copy()
    manifest["frame_clipped"] = manifest.index.map(bbox_df.frame_clipped).fillna(False).astype(bool)
    manifest["rot_deg"] = manifest.index.map(bbox_df.rot_deg).fillna(0.0).astype(float)
    manifest["rot_n_holes"] = manifest.index.map(bbox_df.rot_n_holes).fillna(0).astype(int)
    manifest["rot_ok"] = manifest.index.map(bbox_df.rot_ok).fillna(False).astype(bool)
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
