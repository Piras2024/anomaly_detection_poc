#!/usr/bin/env python3
"""All POC figures. Functions build and return matplotlib figures — the
caller (notebook or report script) decides when to show or save them. The
contact sheet is the one exception: it also writes contact_sheet.png into the
run dir, since it is a run artifact for the manual localization review.

Import-safe: no module-level side effects (matplotlib backend untouched).
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image

from framing import FRAME_H, FRAME_W


def audit_plots(manifest):
    """Scrap images per defect family + images-per-tray histogram (POC §1)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    scrap_tab = manifest[(manifest.subset == "scrap") & manifest.in_poc] \
        .groupby(["condition", "defect"]).size().unstack(fill_value=0)
    scrap_tab.plot.bar(ax=axes[0], rot=0, title="scrap images per defect family (in-POC)")
    axes[0].set_ylabel("images")
    tray_sizes = manifest[(manifest.subset == "good") & manifest.in_poc] \
        .groupby(["condition", "tray"]).size().reset_index(name="n")
    for cond, g in tray_sizes.groupby("condition"):
        axes[1].hist(g.n, bins=20, alpha=0.6, label=cond)
    axes[1].set_title("images per tray")
    axes[1].legend()
    plt.tight_layout()
    return fig


def crop_overlay(manifest, crop_rects, root, preview_w=324):
    """Fixed crop rectangles drawn over raw frames (good images, 4 per condition)."""
    scale = preview_w / FRAME_W
    preview_h = round(FRAME_H * scale)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, (i, r) in zip(axes.ravel(),
                          manifest[manifest.subset == "good"].groupby("condition").head(4).iterrows()):
        img = np.asarray(Image.open(Path(root) / r.rel_path).convert("L").resize((preview_w, preview_h)))
        ax.imshow(img, cmap="gray")
        rect = crop_rects.get(r.condition)
        if rect is not None and rect["mode"] == "fixed":
            ax.add_patch(Rectangle((rect["x"] * scale, rect["y"] * scale),
                                   rect["w"] * scale, rect["w"] * scale, ec="red", lw=1.5, fill=False))
            ax.set_title(f"{r.condition} fixed crop", fontsize=9)
        else:
            ax.set_title(f"{r.condition} ({rect['mode'] if rect else 'no crop'})", fontsize=9)
        ax.axis("off")
    plt.suptitle("fixed crop rectangles over raw frames")
    plt.tight_layout()
    return fig


def bave_sheet(manifest, root, n=12, pad_px=50):
    """Native-resolution piece crops of bave scraps for the manual defect-size
    measurement (study §3.1 resolution floor / §8 step 1)."""
    bave = manifest[(manifest.defect == "bave") & manifest.in_poc].head(n)
    cols = 6
    rows_n = max(1, int(np.ceil(len(bave) / cols)))
    fig, axes = plt.subplots(rows_n, cols, figsize=(16, 5.5))
    for ax, (i, r) in zip(np.array(axes).ravel(), bave.iterrows()):
        img = Image.open(Path(root) / r.rel_path).convert("L")
        bb = manifest.loc[i, ["bbox_x", "bbox_y", "bbox_d"]]
        if bb.notna().all():
            d = bb.bbox_d
            img = img.crop((max(0, int(bb.bbox_x) - pad_px), max(0, int(bb.bbox_y) - pad_px),
                            min(FRAME_W, int(bb.bbox_x + d) + pad_px),
                            min(FRAME_H, int(bb.bbox_y + d) + pad_px)))
        ax.imshow(img, cmap="gray")
        ax.set_title(Path(r.rel_path).stem[-26:], fontsize=6)
        ax.axis("off")
    for ax in np.array(axes).ravel()[len(bave):]:
        ax.axis("off")
    plt.suptitle("bave scraps — native-resolution piece crops: measure defect size in px manually (study §3.1 / §8 step 1)")
    plt.tight_layout()
    return fig


def recall_fpr_curves(labeled_results, fpr_target=0.02):
    """Scrap recall vs FPR on validation-good, one curve per (label, scores df)."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for label, res in labeled_results:
        val = res[(res.bucket == "val") & (res.subset == "good")].score
        scrap = res[res.subset == "scrap"].score
        if len(val) == 0 or len(scrap) == 0:
            continue
        grid = np.unique(np.quantile(np.r_[val, scrap], np.linspace(0.001, 0.999, 200)))
        ax.plot([(val >= t).mean() for t in grid], [(scrap >= t).mean() for t in grid], label=label)
    ax.axvline(fpr_target, ls="--", c="gray", lw=1)
    ax.set(xlabel="FPR on validation-good", ylabel="scrap recall", title="recall@FPR curve",
           xlim=(0, 0.2), ylim=(0, 1.02))
    ax.legend()
    plt.tight_layout()
    return fig


def score_distributions(labeled_results, fpr_target=0.02, bins=40):
    """Validation-good vs scrap score distributions, one panel per run.

    Density-normalized so the two classes are comparable despite very different
    counts; the dashed line is the operating threshold = (1 - fpr_target)
    quantile of validation-good scores. Log x-scale when the score range
    allows it, since both distributions are right-skewed.
    """
    n = len(labeled_results)
    cols = 3
    rows_n = max(1, int(np.ceil(n / cols)))
    fig, axes = plt.subplots(rows_n, cols, figsize=(5.0 * cols, 3.4 * rows_n), squeeze=False)
    flat = np.array(axes).ravel()
    for ax, (label, res) in zip(flat, labeled_results):
        val = res[(res.bucket == "val") & (res.subset == "good")].score.values
        scrap = res[res.subset == "scrap"].score.values
        if len(val) == 0 or len(scrap) == 0:
            ax.set_visible(False)
            continue
        thr = float(np.quantile(val, 1 - fpr_target))
        edges = np.linspace(min(val.min(), scrap.min()), max(val.max(), scrap.max()), bins + 1)
        ax.stairs(*np.histogram(val, bins=edges, density=True), fill=True,
                  alpha=0.55, color="tab:green", label=f"val good (n={len(val)})")
        ax.stairs(*np.histogram(scrap, bins=edges, density=True), fill=True,
                  alpha=0.55, color="tab:red", label=f"scrap (n={len(scrap)})")
        ax.axvline(thr, ls="--", c="k", lw=1, label=f"thr {thr:.1f}")
        if edges[0] > 0:
            ax.set_xscale("log")
        ax.set(title=label, xlabel="anomaly score", ylabel="density")
        ax.legend(fontsize=7)
    for ax in flat[n:]:
        ax.set_visible(False)
    fig.suptitle("score distributions — validation good vs scrap (dashed: operating threshold)")
    fig.tight_layout()
    return fig


def contact_sheet(run_dir, root, n=50, normalize=False, cols=6):
    """Heatmap contact sheet over a run's sampled test maps.

    normalize=False (default): all maps share one scale (sheet-global max), so
    relative anomaly severity stays visible across images.
    normalize=True: each map is stretched to its own max (the historical
    behavior — useful to see structure on weak activations, but it makes every
    image look equally 'hot').
    Also saves contact_sheet.png into the run dir. Returns the figure.
    """
    run_dir = Path(run_dir)
    maps_file = run_dir / "maps.npz"
    index_file = run_dir / "maps_index.json"
    if not maps_file.exists() or not index_file.exists():
        print("no maps file for", run_dir)
        return None
    maps = np.load(maps_file)
    index = json.load(open(index_file))
    count = min(n, len(index))
    if count == 0:
        print("empty maps index for", run_dir)
        return None
    global_max = max(float(maps[k].max()) for k in maps.files) if not normalize else None
    rows_n = int(np.ceil(count / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(2.1 * cols, 1.9 * rows_n))
    for ax in np.array(axes).ravel():
        ax.axis("off")
    for i in range(count):
        ax = np.array(axes).ravel()[i]
        img = np.asarray(Image.open(Path(root) / index[i]).convert("L").resize((300, 225)))
        m = maps[f"map_{i:03d}"].astype(np.float32)
        scale = max(m.max(), 1e-6) if normalize else max(global_max, 1e-6)
        m8 = (m / scale * 255).clip(0, 255).astype(np.uint8)
        m_img = np.asarray(Image.fromarray(m8).resize((300, 225)))
        ax.imshow(img, cmap="gray")
        ax.imshow(m_img, cmap="jet", alpha=0.45)
        ax.set_title(Path(index[i]).stem[-24:], fontsize=6)
    plt.suptitle(f"heatmap contact sheet — {run_dir.name} (manual localization review, study §4)")
    plt.tight_layout()
    plt.savefig(run_dir / "contact_sheet.png", dpi=130, bbox_inches="tight")
    return fig
