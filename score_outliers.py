#!/usr/bin/env python3
"""Rescore the outlier/gray-zone images in poc_output/outliers_good/ with the
best models and dump per-image heatmap overlays + verdict CSVs.

For each model (the best run per condition) the script rebuilds the scoring
context exactly as runner.run did — same manifest buckets (intake.split_rows,
crop-rect fallback included), same PocConfig, same cached bank validated
against its recipe — then scores only the target images through the scoring
seam (scoring.score_rows). An image is categorized ANOMALY at the run's
operating threshold (metrics.json). Rescored scores reproduce the original
runs only within a drift band (~±0.3 forate/merged, up to ~±1–2.4 points for
non_forate: FPS banks + cudnn nondeterminism), so near-threshold verdicts can
differ from the authoritative run result — `scores.csv` carries both: the
rescored `score`/`verdict` and the original run's `score_run`/`verdict_run`
(empty when the original run did not score the image, e.g. train-bucket
targets). Heatmaps: the smoothed anomaly map
overlaid on the prep-ruled frame (jet, alpha 0.4).

Outputs to poc_output/outliers_good/scored/{model_key}/:
  {image_stem}_heat.png  grayscale frame + heatmap overlay, title = score vs threshold
  scores.csv             rel_path, subset, split, score/verdict (rescored),
                         score_run/verdict_run (original run), threshold
"""
import json

# GPU scoring to reproduce the original runs' device context; FORWARD_BATCH is
# lowered to 2 so the forward fits beside any concurrent run on the GPU.

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import framing
import patchcore
patchcore.FORWARD_BATCH = 2
from intake import build_merged_manifest, load_manifest, split_rows
from patchcore import load_bank, set_seed
from preprocessing import load_frame
from runner import PocConfig
from scoring import score_rows

# Stile overlay di patchcore_regionale.ipynb (cella 26) senza maschere: mappa
# inferno su pannello dedicato, zoom a piena risoluzione sul massimo della mappa.
DS = 4          # display downsample delle viste intere
ZOOM_FRAC = 400 / 1696  # lato dello zoom come frazione della mappa (400 px @ 1696)

ROOT = Path(__file__).resolve().parent
OUTLIERS = ROOT / "poc_output" / "outliers_good"
OUT = OUTLIERS / "scored"

MODELS = [
    {"key": "forate_c6", "condition": "forate",
     "run": "20261127_101611_forate_c6"},
    {"key": "non_forate_c4notiled", "condition": "non_forate",
     "run": "20261126_181552_non_forate_c4notiled_nonforate"},
    {"key": "merged_seq1024", "condition": "merged",
     "run": "20261127_155639_merged_merged_seq1024"},
]


def target_names():
    good = {p.name for p in OUTLIERS.glob("*.PNG")}
    border = {p.name for p in (OUTLIERS / "borderline").glob("*.PNG")}
    return good, border


def rows_for_model(manifest, condition, crop_rects, names):
    """The manifest rows for `names`, prepared exactly like the run's scored
    buckets (fallback crop fill included). Only images of the model's own
    condition are selected (the merged model takes both, via the merged
    pseudo-manifest). The train bucket is included too, so per-condition
    models can also rescore the merged-run train-good outliers."""
    if condition == "merged":
        cond_manifest = build_merged_manifest(manifest)
        buckets = split_rows(cond_manifest, condition)
    else:
        cond_manifest = manifest[manifest.condition == condition]
        buckets = split_rows(manifest, condition, crop_rects)
    pool = pd.concat([buckets["val"], buckets["test"], buckets["gray"],
                      buckets["train"]])
    base = pool.rel_path.map(lambda p: Path(p).name)
    cond_names = set(cond_manifest[cond_manifest.in_poc].rel_path.map(lambda p: Path(p).name))
    rows = pool[base.isin(names)].copy()
    missing = (names & cond_names) - set(base)
    if missing:
        raise ValueError(f"{condition}: target images not scored in the run: {sorted(missing)}")
    return rows


def save_heatmap(rec, cfg, poc, thr, score_run, out_dir):
    """4 pannelli nello stile della cella 26 del notebook regionale, senza
    maschere: immagine intera, mappa intera (inferno), zoom immagine e zoom
    mappa con scala locale, tutti sulla risoluzione nativa del crop — la mappa
    (griglia S x S del modello) viene ricampionata bilineare alla dimensione
    del crop, altrimenti la griglia feature S/4 decimata appare a blocchi."""
    row, cmap, score = rec["row"], rec["cmap"], rec["score"]
    img = load_frame(ROOT / row.rel_path, row, rotation=bool(cfg["rotation"]),
                     crop=bool(cfg["crop"]))
    h, w = img.shape
    c = cmap - cmap.min()
    cmap_hi = np.asarray(Image.fromarray((c / c.max() * 255).astype(np.uint8))
                         .resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0

    ya, xa = np.unravel_index(int(cmap_hi.argmax()), cmap_hi.shape)
    Z = max(64, int(ZOOM_FRAC * max(h, w)))
    hz = Z // 2
    y0, x0 = int(np.clip(ya - hz, 0, h - Z)), int(np.clip(xa - hz, 0, w - Z))
    zy, zx = slice(y0, y0 + Z), slice(x0, x0 + Z)

    verdict = "ANOMALIA" if score >= thr else "ok"
    run_txt = f" | run {score_run:.2f}" if score_run is not None and not pd.isna(score_run) else ""
    label = f"{row.subset}/{row.split} | score {score:.2f} vs {thr:.2f} -> {verdict}{run_txt}\n{Path(row.rel_path).name}"

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), squeeze=False)
    a_img, a_map, z_img, z_map = axes[0]
    a_img.imshow(img[::DS, ::DS], cmap="gray")
    a_map.imshow(cmap_hi[::DS, ::DS], cmap="inferno")
    a_map.add_patch(plt.Rectangle((x0 / DS, y0 / DS), Z / DS, Z / DS, fill=False, ec="w", lw=0.8))
    a_map.plot(xa / DS, ya / DS, "wx", ms=8)
    z_img.imshow(img[zy, zx], cmap="gray")
    zc = cmap_hi[zy, zx]
    z_map.imshow(zc, cmap="inferno", vmin=float(zc.min()), vmax=float(zc.max()))
    for ax in axes[0]:
        ax.axis("off")
    a_img.set_title(label, fontsize=7)
    a_map.set_title("mappa anomalia (inferno)", fontsize=8)
    z_img.set_title(f"zoom {Z}px @ max mappa", fontsize=8)
    z_map.set_title("zoom mappa (scala locale)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / f"{Path(row.rel_path).stem}_heat.png", dpi=110,
                bbox_inches="tight")
    plt.close(fig)


def main():
    set_seed(42)
    manifest, crop_rects = framing.ensure(load_manifest(ROOT), ROOT,
                                          ROOT / "poc_output" / "framing.csv")
    good_names, border_names = target_names()
    print(f"target images: {len(good_names)} good outliers + {len(border_names)} borderline")

    for m in MODELS:
        run_dir = ROOT / "poc_output" / "runs" / m["run"]
        cfg_json = json.loads((run_dir / "config.json").read_text())
        metrics = json.loads((run_dir / "metrics.json").read_text())
        thr = metrics["threshold"]
        cfg, poc = cfg_json["config"], PocConfig(**cfg_json["poc"])
        names = good_names | border_names
        rows = rows_for_model(manifest, m["condition"], crop_rects, names)
        print(f"\n=== {m['key']}: scoring {len(rows)} images @ input {cfg['input_size']} "
              f"(soglia {thr})")
        extractor = patchcore.PatchFeatureExtractor(
            poc.backbone, tuple(cfg["layers"])).to(patchcore.DEVICE).eval()
        bank = load_bank(ROOT / "poc_output" / "banks" / cfg_json["bank"],
                         expected_recipe=cfg_json["recipe"])
        recs = score_rows(rows, ROOT, extractor, bank, cfg, poc)
        orig = pd.read_csv(run_dir / "scores.csv").set_index("rel_path").score

        out_dir = OUT / m["key"]
        out_dir.mkdir(parents=True, exist_ok=True)
        table = []
        for rec in recs:
            row, score = rec["row"], rec["score"]
            is_an = bool(score >= thr)
            score_run = orig.get(row.rel_path, float("nan"))
            score_run_v = None if pd.isna(score_run) else round(float(score_run), 4)
            table.append({"rel_path": row.rel_path,
                          "subset": row.subset, "split": row.split,
                          "score": round(float(score), 4), "threshold": thr,
                          "verdict": "ANOMALIA" if is_an else "ok",
                          "score_run": score_run_v,
                          "verdict_run": ("" if pd.isna(score_run) else
                                          ("ANOMALIA" if score_run >= thr else "ok"))})
            save_heatmap(rec, cfg, poc, thr, score_run, out_dir)
        res = pd.DataFrame(table).sort_values("score", ascending=False)
        res.to_csv(out_dir / "scores.csv", index=False)
        n_an = int((res.verdict == "ANOMALIA").sum())
        print(f"{m['key']}: {n_an}/{len(res)} categorizzate ANOMALIA "
              f"-> {out_dir / 'scores.csv'}")


if __name__ == "__main__":
    main()
