"""Rifare il best config forate (c6 sequential 4k e5) col runner aggiornato, per
avere in maps.npz anche le top-N mappe good (coda dei falsi positivi).
Bank in cache: solo scoring, pochi minuti. Uso: python rerun_tail_maps.py
"""
import dataclasses

import pandas as pd

import framing
import runner
from runner import PocConfig

ROOT = runner.find_root()
OUT = ROOT / "poc_output"

POC = dataclasses.replace(
    PocConfig(crop_margin_px=120, pool_max_gpu=2_000_000, vram_fraction=0.85),
    coreset_mode="sequential", coreset_size=4096, coreset_epochs=5)
runner.set_seed(42)

manifest = pd.read_csv(OUT / "manifest.csv", keep_default_na=False)
manifest["in_poc"] = manifest.in_poc.astype(str).str.lower() == "true"
manifest, crop_rects = framing.ensure(manifest, ROOT, out_csv=OUT / "framing.csv",
                                      force_remeasure=False,
                                      crop_margin_px=POC.crop_margin_px,
                                      crop_mode=POC.crop_mode)

entry = {"name": "c6", "input_size": 768, "layers": ("layer1", "layer2"),
         "crop": True, "rotation": False, "tiling": False}
runner.run_design([entry], "forate", manifest, crop_rects, root=ROOT,
                  banks_dir=OUT / "banks", poc=POC, force_refit=False)
