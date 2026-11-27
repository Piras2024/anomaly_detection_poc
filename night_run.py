"""Esperimenti notturni best effort: un run alla volta, VRAM liberata dopo
ogni run, nessun nuovo run dopo DEADLINE. Log in poc_output/night_<ts>.log,
riepilogo in poc_output/night_<ts>_summary.csv.

Uso (dalla root del repo, dentro tmux):
    python night_run.py                  # forate, poi non_forate
    python night_run.py non_forate       # solo le condizioni indicate, in ordine
"""
import dataclasses, gc, json, sys, time, traceback
from datetime import datetime, timedelta

import pandas as pd
import torch

import evaluation
import framing
import runner
from runner import PocConfig

# condizioni in coda, nell'ordine: forate prima, poi non_forate
CONDITIONS = sys.argv[1:] or ["forate", "non_forate"]
# non_forate non ha fori di riferimento per la rotazione: lì le entry con rotation saltano
NO_ROTATION = {"non_forate"}

ROOT = runner.find_root()
OUT = ROOT / "poc_output"
RUNS_DIR = OUT / "runs"
BANKS_DIR = OUT / "banks"

POC = PocConfig(crop_margin_px=120, pool_max_gpu=2_000_000, vram_fraction=0.85)
runner.set_seed(42)

manifest = pd.read_csv(OUT / "manifest.csv", keep_default_na=False)
manifest["in_poc"] = manifest.in_poc.astype(str).str.lower() == "true"
manifest, crop_rects = framing.ensure(
    manifest, ROOT, out_csv=OUT / "framing.csv", force_remeasure=False,
    crop_margin_px=POC.crop_margin_px, crop_mode=POC.crop_mode)

L23, L12 = ("layer2", "layer3"), ("layer1", "layer2")
def g(name, size, layers=L23, rotation=False):
    return {"name": name, "input_size": size, "layers": layers,
            "crop": True, "rotation": rotation, "tiling": False}

CORE = [g("c5", 448), g("c6", 768, L12), g("c4g1024", 1024)]
BASE = POC

def seq(size, epochs=5, **kw):
    return dataclasses.replace(BASE, coreset_mode="sequential",
                               coreset_size=size, coreset_epochs=epochs, **kw)

PLAN = [
    # A — riferimento FPS (bank in cache se nomi/recipe invariati)
    ("A fps",             BASE,           CORE + [g("c5r", 448, rotation=True)]),
    # B — sweep dimensione del bank sequential (16k: matrice ~1.07 GB)
    ("B seq4k",           seq(4096),      CORE),
    ("B seq8k",           seq(8192),      CORE),
    ("B seq16k",          seq(16384),     CORE),
    # C — convergenza, primo gradino
    ("C seq8k e10",       seq(8192, 10),  [g("c5", 448), g("c4g1024", 1024)]),
    # D — risoluzione / difetti piccoli (c4g1696 e5 = riferimento per il blocco F)
    ("D seq8k hi-res",    seq(8192),      [g("c4g1696", 1696), g("c6g1024", 1024, L12)]),
    ("D fps tiling",      BASE,           [{"name": "c4", "layers": L23, "crop": True, "rotation": False,
                                            "tiling": True, "tile_size": 512, "tile_stride": 384}]),
    # E — smoothing: solo scoring, riusa i bank del blocco B seq8k
    ("E seq8k sigma2",    seq(8192, score_sigma=2.0), CORE),
    # G — punteggi robusti al rumore (pooling della mappa, solo rescoring):
    # k alla scala del difetto minimo, cosi' uno spike piu' piccolo viene diluito
    ("G seq4k topk100",   seq(4096, score_pool="topk", score_topk=100), [g("c6", 768, L12)]),
    ("G seq4k p99",       seq(4096, score_pool="p99"),                  [g("c6", 768, L12)]),
    # F — epoche alte a risoluzione massima (early stop se un'epoca non sostituisce nulla); in fondo perché lunghi
    ("F seq8k e20 1696",  seq(8192, 20),  [g("c4g1696", 1696)]),
    ("F seq8k e50 1696",  seq(8192, 50),  [g("c4g1696", 1696)]),
    ("F seq16k e50 1696", seq(16384, 50), [g("c4g1696", 1696)]),
]

# nessun nuovo esperimento parte dopo quest'ora (quello in corso finisce)
DEADLINE = (datetime.now() + timedelta(days=1)).replace(hour=8, minute=45, second=0, microsecond=0)


def free_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


NIGHT = time.strftime("%Y%m%d_%H%M%S")
LOG = OUT / f"night_{NIGHT}.log"


def log(line):
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


log(f"night {NIGHT} | conditions {CONDITIONS} | deadline {DEADLINE:%Y-%m-%d %H:%M}")
for cond in CONDITIONS:
    log(f"{time.strftime('%H:%M:%S')} | ===== {cond} =====")
    for label, poc, design in PLAN:
        for entry in design:
            head = f"{time.strftime('%H:%M:%S')} | {cond} | {label} | {entry['name']}"
            if datetime.now() >= DEADLINE:
                log(f"{head} | SKIPPED (deadline)")
                continue
            if entry.get("rotation") and cond in NO_ROTATION:
                log(f"{head} | SKIPPED (no rotation reference)")
                continue
            t0, status = time.time(), "ok"
            try:
                runner.run_design([entry], cond, manifest, crop_rects,
                                  root=ROOT, banks_dir=BANKS_DIR, poc=poc, force_refit=False)
            except Exception:
                status = "FAILED\n" + traceback.format_exc()
            # fuori dall'except: il traceback (e i tensori nei suoi frame) è già rilasciato
            free_vram()
            resid = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0
            log(f"{time.strftime('%H:%M:%S')} | {cond} | {label} | {entry['name']} | "
                f"{time.time()-t0:.0f}s | vram residua {resid:.2f} GB | {status}")

# riepilogo a fine notte
df = evaluation.summary_table(RUNS_DIR)
if len(df):
    df = df[df.run >= NIGHT].reset_index(drop=True)
    extra = [{k: json.load(open(RUNS_DIR / r / "config.json"))["poc"][k]
              for k in ("coreset_mode", "coreset_size", "coreset_epochs", "score_sigma",
                        "score_pool", "score_topk")} for r in df.run]
    df = pd.concat([df, pd.DataFrame(extra)], axis=1)
df.to_csv(OUT / f"night_{NIGHT}_summary.csv", index=False)
log(f"{time.strftime('%H:%M:%S')} | fine | summary -> night_{NIGHT}_summary.csv")
