"""Esperimenti notturni best effort: un run alla volta, VRAM liberata dopo
ogni run, nessun nuovo run dopo DEADLINE. Log in poc_output/night_<ts>.log,
riepilogo in poc_output/night_<ts>_summary.csv.

Uso (dalla root del repo, dentro tmux):
    python night_run.py                  # forate, poi non_forate
    python night_run.py non_forate       # solo le condizioni indicate, in ordine
    python night_run.py forate:G         # solo il blocco G di forate (day run)

Importabile senza effetti collaterali: il parsing di argv, la lettura del
manifest, il loop dei run e il riepilogo vivono in main() (stesso contratto
di scoring.py e patchcore.py — i nomi notturni e i path restano a livello di
modulo perché senza I/O).
"""
import dataclasses, gc, json, sys, time, traceback
from datetime import datetime, timedelta

import pandas as pd
import torch

import evaluation
import framing
import runner
from runner import PocConfig

# non_forate non ha fori di riferimento per la rotazione: lì le entry con rotation saltano
NO_ROTATION = {"non_forate"}

ROOT = runner.find_root()
OUT = ROOT / "poc_output"
RUNS_DIR = OUT / "runs"
BANKS_DIR = OUT / "banks"

POC = PocConfig(crop_margin_px=120, pool_max_gpu=2_000_000, vram_fraction=0.85)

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
    # i tre pool robusti sulle config campionesse delle due condizioni; stesse
    # recipe del blocco B, quindi bank in cache e si paga solo il rescoring
    ("G seq4k topk100",   seq(4096, score_pool="topk", score_topk=100), [g("c6", 768, L12)]),
    ("G seq4k toppct",    seq(4096, score_pool="toppct"),               [g("c6", 768, L12)]),
    ("G seq4k reweight",  seq(4096, score_pool="reweight"),             [g("c6", 768, L12)]),
    ("G seq8k topk100",   seq(8192, score_pool="topk", score_topk=100), [g("c4g1024", 1024)]),
    ("G seq8k toppct",    seq(8192, score_pool="toppct"),               [g("c4g1024", 1024)]),
    ("G seq8k reweight",  seq(8192, score_pool="reweight"),             [g("c4g1024", 1024)]),
    # F — epoche alte a risoluzione massima (early stop se un'epoca non sostituisce nulla); in fondo perché lunghi
    ("F seq8k e20 1696",  seq(8192, 20),  [g("c4g1696", 1696)]),
    ("F seq8k e50 1696",  seq(8192, 50),  [g("c4g1696", 1696)]),
    ("F seq16k e50 1696", seq(16384, 50), [g("c4g1696", 1696)]),
]

# nessun nuovo esperimento parte dopo quest'ora (quello in corso finisce)
DEADLINE = (datetime.now() + timedelta(days=1)).replace(hour=8, minute=45, second=0, microsecond=0)


def parse_conditions(args):
    """['forate:G', 'non_forate'] -> [('forate', 'G'), ('non_forate', None)], in
    ordine; una condizione nuda seleziona tutto il piano, `condizione:blocco`
    solo le entry del blocco etichettato. Argomenti malformati escono con errore."""
    parsed = []
    for arg in args:
        cond, sep, block = arg.partition(":")
        if not cond or (sep and (not block or ":" in block)):
            raise SystemExit(f"argomento non valido: {arg!r} (uso: condizione[:blocco], es. forate:G)")
        parsed.append((cond, block or None))
    return parsed


def block_of(label):
    """Blocco di una label del piano: la prima parola ('G seq4k topk100' -> 'G')."""
    return label.split(" ", 1)[0]


def select_plan(plan, block):
    """Entry del piano per gli argomenti di una condizione: block None = tutto
    il piano (come oggi), altrimenti solo le entry del blocco, in ordine di
    piano. Un blocco senza entry esce con errore invece di girare a vuoto."""
    if block is None:
        return list(plan)
    entries = [item for item in plan if block_of(item[0]) == block]
    if not entries:
        blocks = list(dict.fromkeys(block_of(item[0]) for item in plan))
        raise SystemExit(f"blocco {block!r} non presente nel piano (blocchi: {', '.join(blocks)})")
    return entries


def tag(cond, block):
    """Scrittura CLI di una condizione in coda: 'cond' o 'cond:block'."""
    return cond if block is None else cond + ":" + block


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


def main():
    # condizioni in coda, dall'argomento (es. forate:G per il day run): forate
    # prima, poi non_forate. Il parsing vive qui dentro, non all'import.
    conditions = parse_conditions(sys.argv[1:]) or [("forate", None), ("non_forate", None)]
    manifest = pd.read_csv(OUT / "manifest.csv", keep_default_na=False)
    manifest["in_poc"] = manifest.in_poc.astype(str).str.lower() == "true"
    manifest, crop_rects = framing.ensure(
        manifest, ROOT, out_csv=OUT / "framing.csv", force_remeasure=False,
        crop_margin_px=POC.crop_margin_px, crop_mode=POC.crop_mode)
    runner.set_seed(42)
    sel = [tag(c, b) for c, b in conditions]
    log(f"night {NIGHT} | conditions {sel} | deadline {DEADLINE:%Y-%m-%d %H:%M}")
    for cond, block in conditions:
        log(f"{time.strftime('%H:%M:%S')} | ===== {tag(cond, block)} =====")
        for label, poc, design in select_plan(PLAN, block):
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
                            "score_pool", "score_topk", "score_toppct")} for r in df.run]
        df = pd.concat([df, pd.DataFrame(extra)], axis=1)
    df.to_csv(OUT / f"night_{NIGHT}_summary.csv", index=False)
    log(f"{time.strftime('%H:%M:%S')} | fine | summary -> night_{NIGHT}_summary.csv")


if __name__ == "__main__":
    main()
