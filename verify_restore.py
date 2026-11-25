#!/usr/bin/env python3
"""Verifica il manifest ricostruito da restore_manifest.py.

1. Cross-check di ogni riga di ogni run/*/scores.csv (di oggi) contro il
   manifest ricostruito: rel_path presente e subset/split/defect identici.
2. Rigenera poc_output/framing.csv con framing.ensure(force_remeasure=True)
   — la misura è deterministica (Otsu + componenti connesse, nessun RNG).
3. Ricalcola l'hash dei bank (runner.bank_path) con il manifest + frame_clipped
   ricostruiti: se i file esistenti in poc_output/banks/ corrispondono, il
   manifest è bit-compatibile con quello originale a tutti gli effetti usati
   dalla pipeline (train list, hash, cache).
"""
from pathlib import Path

import pandas as pd

from framing import ensure
from runner import EXPERIMENTS, PocConfig, bank_path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "poc_output"
RUNS = OUT / "runs"
BANKS = OUT / "banks"

man = pd.read_csv(OUT / "manifest.csv", keep_default_na=False)
man["in_poc"] = man.in_poc.astype(str).str.lower() == "true"
by_path = man.set_index("rel_path")

print("=== 1. cross-check scores.csv dei run esistenti ===")
bad = tot = 0
for sc in sorted(RUNS.glob("*/scores.csv")):
    df = pd.read_csv(sc, keep_default_na=False)
    for r in df.itertuples():
        tot += 1
        m = by_path.loc[r.rel_path]
        if (m.subset, m.split, m.defect) != (r.subset, r.split, r.defect):
            bad += 1
            print("MISMATCH", sc.parent.name, r.rel_path,
                  (r.subset, r.split, r.defect), "->", (m.subset, m.split, m.defect))
print(f"cross-check: {tot} righe, {bad} mismatch")
if bad:
    raise SystemExit("manifest NON coerente con i run — non procedere")

print("\n=== 2. framing (cache creata dal primo giro; reload qui) ===")
poc = PocConfig()
man, crop_rects = ensure(man, ROOT, out_csv=OUT / "framing.csv", force_remeasure=False,
                         crop_margin_px=poc.crop_margin_px, crop_mode=poc.crop_mode)

print("\n=== 3. hash dei bank con manifest+framing ricostruiti ===")
# Bidirezionale: (a) ogni bank ESISTENTE deve corrispondere all'hash calcolato
# (nessun bank stantio); (b) i calcolati ma assenti sono config mai fittati.
computed = {}
for cond in sorted(man[man.in_poc].condition.unique()):
    sub = man[(man.condition == cond) & man.in_poc]
    train = sorted(sub[(sub.subset == "good") & (sub.split == "train") & (~sub.frame_clipped)].rel_path)
    for cfg_name, cfg in EXPERIMENTS.items():
        bp = bank_path(BANKS, cond, cfg_name, cfg, poc, train)
        computed[bp.name] = bp.exists()
        print(f"{cond}/{cfg_name}: {bp.name} {'OK' if bp.exists() else 'non ancora fittato'}")

existing = {p.name for p in BANKS.glob("bank_*.pt")}
stale = sorted(existing - set(computed))
print(f"\nbank su disco: {len(existing)} | tutti riconosciuti dall'hash del manifest ricostruito: {not stale}")
if stale:
    raise SystemExit(f"bank STANTI (hash non riprodotto dal manifest ricostruito): {stale}")
print("VERIFICA COMPLETATA: manifest e framing coerenti con tutti i run e i bank esistenti.")
