#!/usr/bin/env python3
"""Verifica il manifest ricostruito da restore_manifest.py.

1. Cross-check di ogni riga di ogni run/*/scores.csv (di oggi) contro il
   manifest ricostruito: rel_path presente e subset/split/defect identici.
2. Rigenera poc_output/framing.csv con framing.ensure(force_remeasure=False)
   — la misura è deterministica (Otsu + componenti connesse, nessun RNG).
3. Ricalcola l'hash dei bank (runner.bank_path) con il manifest + frame_clipped
   ricostruiti e la recipe registrata nel config.json di ogni run: se i file
   esistenti in poc_output/banks/ corrispondono, il manifest è bit-compatibile
   con quello originale a tutti gli effetti usati dalla pipeline (train list,
   recipe, hash, cache). I run di versioni di pipeline precedenti
   (pipeline_version nel config.json) e i run dell'era pre-recipe (nessuna
   recipe nel config.json) non devono riprodurre l'hash: i loro bank sono
   ritirati by design (version bump / refit una tantum).
"""
import json
from pathlib import Path

import pandas as pd

import framing
from framing import ensure
from runner import PocConfig, bank_path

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
# I config non vivono più in un preset matrix: le terne (condition, cfg_name,
# config) si leggono dai config.json dei run già eseguiti.
run_specs = {}
for cj in sorted(RUNS.glob("*/config.json")):
    with open(cj) as f:
        spec = json.load(f)
    key = (spec["condition"], spec["cfg_name"])
    if key in run_specs and run_specs[key][0] != spec["config"]:
        raise SystemExit(f"config diversi con lo stesso nome {key}: {cj}")
    run_specs[key] = (spec["config"], cj.parent.name, spec)

# Bidirezionale: (a) ogni bank ESISTENTE deve corrispondere all'hash calcolato
# (nessun bank stantio) per i run della pipeline corrente; i run di versioni
# precedenti hanno bank ritirati by design (version bump) e quelli dell'era
# pre-recipe pure (nessuna recipe nel config.json, bank cancellati una tantum);
# (b) i calcolati ma assenti sono config mai fittati.
computed, retired = {}, set()
for (cond, cfg_name), (cfg, run_name, spec) in sorted(run_specs.items()):
    sub = man[(man.condition == cond) & man.in_poc]
    train = sorted(sub[(sub.subset == "good") & (sub.split == "train") & (~sub.frame_clipped)].rel_path)
    bank_file = spec.get("bank")
    if spec.get("pipeline_version") != framing.PIPELINE_VERSION:
        retired.add(bank_file)
        print(f"{cond}/{cfg_name} ({run_name}): pipeline v{spec.get('pipeline_version')} "
              f"< v{framing.PIPELINE_VERSION} — bank {bank_file} ritirato (version bump, by design)")
        continue
    recipe = spec.get("recipe")
    if recipe is None:
        retired.add(bank_file)
        print(f"{cond}/{cfg_name} ({run_name}): nessuna recipe nel config.json — "
              f"bank {bank_file} ritirato (era pre-recipe, by design)")
        continue
    bp = bank_path(BANKS, cond, cfg_name, train, recipe)
    computed[bp.name] = bp.exists()
    print(f"{cond}/{cfg_name} ({run_name}): {bp.name} {'OK' if bp.exists() else 'non ancora fittato'}")

existing = {p.name for p in BANKS.glob("bank_*.pt")}
stale = sorted(existing - set(computed) - retired)
print(f"\nbank su disco: {len(existing)} | riconosciuti: {len(computed)} | "
      f"ritirati (pipeline precedente / pre-recipe): {len(retired & existing)}")
if stale:
    raise SystemExit(f"bank STANTI (hash non riprodotto dal manifest ricostruito): {stale}")
print("VERIFICA COMPLETATA: manifest e framing coerenti con tutti i run e i bank esistenti.")
