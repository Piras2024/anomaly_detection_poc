#!/usr/bin/env python3
"""Night-plan block G + `condition:block` day filter (ticket 03).

Pure unit tests on the plan data and the day-run arg parsing/selection:
importing night_run must be side-effect-free (manifest read, framing.ensure,
seed, run loop and summary write live under main()), so the tests import the
module directly and read PLAN plus the parse/select helpers. No GPU, no
dataset, no experiment execution — the day run `forate:G` is the real-data
verification."""
import subprocess
import sys

import night_run

# label, pool, coreset_size, design entry — i sei podi del blocco G:
# {topk100, toppct, reweight} × {c6 seq4k, c4g1024 seq8k}, bank in cache
G_EXPECTED = [
    ("G seq4k topk100",  "topk",    4096, {"name": "c6", "input_size": 768,
                                           "layers": ("layer1", "layer2"),
                                           "crop": True, "rotation": False, "tiling": False}),
    ("G seq4k toppct",   "toppct",  4096, {"name": "c6", "input_size": 768,
                                           "layers": ("layer1", "layer2"),
                                           "crop": True, "rotation": False, "tiling": False}),
    ("G seq4k reweight", "reweight", 4096, {"name": "c6", "input_size": 768,
                                           "layers": ("layer1", "layer2"),
                                           "crop": True, "rotation": False, "tiling": False}),
    ("G seq8k topk100",  "topk",    8192, {"name": "c4g1024", "input_size": 1024,
                                           "layers": ("layer2", "layer3"),
                                           "crop": True, "rotation": False, "tiling": False}),
    ("G seq8k toppct",   "toppct",  8192, {"name": "c4g1024", "input_size": 1024,
                                           "layers": ("layer2", "layer3"),
                                           "crop": True, "rotation": False, "tiling": False}),
    ("G seq8k reweight", "reweight", 8192, {"name": "c4g1024", "input_size": 1024,
                                            "layers": ("layer2", "layer3"),
                                            "crop": True, "rotation": False, "tiling": False}),
]


def test_parse_condition_block_pair():
    assert night_run.parse_conditions(["forate:G"]) == [("forate", "G")]


def test_parse_bare_condition_selects_whole_condition():
    assert night_run.parse_conditions(["forate"]) == [("forate", None)]
    assert night_run.parse_conditions(["non_forate"]) == [("non_forate", None)]


def test_parse_multiple_args_order_preserved():
    assert night_run.parse_conditions(["non_forate", "forate:G", "forate"]) == [
        ("non_forate", None), ("forate", "G"), ("forate", None)]


def test_parse_rejects_malformed_args():
    for bad in ("", ":G", "forate:", "forate:G:H", "forate:"):
        try:
            night_run.parse_conditions([bad])
        except SystemExit:
            pass
        else:
            raise AssertionError(f"{bad!r} should be rejected as malformed")


def test_parse_no_args_gives_empty_queue_default_applies_in_main():
    # la coda di default (forate, non_forate) scatta solo nel CLI: il parser
    # puro restituisce la lista vuota per nessun argomento
    assert night_run.parse_conditions([]) == []


def test_parse_accepts_any_bare_condition_token():
    # qualunque token nudo resta una condizione valida (com'era dal CLI
    # originale — nessuna validazione sui nomi): la sintassi controllata è
    # solo quella di condizione:blocco. 'tests' è proprio l'argv che il
    # modulo si trova quando i test girano sotto mini_pytest.
    assert night_run.parse_conditions(["tests"]) == [("tests", None)]


def test_select_plan_block_g_selects_only_g_in_plan_order():
    sel = night_run.select_plan(night_run.PLAN, "G")
    assert [item[0] for item in sel] == [label for label, *_ in G_EXPECTED]
    assert all(night_run.block_of(item[0]) == "G" for item in sel)


def test_select_plan_bare_block_returns_whole_plan():
    assert night_run.select_plan(night_run.PLAN, None) == list(night_run.PLAN)


def test_select_plan_unknown_block_is_rejected():
    try:
        night_run.select_plan(night_run.PLAN, "Z")
    except SystemExit:
        pass
    else:
        raise AssertionError("unknown block 'Z' should be rejected")


def test_block_g_six_entries_with_right_pools_and_designs():
    by_label = {item[0]: item for item in night_run.PLAN
                if night_run.block_of(item[0]) == "G"}
    assert len(by_label) == 6
    for label, pool, size, design in G_EXPECTED:
        label_, poc, design_ = by_label[label]
        assert poc.coreset_size == size
        assert poc.coreset_epochs == 5  # riusa il poc seq() esistente: solo rescoring
        assert poc.score_pool == pool
        if pool == "topk":
            assert poc.score_topk == 100
        if pool == "toppct":
            assert poc.score_toppct == 0.01
        assert design_ == [design]


def test_fps_arms_are_gone():
    labels = [item[0] for item in night_run.PLAN]
    assert not any("fps" in label.lower() for label in labels)
    assert not any(entry.get("tiling")
                   for _, _, design in night_run.PLAN for entry in design)


def test_p99_entry_is_gone():
    labels = [item[0] for item in night_run.PLAN]
    assert not any("p99" in label for label in labels)
    assert not any(item[1].score_pool == "p99" for item in night_run.PLAN)


def test_g_block_sits_after_e_and_is_the_last_static_block():
    # i lunghi (blocco F, B seq16k) sono ritirati: G, solo rescoring, chiude
    # il piano statico
    blocks = [night_run.block_of(item[0]) for item in night_run.PLAN]
    last_e = max(i for i, b in enumerate(blocks) if b == "E")
    first_g, last_g = blocks.index("G"), len(blocks) - 1 - blocks[::-1].index("G")
    assert last_e < first_g
    assert last_g == len(blocks) - 1
    assert "F" not in blocks


def test_import_is_side_effect_free():
    # il modulo è importabile senza I/O di run: manifest/framing/loop/summary
    # vivono in main(), quindi nessun log di notte nasce al momento dell'import
    assert callable(night_run.main)
    assert not night_run.LOG.exists()


def test_import_survives_malformed_argv():
    # il parsing di argv vive in main(), non al momento dell'import: anche
    # con un token condizione:blocco malformato in argv (come puo' capitare
    # a chi raccoglie i test), importare il modulo non deve uscire con
    # SystemExit — subprocess per non toccare l'argv del processo di test.
    code = "import sys; sys.argv = ['night_run.py', 'forate:G:H']; import night_run"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
