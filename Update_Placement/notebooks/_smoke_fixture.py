"""Minimal NB1-NB3 outputs for smoke-testing NB4/NB5 before NB1-NB3 have run.

Writes into ROOT (= $CONTRASTLORA_LOCAL_ROOT, default Update_Placement/_local_run): outputs/decisions.json
with every NB1-NB3 key NB4-NB6 read, in the formats `_build_nb1_3.py` writes; tiny Pythia data sets
(outputs/data/pythia/*.csv) for 2 categories; and candidate sets (outputs/nb2_signal/step2.8_candidates/)
built from real pythia-14m EAP-IG scores with *random* success labels (pythia-14m solves nothing).
No runs files: NB4 and NB5 each write their own (outputs/runs_nb4.csv, outputs/runs_nb5.csv).
Values are placeholders, not results. Run: python notebooks/_smoke_fixture.py (contrastlora env).
"""

import json
import os
import sys

import numpy as np

UP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, UP)
from lib import attribution, budget, data, decisions, models, scoring  # noqa: E402

ROOT = os.environ.get("CONTRASTLORA_LOCAL_ROOT", os.path.join(UP, "_local_run"))   # same override as the notebooks
MODEL = "EleutherAI/pythia-14m"
# decision `cells` format: {cell: [data.py categories]}; one merged cell, named as NB1 names merges
CELLS = {"addsub/add/nocarry/1-100": ["addsub/add/nocarry/1-100"],
         "addsub/sub/noborrow/1-100+101-300": ["addsub/sub/noborrow/1-100", "addsub/sub/noborrow/101-300"]}
SIZES = {"screen_eval": 20, "screen_train": 20, "calibration": 80, "train": 64, "validation": 32, "test": 48}


def top_set(ms, unit, amount):
    mods = models.adapter_modules(MODEL)
    if unit == "module":
        ranked = [mods[i].name for i in np.argsort(-ms, kind="stable")]
    else:
        per = np.zeros(models.n_layers(MODEL))
        np.add.at(per, [m.layer for m in mods], ms)
        ranked = [int(i) for i in np.argsort(-per, kind="stable")]
    return budget.fill_budget(ranked, amount, MODEL, unit=unit)


def main():
    out = os.path.join(ROOT, "outputs")
    data_dir = os.path.join(out, "data", "pythia")
    sets = data.build_cell_sets(CELLS, SIZES, seed=0)   # NB1's call (lib.data cells helpers)
    c11 = os.path.join(out, "nb1_screen", "step1.1_categories", "cells.json")
    os.makedirs(os.path.dirname(c11), exist_ok=True)
    json.dump(CELLS, open(c11, "w"), indent=1)
    rng = np.random.default_rng(0)
    sets["calibration"]["success"] = rng.random(len(sets["calibration"])) < 0.5   # fake labels
    data.save_sets(sets, data_dir)

    calib = sets["calibration"]
    sdir = attribution.per_problem_scores(attribution.load_hooked(MODEL, device="cpu"), calib,
                                         os.path.join(ROOT, "big", "scores", "pythia_calib_fixture"), ig_steps=2)
    S, edges, ids = attribution.load_scores(sdir)
    meta = calib.set_index("id").loc[ids].reset_index()
    circ = scoring.circuits(S, meta)
    B = models.budgets(MODEL)
    cands = {}
    for rule in scoring.RULES:
        M = scoring.edge_module_matrix(edges, MODEL, rule)
        for d in scoring.DEFINITIONS:
            ms = scoring.module_scores(scoring.edge_scores(d, S, meta, circ), M)
            for unit in ("module", "layer"):
                for b, amount in B.items():
                    sel = top_set(ms, unit, amount)
                    key = f"attrsize|{rule}|{unit}|{b}" if d == "attrsize" else f"contrast|{d}|{rule}|{unit}|{b}"
                    cands[key] = dict(method="attrsize" if d == "attrsize" else "contrast", definition=d, rule=rule,
                                      unit=unit, budget=b, units=sel.units, placement=sel.placement, params=sel.params)
    cpath = os.path.join(out, "nb2_signal", "step2.8_candidates", "candidate_sets.json")
    os.makedirs(os.path.dirname(cpath), exist_ok=True)
    json.dump({"model_id": MODEL, "rank": 32, "budgets": B, "sets": cands}, open(cpath, "w"), indent=1)

    D = decisions.load(os.path.join(out, "decisions.json"))
    lr = {"small": 4e-4, "medium": 4e-4, "large": 4e-4}
    rel = lambda p: os.path.relpath(p, ROOT)
    vals = dict(
        cells=CELLS, screen_results={},
        split_sizes={"data_dir": rel(data_dir), "train": SIZES["train"], "validation": SIZES["validation"],
                     "test": SIZES["test"], "calibration_start": SIZES["calibration"]},
        llama_branch="arith", llama_cells=CELLS, llama_knob={"setting": "full_size", "budget": "medium", "train_size": 64},
        llama_run_minutes=30.0,
        calib_size={"total": len(calib), "path": rel(os.path.join(data_dir, "calibration.csv"))}, ig_steps=5,
        use_null=False, signal_ok={"ok": True, "status": "pass"}, candidate_sets_path=rel(cpath),
        lr_per_budget=lr, flagged_categories=[], placement_matters={"matters": True}, unit="module",
        definition="differ", definition_runner_up="underused", mapping="half",
        frozen_recipe=dict(unit="module", definition="differ", mapping="half", use_null=False, lr_per_budget=lr,
                           negative_test=False))
    for k, v in vals.items():
        D.decide(k, v, "smoke fixture placeholder", nb="fixture")
    print("fixture written to", ROOT, "|", len(cands), "candidate sets")


if __name__ == "__main__":
    main()
