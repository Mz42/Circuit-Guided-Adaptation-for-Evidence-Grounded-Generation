"""Collapse the saved EAP-IG scores into small per-edge vectors for the poster circuit figures.

Reads (Drive, synced locally):
  big/scores/nb2_signal_calib_ig5/  Pythia-1.4B per-problem edge shares (NB2 step 2.4)
  big/circuits/nb4/raw/circuitlora_{before,after}.json  CircuitLoRA circuits (NB4 step 4.1)
Writes poster/cache/pythia_edges.npz.

Edge math reuses lib.scoring / lib.attribution exactly as NB2 did (differ definition, 5% circuits,
groups then categories equal weight). The only new quantity is `signed`, the same average as
`differ` but without the absolute value, used only to colour edges.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from lib import attribution, scoring  # noqa: E402

BIG = os.path.expanduser(
    "~/Library/CloudStorage/GoogleDrive-ethantra@andrew.cmu.edu/My Drive/ContrastLoRA/big")
SCORES = os.path.join(BIG, "scores/nb2_signal_calib_ig5")
CALIB = os.path.join(os.path.dirname(HERE), "results/nb2_signal/step2.2_twins/calibration_used.csv")

meta = pd.read_csv(CALIB)
ids = json.load(open(os.path.join(SCORES, "problem_ids.json")))
assert list(meta["id"].astype(str)) == [str(i) for i in ids], "calibration rows != score rows"
edges = json.load(open(os.path.join(SCORES, "edges.json")))

sums = attribution.cell_sums_from_chunks(SCORES, meta, "success")
means = scoring.means_from_sums(sums)
circ = scoring.circuits_from_means(means, 0.05)
differ = scoring._edge_scores_from_means("differ", means, circ, len(edges))

# signed version of differ (for colour) and pooled success / failure circuits (for the twin figure)
signed, succ, fail, cat_differ, cats = [], [], [], [], []
in_circuit = np.zeros(len(edges), bool)   # union over categories of (success circuit | failure circuit)
for cat, c in circ.items():
    gs = scoring._groups(means, cat)
    union = np.zeros(len(edges), bool)
    union[c["success"]] = union[c["failure"]] = True
    in_circuit |= union
    signed.append(np.mean([np.where(union, means[(cat, g, True)] - means[(cat, g, False)], 0) for g in gs], 0))
    succ.append(np.mean([means[(cat, g, True)] for g in gs], 0))
    fail.append(np.mean([means[(cat, g, False)] for g in gs], 0))
    cats.append(cat)   # per-category differ (same formula as lib, one category), for single-category figures
    cat_differ.append(np.mean([np.where(union, np.abs(means[(cat, g, True)] - means[(cat, g, False)]), 0) for g in gs], 0))

def cl(path, key="score"):
    e = json.load(open(path))["edges"]
    return np.array([e[n][key] for n in edges], np.float32 if key == "score" else bool)

os.makedirs(os.path.join(HERE, "cache"), exist_ok=True)
np.savez_compressed(
    os.path.join(HERE, "cache/pythia_edges.npz"),
    edges=np.array(edges), differ=differ, signed=np.mean(signed, 0),
    success=np.mean(succ, 0), failure=np.mean(fail, 0),
    cl_before=cl(os.path.join(BIG, "circuits/nb4/raw/circuitlora_before.json")),
    cl_after=cl(os.path.join(BIG, "circuits/nb4/raw/circuitlora_after.json")),
    in_circuit=in_circuit, cats=np.array(cats), cat_differ=np.array(cat_differ, np.float32),
    cat_signed=np.array(signed, np.float32),
    cl_in_circuit=cl(os.path.join(BIG, "circuits/nb4/raw/circuitlora_before.json"), "in_graph")
    | cl(os.path.join(BIG, "circuits/nb4/raw/circuitlora_after.json"), "in_graph"),
)
assert np.allclose(np.mean(cat_differ, 0), differ, rtol=1e-5, atol=1e-12), "per-category differ != lib differ"
print("ok", len(edges), "edges;", len(circ), "categories;", meta["success"].sum(), "successes /", len(meta))
