"""Preview: ContrastLoRA's contrast circuit for each arithmetic category separately (gold = pooled placement)."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

import style as S
from circuit_graph import HERE, OUT, RES, chosen, draw_pruned, node_edges

NAMES = {"addsub/add/carry/1-100": "Addition with carry (1--100)",
         "addsub/add/nocarry/301-500": "Addition, no carry (301--500)",
         "addsub/sub/borrow/101-300": "Subtraction with borrow (101--300)",
         "addsub/sub/noborrow/301-500": "Subtraction, no borrow (301--500)",
         "function/slope1-10": "Linear function, slope 1--10",
         "function/slope11-20": "Linear function, slope 11--20"}

S.use()
z = np.load(os.path.join(HERE, "cache/pythia_edges.npz"))
edges = list(z["edges"])
mag = np.where(z["in_circuit"], np.abs(z["success"]) + np.abs(z["failure"]), 0.0)
ghost = (lambda d: d[d.score > 0])(node_edges(edges, mag, mag, len(edges)))
sets = json.load(open(os.path.join(RES, "nb4_final/step4.8_module_final/sets.json")))
sel = chosen(sets["contrast_module/medium"]["placement"])

fig, axes = plt.subplots(3, 2, figsize=(16, 13))
for ax, cat, d, sg in zip(axes.T.ravel(), z["cats"], z["cat_differ"], z["cat_signed"]):
    draw_pruned(ax, node_edges(edges, d, sg, 70), ghost, sel)
    ax.set_title(rf"\textbf{{{NAMES[str(cat)]}}}", loc="left", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "preview_categories.png"), dpi=150)
print("ok")
