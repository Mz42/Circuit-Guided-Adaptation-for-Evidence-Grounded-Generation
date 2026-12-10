"""Preview: subtraction with borrow, top 70 by score vs. 35 strongest each way (solved / failed)."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style as S
from circuit_graph import HERE, OUT, RES, chosen, draw_pruned, node_edges

S.use()
z = np.load(os.path.join(HERE, "cache/pythia_edges.npz"))
edges = list(z["edges"])
i = list(z["cats"]).index("addsub/sub/borrow/101-300")
allc = node_edges(edges, z["cat_differ"][i], z["cat_signed"][i], len(edges))
mag = np.where(z["in_circuit"], np.abs(z["success"]) + np.abs(z["failure"]), 0.0)
ghost = (lambda d: d[d.score > 0])(node_edges(edges, mag, mag, len(edges)))
sel = chosen(json.load(open(os.path.join(RES, "nb4_final/step4.8_module_final/sets.json")))
             ["contrast_module/medium"]["placement"])
top = allc.head(60)                                   # mix: strongest overall, topped up with failure edges
fail = allc[(allc.signed < 0) & ~allc.index.isin(top.index)].nsmallest(30, "signed")
mix = pd.concat([top, fail]).reset_index(drop=True)
mix["score"] = np.where(mix.signed < 0, np.minimum(mix.score * 2.5, mix.score.max()), mix.score)   # visual: bolder red
balanced = pd.concat([allc[allc.signed > 0].nlargest(35, "signed"),
                      allc[allc.signed < 0].nsmallest(30, "signed")]).reset_index(drop=True)

fig, axes = plt.subplots(3, 1, figsize=(10, 16.5))
for ax, df, t in zip(axes, [allc.head(70), balanced, mix],
                     ["A. top 70 by score (13 lean failed)", "B. 35 strongest toward solved + 35 strongest toward failed",
                      "C. mix: top 60 by score + 30 strongest toward failed, red drawn bolder"]):
    draw_pruned(ax, df, ghost, sel)
    ax.set_title(rf"\textbf{{{t}}}", loc="left", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "preview_subborrow.png"), dpi=150)
print("ok")
