"""Slide body: 'ContrastLoRA - update locations'.

Left: ContrastLoRA's five-step pipeline, top to bottom. Right: CircuitLoRA's circuit (edges that changed
most during its preliminary fine-tune) above ContrastLoRA's (edges that differ most between solved and
failed problems), each with the medium-budget modules it picked in gold. Empty layers are squeezed out.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

import style as S
from circuit_graph import HERE, OUT, RES, chosen, draw_pruned, node_edges

N_TOP = 70

STEPS = [   # (title, plain text, LaTeX equation) -- rendered with real LaTeX
    ("Label", r"Run the untuned model $f$ on a set of calibration problems and record which ones it gets right.",
     r"$S = \{x : f(x) = y\}, \quad F = \{x : f(x) \neq y\}$"),
    ("Attribute", r"Run EAP-IG on every problem. An edge's score is its share of the total attribution on that problem.",
     r"$s_e(x) = a_e(x) \,\big/ \textstyle\sum_{e'} |a_{e'}(x)|$"),
    ("Contrast", r"An edge matters if its share changes between problems the model solves and problems it fails.",
     r"$\mathrm{score}(e) = \bigl|\, \bar{s}_e^{\,S} - \bar{s}_e^{\,F} \,\bigr|$"),
    ("Map to modules", r"Every edge links two modules, so its score is split evenly between them.",
     r"$\mathrm{score}(M) = \sum_{e \,\ni\, M} \tfrac{1}{2}\, \mathrm{score}(e)$"),
    ("Fill the budget", r"Put adapters on the highest-scoring modules until the parameter budget $B$ runs out.",
     r"$\textstyle\sum_{M \in \mathcal{A}} \mathrm{params}(M) \le B$"),
]


def panel(ax, df, ghost, core, sel, name, how, mono=None):
    draw_pruned(ax, df, ghost, sel, mono=mono)
    ax.text(0.0, 1.07, rf"\textbf{{{name}}}", transform=ax.transAxes, fontsize=13, weight="bold", color=S.INK, va="bottom")
    ax.text(0.0, 1.0, how, transform=ax.transAxes, fontsize=9, color=S.MUTED, va="bottom")


def pipeline(ax):
    """Five steps stacked top to bottom: number badge, title, one sentence, equation (all LaTeX)."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 5)
    ax.axis("off")
    tex = dict(usetex=True, color=S.INK)
    for i, (head, body, eq) in enumerate(STEPS):
        y0 = 4 - i + 0.04                      # box bottom; box height 0.88
        key = i == 2
        ax.add_patch(FancyBboxPatch((0.02, y0), 0.96, 0.88, boxstyle="round,pad=0.0,rounding_size=0.04",
                                    fc="#fdf8ec" if key else S.BG, ec=S.GOLD if key else S.LINE, lw=1.4 if key else 1.0))
        ax.add_patch(FancyBboxPatch((0.02, y0), 0.96, 0.27, boxstyle="round,pad=0.0,rounding_size=0.04",
                                    fc="#f6edd2" if key else S.BLOCK, ec="none"))           # equation band
        ax.scatter([0.085], [y0 + 0.72], s=230, c=S.GOLD if key else S.INK, zorder=3)
        ax.text(0.085, y0 + 0.72, rf"\textbf{{{i + 1}}}", fontsize=9.5, ha="center", va="center", zorder=4,
                usetex=True, color=S.INK if key else S.BG)
        ax.text(0.15, y0 + 0.72, rf"\textbf{{{head}}}", fontsize=11.5, va="center", **tex)
        ax.text(0.06, y0 + 0.57, r"\parbox{3.1in}{\raggedright " + body + "}", fontsize=8.6, va="top", **tex)
        ax.text(0.5, y0 + 0.135, eq, fontsize=11, ha="center", va="center", **tex)
        if i < 4:
            ax.add_patch(FancyArrowPatch((0.5, y0 - 0.005), (0.5, y0 - 0.115), arrowstyle="-|>", mutation_scale=10,
                                         color=S.MUTED, lw=1.2))


def main():
    S.use()
    os.makedirs(OUT, exist_ok=True)
    z = np.load(os.path.join(HERE, "cache/pythia_edges.npz"))
    edges = list(z["edges"])
    nrm = lambda v: v / np.abs(v).sum()
    delta = nrm(z["cl_after"]) - nrm(z["cl_before"])
    delta = np.where(z["cl_in_circuit"], delta, 0.0)          # CircuitLoRA: change within its own circuits
    cl = node_edges(edges, np.abs(delta), delta, N_TOP)
    # ContrastLoRA panel: one category (subtraction with borrow), its top 60 edges topped up with the 30 leaning
    # most toward failed problems; red drawn bolder (visual only). Adapters are still the pooled placement.
    i = list(z["cats"]).index("addsub/sub/borrow/101-300")
    allc = node_edges(edges, z["cat_differ"][i], z["cat_signed"][i], len(edges))   # 0 outside the circuit
    top = allc.head(60)
    co = pd.concat([top, allc[(allc.signed < 0) & ~allc.index.isin(top.index)].nsmallest(30, "signed")])
    co = co.reset_index(drop=True)
    co["score"] = np.where(co.signed < 0, np.minimum(co.score * 2.5, co.score.max()), co.score)
    # grey = the circuit itself: union of the before/after (CircuitLoRA) or solved/failed (ours) circuits
    # grey context = other circuit edges, ranked by attribution size (only those between shown nodes are drawn)
    circuit = lambda mag, m: (lambda d: d[d.score > 0])(node_edges(edges, np.where(m, mag, 0.0),
                                                                    np.where(m, mag, 0.0), len(edges)))
    cl_ghost = circuit(np.abs(nrm(z["cl_after"])) + np.abs(nrm(z["cl_before"])), z["cl_in_circuit"])
    co_ghost = circuit(np.abs(z["success"]) + np.abs(z["failure"]), z["in_circuit"])
    # core = the strongest 1% of all edges (by attribution size), which all fall inside the circuit
    def core(mag, m):
        keep = np.where(m & (mag >= np.quantile(mag, 0.99)), mag, 0.0)
        return (lambda d: d[d.score > 0])(node_edges(edges, keep, keep, len(edges)))
    cl_core = core(np.abs(nrm(z["cl_after"])) + np.abs(nrm(z["cl_before"])), z["cl_in_circuit"])
    co_core = core(np.abs(z["success"]) + np.abs(z["failure"]), z["in_circuit"])
    sets = json.load(open(os.path.join(RES, "nb4_final/step4.8_module_final/sets.json")))
    co_sel = chosen(sets["contrast_module/medium"]["placement"])
    cl_sel = chosen(json.load(open(os.path.join(RES, "nb4_final/step4.2_freeze/manifests/circuitlora_medium.json")))
                    ["target_modules"])

    fig = plt.figure(figsize=(13.33, 7.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.27, 0.73], hspace=0.32, wspace=0.05,
                          left=0.01, right=0.99, top=0.88, bottom=0.15)
    a2 = fig.add_subplot(gs[:, 0])
    a0, a1 = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    panel(a0, cl, cl_ghost, cl_core, cl_sel, "CircuitLoRA",
          "Fine-tunes the model once first, then picks the whole layers whose circuit changed the most (layers 0 and 4).",
          mono=S.METHOD["CircuitLoRA"])
    panel(a1, co, co_ghost, co_core, co_sel, "ContrastLoRA (ours)",
          "Uses only the untuned model, and picks single modules where solved and failed problems use the circuit differently.")
    pipeline(a2)

    handles = [Line2D([], [], color="#b9c0cc", lw=3, label="other circuit edges"),
               Line2D([], [], color=S.METHOD["CircuitLoRA"], lw=3, label="changed during fine-tuning"),
               Line2D([], [], color=S.SUCCESS, lw=3, label="stronger on solved problems"),
               Line2D([], [], color=S.FAILURE, lw=3, label="stronger on failed problems"),
               Patch(fc=S.GOLD, ec=S.INK, label=r"adapter (both methods $\approx$2.1M parameters)"),
               Line2D([], [], ls="", marker="s", ms=8, mfc=S.MLP_FILL, mec="#8d95a5", label="MLP"),
               Line2D([], [], ls="", marker="o", ms=8, mfc=S.BG, mec="#8d95a5", label="attention head")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.06), ncol=7, frameon=False, fontsize=9,
               handlelength=1.4, columnspacing=1.5)
    a1.text(0.0, -0.02, r"\parbox{9.1in}{\itshape Pythia-1.4B. Top: all six arithmetic categories, 70 highest-scoring edges. Bottom: subtraction "
            "with borrow, 60 highest-scoring edges plus the 30 leaning most toward failed problems; adapters were "
            "chosen from all six categories together. Head order within a layer is arbitrary.}", transform=a1.transAxes, fontsize=8.5,
            color=S.MUTED, va="top", style="italic")
    fig.text(0.012, 0.985, r"\textbf{ContrastLoRA: Update Placement Method}", fontsize=17, va="top")
    S.ai_note(fig, "Claude (Anthropic) helped write the relevant code and make the figures.")
    fig.savefig(os.path.join(OUT, "slide_locations.png"), dpi=300)
    print("ok")


if __name__ == "__main__":
    main()
