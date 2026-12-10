"""Slide body: 'ContrastLoRA + RAFT: Update Placement on Llama-2-7B'.

Left: the four steps on RAFT, in the same boxed style as the Pythia locations slide. Right: the RAFT task and where each
method spends the same 4,194,304-parameter budget over Llama-2's 32 layers x {q, v}. Settings from HANDOFF_RAFT.md;
CircuitLoRA's layers from RAFT/configs/circuitlora_manifest.json; ContrastLoRA's from NB6's manifest if present.
"""
import json
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

import style as S
from circuit_graph import OUT

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CFG = os.path.join(ROOT, "RAFT/configs")
GOLD = "#e0a020"

STEPS = [
    ("RAFT prompt", r"Question, its gold document and distractor documents; the model quotes evidence, then answers.",
     r"$x = (Q,\ d_{\mathrm{gold}},\ d_1, \dots, d_k)$"),
    ("Label", r"Run the untuned Llama-2-7B on calibration questions; split them by token F1 into solved and failed.",
     r"$S = \{x : \mathrm{solved}\},\quad F = \{x : \mathrm{failed}\}$"),
    ("Contrast", r"EAP-IG on each question, with the gold document replaced by distractor text as the corrupted input.",
     r"$w_e = \bigl|\,\bar s_e^{S} - \bar s_e^{F}\bigr|$"),
    ("Fill the budget", r"Rank-32 adapters on the highest-scoring query and value modules until the budget is used.",
     r"$16 \times 32 \times (4096 + 4096) = 4{,}194{,}304$"),
]


def pipeline(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 4)
    ax.axis("off")
    for i, (head, body, eq) in enumerate(STEPS):
        y0 = 3 - i + 0.04
        key = i == 2
        ax.add_patch(FancyBboxPatch((0.02, y0), 0.96, 0.88, boxstyle="round,pad=0.0,rounding_size=0.04",
                                    fc="#fdf8ec" if key else S.BG, ec=S.GOLD if key else S.LINE, lw=1.4 if key else 1.0))
        ax.add_patch(FancyBboxPatch((0.02, y0), 0.96, 0.27, boxstyle="round,pad=0.0,rounding_size=0.04",
                                    fc="#f6edd2" if key else S.BLOCK, ec="none"))
        ax.scatter([0.085], [y0 + 0.72], s=230, c=S.GOLD if key else S.INK, zorder=3)
        ax.text(0.085, y0 + 0.72, rf"\textbf{{{i + 1}}}", fontsize=9.5, ha="center", va="center", zorder=4,
                color=S.INK if key else S.BG)
        ax.text(0.15, y0 + 0.72, rf"\textbf{{{head}}}", fontsize=11.5, va="center")
        ax.text(0.06, y0 + 0.57, r"\parbox{3.1in}{\raggedright " + body + "}", fontsize=8.6, va="top")
        ax.text(0.5, y0 + 0.135, eq, fontsize=10.5, ha="center", va="center")
        if i < 3:
            ax.add_patch(FancyArrowPatch((0.5, y0 - 0.005), (0.5, y0 - 0.115), arrowstyle="-|>", mutation_scale=10,
                                         color=S.MUTED, lw=1.2))


def doc(ax, x, y, fc, ec, lab, w=0.5, h=0.62):
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h - 0.14), (x + w - 0.14, y + h), (x, y + h)],
                         fc=fc, ec=ec, lw=1.1))
    for k in range(3):
        ax.plot([x + 0.08, x + w - 0.1], [y + 0.16 + k * 0.12] * 2, color=ec, lw=0.8)
    if lab:
        ax.text(x + w / 2, y - 0.1, lab, fontsize=9, ha="center", va="top")


def task(ax):
    """Question + gold + distractors -> Llama-2-7B + adapters -> quoted evidence and answer."""
    ax.set_xlim(0, 8.4)
    ax.set_ylim(0, 1.6)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.05, 0.55), 0.55, 0.62, boxstyle="round,pad=0,rounding_size=0.05", fc=S.BG,
                                ec=S.INK, lw=1.1))
    ax.text(0.325, 0.86, r"$Q$", fontsize=12, ha="center", va="center")
    ax.text(0.325, 0.45, "question", fontsize=9, ha="center", va="top")
    doc(ax, 0.9, 0.55, "#e3eef8", S.SUCCESS, "gold")
    for k in range(3):
        doc(ax, 1.6 + k * 0.6, 0.55, S.BG, "#9aa3b5", "distractors" if k == 1 else "")
    ax.add_patch(FancyArrowPatch((3.5, 0.86), (4.0, 0.86), arrowstyle="-|>", mutation_scale=11, color=S.INK, lw=1.2))
    ax.add_patch(FancyBboxPatch((4.05, 0.55), 1.75, 0.62, boxstyle="round,pad=0,rounding_size=0.05", fc=S.BG,
                                ec=S.INK, lw=1.2))
    ax.text(4.925, 0.86, r"\textbf{Llama-2-7B} + adapters", fontsize=9.5, ha="center", va="center")
    ax.add_patch(FancyArrowPatch((5.85, 0.86), (6.35, 0.86), arrowstyle="-|>", mutation_scale=11, color=S.INK, lw=1.2))
    ax.text(6.4, 0.97, r"quote evidence $\rightarrow$ answer", fontsize=9.5, va="center", color=S.SUCCESS,
            style="italic")
    ax.text(6.4, 0.7, "scored by exact match, token F1", fontsize=8.5, va="center", color=S.MUTED)


def budget(ax):
    """32 layers x {q, v}: where each method puts the same budget."""
    cl = json.load(open(os.path.join(CFG, "circuitlora_manifest.json")))["target_modules"]
    path = os.path.join(CFG, "nb6/manifest_contrastlora.json")
    co = json.load(open(path))["target_modules"] if os.path.exists(path) else None
    cells = lambda names: {(int(n.split("layers.")[1].split(".")[0]), 0 if n.endswith("q_proj") else 1) for n in names}
    rows = [("standard LoRA", {(L, m) for L in range(32) for m in (0, 1)}, "all 64 q/v modules, rank 8", "#b9c0cc"),
            ("CircuitLoRA", cells(cl), "q/v in 8 whole layers, rank 32", S.METHOD["CircuitLoRA"]),
            ("ContrastLoRA", cells(co) if co else None, "16 single q/v modules, rank 32", GOLD)]
    ax.set_xlim(-6.2, 42.5)
    ax.set_ylim(-0.6, 3 * 1.3 + 0.5)
    ax.axis("off")
    for i, (name, on, sub, col) in enumerate(rows):
        y = (2 - i) * 1.3
        ax.text(-0.6, y + 0.45, name, fontsize=10, ha="right", va="center",
                weight="bold" if name == "ContrastLoRA" else "normal")
        for L in range(32):
            for m in (0, 1):
                hit = on is not None and (L, m) in on
                ax.add_patch(Rectangle((L + 0.06, y + 0.5 - m * 0.45), 0.88, 0.4, fc=col if hit else S.BLOCK,
                                       ec="#d5d9e0" if on is None else "none", lw=0,
                                       hatch="////" if on is None else None))
        ax.text(32.5, y + 0.45, sub, fontsize=8.5, va="center", color=S.MUTED)
    for L in (0, 8, 16, 24, 31):
        ax.text(L + 0.5, 3 * 1.3 - 0.25, str(L), fontsize=8, ha="center", va="bottom", color=S.MUTED)
    ax.text(-0.6, 3 * 1.3 - 0.25, "layer", fontsize=8, ha="right", va="bottom", color=S.MUTED)
    ax.text(-0.6, -0.35, "each layer: q (top), v (bottom)", fontsize=8, ha="left", va="top", color=S.MUTED)


def main():
    S.use()
    fig = plt.figure(figsize=(13.33, 7.5))
    fig.text(0.012, 0.985, r"\textbf{ContrastLoRA + RAFT: Update Placement on Llama-2-7B}", fontsize=17, va="top")
    pipeline(fig.add_axes([0.01, 0.06, 0.27, 0.82]))
    fig.text(0.32, 0.86, r"\textbf{The RAFT task}", fontsize=13, va="bottom")
    task(fig.add_axes([0.32, 0.62, 0.66, 0.22]))
    fig.text(0.32, 0.5, r"\textbf{Same budget: 4,194,304 trainable parameters}", fontsize=13, va="bottom")
    budget(fig.add_axes([0.32, 0.12, 0.66, 0.36]))
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "slide_raft_method.png"), dpi=300)
    print("ok")


if __name__ == "__main__":
    main()
