"""Master figure: CircuitLoRA vs ContrastLoRA placement (left), evaluated on RAFT HotpotQA with Llama-2-7B (right).

Drawn on one axes in inch coordinates (13.33 x 7.5). ContrastLoRA's score is the 'differ' definition actually used.
"""
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

import style as S
from circuit_graph import OUT

GOLD = "#e0a020"
PURPLE = S.METHOD["CircuitLoRA"]
COLS = [[0.0], [-0.45, 0.0, 0.45], [-0.45, 0.0, 0.45], [0.0]]
EDGES = [((a, i), (a + 1, j)) for a in range(3) for i in range(len(COLS[a])) for j in range(len(COLS[a + 1]))]


def net(ax, x0, y0, color=None, strong=(), dashed=(), w=1.5):
    """Tiny 4-column network centred at (x0, y0). `strong` edges in `color`, `dashed` edges in `color` dashed."""
    xs = [x0 - w / 2 + k * w / 3 for k in range(4)]
    for e in EDGES:
        (a, i), (b, j) = e
        p = ([xs[a], xs[b]], [y0 + COLS[a][i], y0 + COLS[b][j]])
        if e in strong:
            ax.plot(*p, color=color, lw=2.4, zorder=2, solid_capstyle="round")
        elif e in dashed:
            ax.plot(*p, color=color, lw=2.2, ls=(0, (2, 1.5)), zorder=2)
        else:
            ax.plot(*p, color="#c4c9d2", lw=0.9, zorder=1)
    for a, col in enumerate(COLS):
        for yy in col:
            ax.scatter(xs[a], y0 + yy, s=34, color=S.BG, edgecolor=S.INK, lw=1, zorder=3)


def arrow(ax, p0, p1, color=S.MUTED, rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11, color=color, lw=1.2,
                                 connectionstyle=f"arc3,rad={rad}"))


def box(ax, x, y, w, h, ec=S.LINE, fc=S.BG, lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=ec, lw=lw))


def grid(ax, x0, y0, on, color, rows=6, cols=7, cell=0.2, labels=False):
    for r in range(rows):
        for c in range(cols):
            ax.add_patch(Rectangle((x0 + c * cell, y0 + (rows - 1 - r) * cell), cell * 0.88, cell * 0.8,
                                   fc=color if (r, c) in on else "#eceef2", ec="none"))
    if labels:
        for c, t in enumerate("qkvogud"):
            ax.text(x0 + c * cell + cell * 0.44, y0 + rows * cell + 0.05, t, fontsize=8.5, ha="center",
                    va="bottom", color=S.MUTED, style="italic")


def doc(ax, x, y, fc, ec, lab, w=0.42, h=0.55):
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h - 0.12), (x + w - 0.12, y + h), (x, y + h)],
                         fc=fc, ec=ec, lw=1.1))
    for k in range(3):
        ax.plot([x + 0.07, x + w - 0.09], [y + 0.14 + k * 0.1] * 2, color=ec, lw=0.8)
    ax.text(x + w / 2, y - 0.08, lab, fontsize=9, ha="center", va="top")


def main():
    S.use()
    fig = plt.figure(figsize=(13.33, 7.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13.33)
    ax.set_ylim(0, 7.5)
    ax.axis("off")
    fig.text(0.012, 0.985, r"\textbf{Overview}", fontsize=17, va="top")

    # CircuitLoRA row
    ax.text(0.35, 6.55, r"\textbf{CircuitLoRA (baseline)}", fontsize=13, color=PURPLE)
    net(ax, 1.15, 5.55)
    ax.text(1.15, 4.85, "base model", fontsize=9, ha="center")
    arrow(ax, (2.0, 5.55), (3.0, 5.55))
    ax.text(2.5, 5.8, "extra fine-tune", fontsize=9, ha="center", style="italic")
    ax.text(2.5, 5.25, r"(LoRA, $r=2$)", fontsize=9, ha="center")
    net(ax, 3.85, 5.55, PURPLE, strong={((0, 0), (1, 0)), ((1, 0), (2, 1)), ((2, 1), (3, 0))})
    ax.text(3.85, 4.85, "fine-tuned model", fontsize=9, ha="center")
    arrow(ax, (4.7, 5.55), (5.2, 5.55))
    box(ax, 5.25, 5.05, 2.25, 1.0)
    ax.text(6.375, 5.8, "edge change per layer", fontsize=9.5, ha="center")
    ax.text(6.375, 5.38, r"$\Delta_\ell = \sum_{e \in \ell} |s_e^{\mathrm{after}} - s_e^{\mathrm{before}}|$",
            fontsize=11, ha="center")
    arrow(ax, (7.55, 5.55), (8.05, 5.55))
    grid(ax, 8.1, 4.95, {(1, c) for c in range(7)} | {(3, c) for c in range(7)}, PURPLE)
    ax.text(8.8, 4.78, "top whole layers", fontsize=9, ha="center", va="top")

    # ContrastLoRA row
    ax.text(0.35, 3.75, r"\textbf{ContrastLoRA (ours): base model only}", fontsize=13, color=GOLD)
    net(ax, 1.15, 2.7, S.SUCCESS, strong={((0, 0), (1, 1)), ((1, 1), (2, 1)), ((2, 1), (3, 0))})
    ax.text(1.15, 2.0, r"solved problems $S$", fontsize=9, ha="center")
    ax.text(2.5, 2.7, "vs.", fontsize=10, ha="center", va="center")
    net(ax, 3.85, 2.7, S.FAILURE, dashed={((0, 0), (1, 2)), ((1, 2), (2, 2)), ((2, 2), (3, 0))})
    ax.text(3.85, 2.0, r"failed problems $F$", fontsize=9, ha="center")
    arrow(ax, (4.7, 2.7), (5.2, 2.7))
    box(ax, 5.25, 2.2, 2.25, 1.0, ec=GOLD, fc="#fdf8ec", lw=1.4)
    ax.text(6.375, 2.95, "used differently on solved vs. failed", fontsize=9.5, ha="center")
    ax.text(6.375, 2.53, r"$w_e = \bigl|\,\bar s_e^{S} - \bar s_e^{F}\bigr|$", fontsize=11.5, ha="center")
    arrow(ax, (7.55, 2.7), (8.05, 2.7))
    grid(ax, 8.1, 2.1, {(0, 2), (1, 5), (1, 6), (3, 0), (4, 3), (4, 4)}, GOLD, labels=True)
    ax.text(8.8, 1.93, "top single modules", fontsize=9, ha="center", va="top")

    # divider + RAFT evaluation
    ax.plot([9.85, 9.85], [0.6, 6.9], color=S.LINE, lw=1)
    ax.text(10.15, 6.55, r"\textbf{Evaluate on RAFT}", fontsize=13)
    ax.text(10.15, 6.25, "Llama-2-7B, HotpotQA", fontsize=10.5)
    box(ax, 10.2, 5.25, 0.5, 0.55, ec=S.INK)
    ax.text(10.45, 5.52, r"$Q$", fontsize=12, ha="center", va="center")
    ax.text(10.45, 5.17, "question", fontsize=9, ha="center", va="top")
    doc(ax, 11.0, 5.25, "#e3eef8", S.SUCCESS, "gold doc")
    for k in range(3):
        doc(ax, 11.7 + k * 0.5, 5.25, S.BG, "#9aa3b5", "distractors" if k == 1 else "")
    arrow(ax, (11.2, 4.75), (11.2, 4.25), color=S.INK)
    box(ax, 10.2, 3.05, 3.0, 1.15, ec=S.INK, lw=1.3)
    ax.text(11.7, 3.85, r"\textbf{Llama-2-7B + adapters}", fontsize=11, ha="center")
    for k in range(9):
        ax.add_patch(Rectangle((10.65 + k * 0.23, 3.3), 0.19, 0.19, fc=GOLD if k in (1, 4, 6) else "#eceef2",
                               ec="none"))
    arrow(ax, (11.7, 3.0), (11.7, 2.5), color=S.INK)
    box(ax, 10.2, 1.4, 3.0, 1.05)
    ax.text(11.7, 2.1, r"quote evidence $\rightarrow$ final answer", fontsize=10.5, ha="center", style="italic",
            color=S.SUCCESS)
    ax.text(11.7, 1.68, "scored by exact match and token F1", fontsize=9.5, ha="center")
    arrow(ax, (9.55, 5.4), (10.15, 3.85), color=PURPLE, rad=-0.2)
    arrow(ax, (9.55, 2.6), (10.15, 3.4), color=GOLD, rad=0.2)
    ax.text(11.7, 0.85, r"\parbox{3.1in}{\centering\itshape Same RAFT data and parameter budget for standard LoRA, "
            r"Random, CircuitLoRA and ContrastLoRA.}", fontsize=9, ha="center", va="center", color=S.MUTED)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "slide_overview.png"), dpi=300)
    print("ok")


if __name__ == "__main__":
    main()
