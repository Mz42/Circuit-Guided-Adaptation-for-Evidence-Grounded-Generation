"""Slide body: 'Real-World Connection: Question Answering over Private Documents'.

Left to right: a private document collection -> retrieval picks the relevant document plus distractors -> Llama-2-7B
with adapters trained RAFT-style -> an answer that quotes its evidence, so a person can check it.
"""
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

import style as S
from circuit_graph import OUT

GOLD = "#e0a020"


def doc(ax, x, y, fc, ec, w=0.75, h=0.95, lines=4):
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h - 0.18), (x + w - 0.18, y + h), (x, y + h)],
                         fc=fc, ec=ec, lw=1.1, zorder=2))
    for k in range(lines):
        ax.plot([x + 0.1, x + w - 0.12], [y + 0.18 + k * 0.15] * 2, color=ec, lw=0.8, zorder=3)


def arrow(ax, p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=12, color=S.INK, lw=1.3))


def main():
    S.use()
    fig = plt.figure(figsize=(13.33, 7.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13.33)
    ax.set_ylim(0, 7.5)
    ax.axis("off")
    fig.text(0.012, 0.985, r"\textbf{Real-World Connection: Question Answering over Private Documents}", fontsize=17,
             va="top")

    # 1. private collections
    for y0, name, items in ((4.3, "Legal research", "cases, statutes, briefs"),
                            (1.6, "Company knowledge", "policies, manuals, reports")):
        ax.text(0.5, y0 + 1.55, rf"\textbf{{{name}}}", fontsize=12)
        for k in range(3):
            doc(ax, 0.5 + k * 0.28, y0 + 0.1 - k * 0.12, S.BG, "#9aa3b5")
        ax.text(0.5, y0 - 0.35, items, fontsize=9.5, color=S.MUTED)
        arrow(ax, (2.2, y0 + 0.5), (3.4, 3.75))

    # 2. retrieval
    ax.text(3.6, 5.4, r"\textbf{Retrieval}", fontsize=12)
    ax.add_patch(FancyBboxPatch((3.55, 2.6), 2.6, 2.5, boxstyle="round,pad=0,rounding_size=0.08", fc=S.BLOCK,
                                ec="none"))
    doc(ax, 3.8, 3.4, "#e3eef8", S.SUCCESS)
    ax.text(4.175, 3.25, "relevant", fontsize=9, ha="center", va="top")
    for k in range(2):
        doc(ax, 4.75 + k * 0.62, 3.55 - k * 0.12, S.BG, "#9aa3b5", w=0.6, h=0.78, lines=3)
    ax.text(5.35, 3.25, "distractors", fontsize=9, ha="center", va="top")
    ax.text(4.85, 2.75, "the model must pick out the right one", fontsize=8.5, ha="center", color=S.MUTED)
    arrow(ax, (6.25, 3.85), (6.95, 3.85))

    # 3. tuned model
    ax.text(7.05, 5.4, r"\textbf{Fine-tuned model}", fontsize=12)
    ax.add_patch(FancyBboxPatch((7.0, 2.6), 2.5, 2.5, boxstyle="round,pad=0,rounding_size=0.08", fc=S.BG,
                                ec=S.INK, lw=1.3))
    ax.text(8.25, 4.65, r"\textbf{Llama-2-7B}", fontsize=11.5, ha="center")
    for r in range(4):
        for c in range(8):
            ax.add_patch(Rectangle((7.3 + c * 0.24, 3.1 + r * 0.32), 0.19, 0.24,
                                   fc=GOLD if (r, c) in {(0, 1), (1, 5), (2, 3), (3, 6), (3, 0)} else "#eceef2",
                                   ec="none"))
    ax.text(8.25, 2.75, "adapters on a few chosen modules", fontsize=8.5, ha="center", color=S.MUTED)
    arrow(ax, (9.6, 3.85), (10.3, 3.85))

    # 4. checkable answer
    ax.text(10.4, 5.4, r"\textbf{Answer with its source}", fontsize=12)
    doc(ax, 10.45, 2.6, S.BG, S.INK, w=2.3, h=2.5, lines=0)
    ax.text(10.65, 4.7, "Answer: ...", fontsize=10)
    ax.add_patch(Rectangle((10.6, 3.65), 2.0, 0.6, fc="#e3eef8", ec="none"))
    ax.text(10.7, 3.95, r"``quoted evidence''", fontsize=9.5, va="center", color=S.SUCCESS, style="italic")
    ax.text(10.65, 3.2, "from: relevant document", fontsize=8.5, color=S.MUTED)
    ax.text(11.6, 2.25, "a person can check the quote", fontsize=9, ha="center", color=S.MUTED)

    ax.text(6.67, 0.9, r"\parbox{9in}{\centering\itshape Fits collections that are private, fixed and need answers "
            r"people can audit: the model is tuned once on the collection, and each answer points to its evidence.}",
            fontsize=10, ha="center", va="center", color=S.MUTED)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "slide_realworld.png"), dpi=300)
    print("ok")


if __name__ == "__main__":
    main()
