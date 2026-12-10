"""Slide body: 'Results: RAFT HotpotQA (Llama-2-7B)'.

Numbers transcribed from Jaden's RAFT results slide (200 HotpotQA questions, matched LoRA budget, same prompt and
answer parser). Left: exact match and token F1 per method. Right: parse rate, and exact match among parsed answers
(derived: EM / parse rate, assuming an unparsed answer scores 0).
"""
import os

import matplotlib.pyplot as plt
import numpy as np

import style as S
from circuit_graph import OUT

# method: (exact match, token F1, parse rate), all % of 200 questions
RAFT = {"Standard LoRA": (33.1, 43.89, 81.7), "Random (mean)": (30.13, 40.56, 79.6),
        "CircuitLoRA": (26.9, 35.85, 67.3), "ContrastLoRA": (22.5, 29.89, 52.9), "untuned": (3.4, 6.25, 23.8)}
COL = {"Standard LoRA": S.INK, "Random (mean)": "#8a919c", "CircuitLoRA": S.METHOD["CircuitLoRA"],
       "ContrastLoRA": "#e0a020", "untuned": "#c9ced8"}


def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c4c9d2")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#eceef2", lw=0.8)
    ax.set_axisbelow(True)


def bars(ax, k, xmax, title, labels=True, fmt="{:.1f}"):
    names = list(RAFT)
    y = np.arange(len(names))[::-1]
    v = [RAFT[n][k] for n in names]
    ax.barh(y, v, height=0.62, color=[COL[n] for n in names])
    for yi, vi in zip(y, v):
        ax.text(vi + xmax * 0.015, yi, fmt.format(vi), fontsize=9.5, va="center")
    ax.set_yticks(y, names if labels else [], fontsize=10)
    for t, n in zip(ax.get_yticklabels(), names):
        t.set_fontweight("bold" if n == "ContrastLoRA" else "normal")
    ax.set_xlim(0, xmax)
    ax.tick_params(labelsize=8.5)
    ax.set_title(title, fontsize=11, loc="left")
    clean(ax)


def main():
    S.use()
    fig = plt.figure(figsize=(13.33, 7.5))
    fig.text(0.012, 0.985, r"\textbf{Results: RAFT HotpotQA (Llama-2-7B)}", fontsize=17, va="top")
    gs = fig.add_gridspec(1, 4, left=0.12, right=0.97, top=0.8, bottom=0.3, wspace=0.18)
    bars(fig.add_subplot(gs[0]), 0, 50, r"exact match (\%)")
    bars(fig.add_subplot(gs[1]), 1, 50, r"token F1 (\%)", labels=False)
    bars(fig.add_subplot(gs[2]), 2, 100, r"answers in the expected format (\%)", labels=False)
    ax = fig.add_subplot(gs[3])
    names = list(RAFT)
    y = np.arange(len(names))[::-1]
    v = [RAFT[n][0] / RAFT[n][2] * 100 for n in names]
    ax.barh(y, v, height=0.62, color=[COL[n] for n in names])
    for yi, vi in zip(y, v):
        ax.text(vi + 1, yi, f"{vi:.1f}", fontsize=9.5, va="center")
    ax.set_yticks(y, [])
    ax.set_xlim(0, 50)
    ax.tick_params(labelsize=8.5)
    ax.set_title(r"exact match among those (\%)", fontsize=11, loc="left")
    clean(ax)
    fig.text(0.12, 0.86, r"\textbf{Scores}", fontsize=13, va="bottom")
    fig.text(0.12 + 0.5 * 0.85 + 0.03, 0.86, r"\textbf{Where the gap comes from}", fontsize=13, va="bottom")
    fig.text(0.12, 0.2, r"\parbox{11.2in}{ContrastLoRA's answers parse only 52.9\% of the time; on those that parse, "
             r"its exact match (42.5\%) matches the other methods (38--43\%).}", fontsize=10.5, va="top")
    fig.text(0.12, 0.07, r"\parbox{11.2in}{\itshape 200 HotpotQA questions, same prompt and answer parser for every "
             r"method, matched LoRA parameter budget. Right-most panel = exact match / parse rate, treating an "
             r"unparsed answer as wrong. With 200 questions a paired difference has a 95\% CI of about $\pm$8 points.}",
             fontsize=8.5, color=S.MUTED, va="top")
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "slide_raft_results.png"), dpi=300)
    print("ok")


if __name__ == "__main__":
    main()
