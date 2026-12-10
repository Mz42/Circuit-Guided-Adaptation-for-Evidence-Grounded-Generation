"""Slide body: 'Experimental Methods'.

Three things that shaped the method:
  Placement unit             random placements on validation as a barcode, sorted by accuracy (NB3 3.1/3.2)
  Faithfulness               how it is measured, then our circuits (NB2 2.5) and CircuitLoRA's on one scale
  Which edges count as weak  the four definitions as regions of the solved / failed circuits, with validation accuracy
                              (NB3 3.3) and the NB2 go/no-go result
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Rectangle

import style as S
from circuit_graph import OUT, bezier, full_positions, node_edges
from matplotlib.collections import LineCollection

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
GRAY = "#8a919c"
LIGHT = "#d5d9e0"
PICK = "#e0a020"
CATS = {"addsub/add/carry/1-100": "add, carry", "addsub/add/nocarry/301-500": "add, no carry",
        "addsub/sub/borrow/101-300": "sub, borrow", "addsub/sub/noborrow/301-500": "sub, no borrow",
        "function/slope1-10": "function, slope 1--10", "function/slope11-20": "function, slope 11--20"}


def title(ax, q, y=1.05):
    ax.text(0.0, y, rf"\textbf{{{q}}}", transform=ax.transAxes, fontsize=13, va="bottom")


def clean(ax, left=True):
    for s in ("top", "right") + (() if left else ("left",)):
        ax.spines[s].set_visible(False)
    for s in ax.spines.values():
        s.set_color("#c4c9d2")


def layer_row(ax, on, labels):
    """One layer as its four modules side by side; gold = adapted."""
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, (m, o) in enumerate(zip(["QKV", "attn out", "MLP in", "MLP out"], on)):
        ax.add_patch(Rectangle((i + 0.05, 0.25), 0.9, 0.5, fc=S.GOLD if o else S.BG, ec=S.LINE, lw=0.8))
        if labels:
            ax.text(i + 0.5, 0.85, m, fontsize=8, ha="center", va="bottom", color=S.MUTED)


def placement_runs():
    r = pd.read_csv(os.path.join(RES, "runs_nb3.csv"))
    r = r[(r.eval_split == "validation") & (r.budget == "medium")]
    layer = r[(r.step == "3.2_pilot") & r.method.str.startswith("random_layer")].acc.values
    module = pd.concat([r[(r.step == "3.1_lr") & (r.lr == 8e-4)],
                        r[(r.step == "3.2_pilot") & r.method.isin([f"random0{k}" for k in range(2, 7)]) & (r.seed == 0)]])
    seeds = r[(r.step == "3.2_pilot") & (r.method == "random07")].acc.values
    return layer, module.acc.values, seeds


def strip(ax, v, seeds, bottom):
    ax.axvspan(seeds.min(), seeds.max(), color="#eceef2", lw=0, zorder=0)
    ax.plot([v.min(), v.max()], [0, 0], color=LIGHT, lw=6, solid_capstyle="round", zorder=1)
    ax.scatter(v, np.zeros(len(v)), s=45, color=GRAY, edgecolor=S.BG, lw=1.1, zorder=3)
    ax.set_xlim(34, 86)
    ax.set_ylim(-0.6, 0.6)
    ax.set_yticks([])
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#c4c9d2")
    if bottom:
        ax.set_xticks(range(40, 90, 10))
        ax.tick_params(labelsize=8.5)
        ax.set_xlabel(r"validation accuracy (\%), each dot = one random placement", fontsize=8.5)
    else:
        ax.set_xticks([])


def placement(fig):
    """Variant B: random whole layers vs random single modules on validation; the late-layer failures called out."""
    lay, mod, seeds = placement_runs()
    fig.text(0.03, 0.86, r"\textbf{Placement unit: whole layers or single modules?}", fontsize=13, va="bottom")
    ax = fig.add_axes([0.15, 0.6, 0.33, 0.2])
    ax.axvspan(seeds.min(), seeds.max(), color="#eceef2", lw=0, zorder=0)
    ax.text(seeds.mean(), 1.75, "seed noise", fontsize=8.5, ha="center", va="bottom", color=S.MUTED)
    for y, v in ((1, lay), (0, mod)):
        ax.plot([v.min(), v.max()], [y, y], color=LIGHT, lw=7, solid_capstyle="round", zorder=1)
        ax.scatter(v, np.full(len(v), y), s=60, color=GRAY, edgecolor=S.BG, lw=1.2, zorder=3)
    for acc, lay_ in ((38.1, "20, 22"), (45.0, "18, 23")):
        ax.scatter([acc], [1], s=90, color=S.FAILURE, edgecolor=S.BG, lw=1.2, zorder=4)
    ax.text(41.5, 1.35, r"only late layers (18--23)", fontsize=9, ha="center", va="bottom", color=S.FAILURE)
    ax.text(86.5, 0, r"$\leftarrow$ used", fontsize=9.5, va="center")
    ax.set_yticks([1, 0], ["random\nwhole layers", "random\nsingle modules"], fontsize=10)
    ax.set_xlim(34, 86)
    ax.set_ylim(-0.6, 1.9)
    ax.set_xticks(range(40, 90, 10))
    ax.tick_params(axis="y", length=0, labelsize=10)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_xlabel(r"validation accuracy (\%), medium budget; each dot = one random placement", fontsize=8.5)
    ax.grid(axis="x", color="#eceef2", lw=0.8)
    clean(ax, left=False)


def strip24(ax, y, on):
    for L in range(24):
        ax.add_patch(Rectangle((L + 0.08, y), 0.84, 0.72, fc=S.BLOCK, ec="none"))
        for m in range(4):
            if (L, m) in on:
                ax.add_patch(Rectangle((L + 0.08, y + 0.54 - m * 0.18), 0.84, 0.18, fc=S.GOLD, ec="none"))


def placement_sets(fig):
    """Variant A: ContrastLoRA's own picks in each unit at each budget, with test accuracy."""
    import json
    kind = {"attention.query_key_value": 0, "attention.dense": 1, "mlp.dense_h_to_4h": 2, "mlp.dense_4h_to_h": 3}
    sets = json.load(open(os.path.join(RES, "nb4_final/step4.8_module_final/sets.json")))
    mods = {b: {(int(k.split("layers.")[1].split(".")[0]), kind[k.split("layers.")[1].split(".", 1)[1]])
                for k in sets[f"contrast_module/{b}"]["placement"]} for b in ("small", "medium", "large")}
    lays = {"small": [0], "medium": [0, 13], "large": [0, 11, 13, 14, 15]}
    r = pd.read_csv(os.path.join(RES, "runs_nb4.csv"))
    r = r[r.eval_split == "test"]
    acc_l = {b: r[(r.step == "4.3_selected") & (r.method == "contrast") & (r.budget == b)].acc.mean() for b in lays}
    acc_m = {"small": r[(r.step == "4.8_module_final") & (r.method == "contrast_module") & (r.budget == "small")].acc.mean()}
    for b in ("medium", "large"):
        acc_m[b] = r[(r.step == "4.7_modules") & (r.method == "contrast_module") & (r.budget == b)].acc.mean()
    fig.text(0.03, 0.86, r"\textbf{Placement unit: whole layers or single modules?}", fontsize=13, va="bottom")
    ax = fig.add_axes([0.03, 0.5, 0.49, 0.34])
    ax.set_xlim(-6.5, 28)
    ax.set_ylim(-0.3, 9.3)
    ax.axis("off")
    for g, b in enumerate(("small", "medium", "large")):
        y0 = 6.2 - g * 3.1
        ax.text(-6.4, y0 + 1.25, rf"\textbf{{{b}}}", fontsize=10, va="center")
        for dy, lab, on, acc in ((1.0, "whole layers", {(L, m) for L in lays[b] for m in range(4)}, acc_l[b]),
                                 (0.0, "single modules", mods[b], acc_m[b])):
            ax.text(-0.3, y0 + dy + 0.36, lab, fontsize=8.5, ha="right", va="center", color=S.MUTED)
            strip24(ax, y0 + dy, on)
            ax.text(24.4, y0 + dy + 0.36, f"{acc:.1f}\\%", fontsize=9.5, va="center",
                    weight="bold" if acc == max(acc_l[b], acc_m[b]) else "normal")
    for L in (0, 6, 12, 18, 23):
        ax.text(L + 0.5, 9.0, str(L), fontsize=8, ha="center", va="bottom", color=S.MUTED)
    ax.text(12, 9.5, "layer (each cell: QKV, attn out, MLP in, MLP out from top)", fontsize=8.5, ha="center",
            va="bottom", color=S.MUTED)
    ax.text(26.6, 9.0, "test", fontsize=8, ha="center", va="bottom", color=S.MUTED)


def model_graph(ax, P, bg, circ, full):
    """Whole model grid (24 layers x 16 heads + MLP row). bg = random sample of all edges, circ = strongest
    circuit edges. full=True: everything active (ink). Else only the circuit is ink; the rest is faded."""
    seg = lambda d: [bezier(P[s], P[t], 0.0, 12) for s, t in zip(d.src, d.dst)]
    ax.add_collection(LineCollection(seg(bg), colors=S.INK if full else "#dfe2e8", lw=0.4,
                                     alpha=0.3 if full else 0.8, zorder=1))
    ax.add_collection(LineCollection(seg(circ), colors=S.INK, lw=0.4 if full else 0.9,
                                     alpha=0.3 if full else 0.85, zorder=2))
    hot = set(circ.src) | set(circ.dst)
    for n, (px, py) in P.items():
        if n in ("input", "logits"):
            continue
        lit = full or n in hot
        ax.scatter(px, py, s=6 if lit else 5, marker="s" if n.startswith("m") else "o", lw=0,
                   color=S.INK if lit else "#c9ced8", zorder=3)
    for n, t, ha, dx in (("input", "input", "right", -0.5), ("logits", "answer", "left", 0.5)):
        ax.scatter(*P[n], s=45, color=S.INK, zorder=4)
        ax.text(P[n][0] + dx, P[n][1], t, fontsize=8, ha=ha, va="center")
    ax.set_xlim(-4.2, 28.4)
    ax.set_ylim(-1.2, 1.1)
    ax.axis("off")


def faithfulness(fig):
    z = np.load(os.path.join(HERE, "cache/pythia_edges.npz"))
    edges = list(z["edges"])
    mag = np.abs(z["success"]) + np.abs(z["failure"])
    allE = node_edges(edges, mag, z["in_circuit"].astype(float), len(edges))
    circ = allE[allE.signed > 0].head(110)                         # strongest circuit edges
    bg = allE.sample(700, random_state=0)                          # a random sample of the whole model's edges
    P = full_positions(circ)
    c = pd.read_csv(os.path.join(RES, "nb2_signal/step2.5_circuits/circuits.csv"))
    v = c[["faith_success", "faith_failure"]].values
    fig.text(0.56, 0.86, r"\textbf{Faithfulness: does the circuit alone reproduce the model?}", fontsize=13,
             va="bottom")
    for x0, lab, full, val, txt in ((0.56, "full model: every edge active", True, 100, "100\\%"),
                                    (0.775, "circuit only: other edges corrupted", False, v.mean(),
                                     f"{v.min():.0f}--{v.max():.0f}\\%")):
        g = fig.add_axes([x0, 0.62, 0.17, 0.19])
        model_graph(g, P, bg, circ, full)
        fig.text(x0, 0.825, lab, fontsize=9.5, va="bottom")
        b = fig.add_axes([x0, 0.56, 0.155, 0.03])
        b.barh([0], [100], color="#eceef2", height=1)
        b.barh([0], [val], color=S.INK if full else S.GOLD, height=1)
        if not full:
            b.axvline(70, color=S.INK, lw=1, ls=(0, (2, 2)))
            b.text(70, -0.9, r"CircuitLoRA's bar (70\%)", fontsize=8, ha="center", va="top", color=S.MUTED)
        b.text(102, 0, txt, fontsize=10, va="center", weight="bold")
        b.set_xlim(0, 100)
        b.set_ylim(-0.5, 0.5)
        b.axis("off")
    fig.text(0.56, 0.595, "answer recovered", fontsize=8.5, color=S.MUTED, va="bottom")


def placement_c(fig):
    """Variant C: placement matters (spread >> seed noise) and whole layers can collapse."""
    lay, mod, seeds = placement_runs()
    fig.text(0.03, 0.86, r"\textbf{Placement matters, and whole layers can collapse}", fontsize=13, va="bottom")
    fig.text(0.03, 0.835, r"Same 2.1M trainable parameters each time, only \emph{where} they go changes "
             r"(7 random placements per unit, validation)", fontsize=9, color=S.MUTED, va="bottom")
    ax = fig.add_axes([0.13, 0.57, 0.36, 0.22])
    lo, hi = seeds.min(), seeds.max()
    ax.axvspan(lo, hi, color="#e6e8ed", lw=0, zorder=0)
    ax.text(hi + 0.4, 1.62, r"same placement," + "\n" + r"6 seeds", fontsize=8, color=S.MUTED, va="center", ha="left")
    rng = np.random.default_rng(1)
    for y, v in ((1, lay), (0, mod)):
        bad = v < 60
        ax.scatter(v[~bad], y + rng.uniform(-0.09, 0.09, (~bad).sum()), s=80, color=GRAY, edgecolor=S.BG,
                   lw=1.2, zorder=3)
        ax.scatter(v[bad], np.full(bad.sum(), y), s=110, color=S.FAILURE, edgecolor=S.BG, lw=1.2, zorder=4)
    ax.text(41.5, 1.3, r"collapse: only late layers picked", fontsize=9, ha="center", va="bottom", color=S.FAILURE)
    # modules row: placement spread vs seed noise
    ax.annotate("", xy=(mod.min(), -0.42), xytext=(mod.max(), -0.42),
                arrowprops=dict(arrowstyle="|-|", color=S.INK, lw=1, mutation_scale=3))
    ax.text((mod.min() + mod.max()) / 2, -0.52, rf"{mod.max() - mod.min():.0f}-point spread from placement vs {hi - lo:.0f} from seeds", fontsize=9, ha="center", va="top")
    ax.set_yticks([1, 0], [r"random" + "\n" + r"whole layers", r"random" + "\n" + r"single modules"], fontsize=10)
    ax.set_xlim(35, 87)
    ax.set_ylim(-1.0, 1.9)
    ax.set_xticks(range(40, 90, 10))
    ax.tick_params(axis="y", length=0, labelsize=10)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_xlabel(r"validation accuracy (\%), medium budget", fontsize=8.5)
    ax.grid(axis="x", color="#f0f1f4", lw=0.8, zorder=0)
    clean(ax, left=False)
    fig.text(0.03, 0.465, r"$\Rightarrow$ ContrastLoRA places adapters on \textbf{single modules} (one weight matrix each)",
             fontsize=9.5, va="bottom")


def faithfulness_c(fig):
    """Variant C: how faithfulness is measured (schematic), then our 12 circuits on that scale."""
    fig.text(0.56, 0.86, r"\textbf{Faithfulness: does the circuit alone reproduce the model?}", fontsize=13,
             va="bottom")
    X = {"in": (0, 0.5), "out": (4, 0.5)}
    for c in (1, 2, 3):
        for r_, yy in enumerate((0.12, 0.5, 0.88)):
            X[f"{c}{r_}"] = (c, yy)
    edges = [("in", "10"), ("in", "11"), ("in", "12"), ("10", "20"), ("10", "21"), ("11", "21"), ("11", "22"),
             ("12", "21"), ("12", "20"), ("20", "30"), ("20", "31"), ("21", "31"), ("21", "32"), ("22", "32"),
             ("22", "30"), ("30", "out"), ("31", "out"), ("32", "out")]
    circ = {("in", "12"), ("12", "21"), ("21", "31"), ("31", "out"), ("in", "10"), ("10", "21")}
    for x0, lab, full in ((0.56, r"full model, clean prompt", True), (0.775, r"circuit only (5\% of edges)", False)):
        g = fig.add_axes([x0, 0.665, 0.17, 0.14])
        g.set_xlim(-0.5, 4.5)
        g.set_ylim(-0.05, 1.05)
        g.axis("off")
        for s, t in edges:
            (x1, y1), (x2, y2) = X[s], X[t]
            on = full or (s, t) in circ
            g.plot([x1, x2], [y1, y2], color=S.INK if on else S.FAILURE, lw=1.6 if on else 1.0,
                   ls="-" if on else (0, (3, 2)), zorder=1, alpha=1 if on else 0.8)
        for n, (x, y) in X.items():
            g.scatter(x, y, s=60 if n in ("in", "out") else 38, color=S.INK, zorder=3, edgecolor=S.BG, lw=0.8)
        g.text(-0.15, 0.5, "input", fontsize=8, ha="right", va="center")
        g.text(4.15, 0.5, "answer", fontsize=8, ha="left", va="center")
        fig.text(x0 + 0.085, 0.815, lab, fontsize=9.5, ha="center", va="bottom")
    fig.text(0.775 + 0.085, 0.655, r"dashed = fed values from the corrupted prompt", color=S.FAILURE,
             fontsize=8.5, ha="center", va="top")
    # result on the faithfulness scale
    c = pd.read_csv(os.path.join(RES, "nb2_signal/step2.5_circuits/circuits.csv"))
    b = fig.add_axes([0.6, 0.525, 0.34, 0.06])
    b.set_xlim(0, 100)
    b.set_ylim(-1, 1)
    b.plot([0, 100], [0, 0], color=S.LINE, lw=2, zorder=1)
    b.axvline(70, ymin=0.15, ymax=0.85, color=S.INK, lw=1.2, ls=(0, (3, 2)))
    b.text(69, 0.55, r"CircuitLoRA's bar: 70\%", fontsize=8.5, ha="right", va="bottom", color=S.MUTED)
    rng = np.random.default_rng(2)
    for col, colr in (("faith_success", S.SUCCESS), ("faith_failure", S.FAILURE)):
        b.scatter(c[col], rng.uniform(-0.25, 0.25, len(c)), s=40, color=colr, edgecolor=S.BG, lw=0.8, zorder=3)
    v = c[["faith_success", "faith_failure"]].values
    b.text(92.5, 0.55, rf"\textbf{{our 12 circuits: {v.min():.0f}--{v.max():.0f}\%}}", fontsize=9.5, ha="center",
           va="bottom")
    for x, t, ha in ((0, r"0\% = no better than" + "\n" + r"the corrupted prompt", "left"),
                     (100, r"100\% = full model", "right")):
        b.text(x, -0.75, t, fontsize=8, ha=ha, va="top", color=S.MUTED)
    b.axis("off")
    fig.text(0.56, 0.555, r"answer" + "\n" + r"recovered", fontsize=9, va="center")
    fig.text(0.715, 0.495, r"$\bullet$ circuit from solved problems", fontsize=8.5, va="bottom", color=S.SUCCESS)
    fig.text(0.875, 0.495, r"$\bullet$ from failed problems", fontsize=8.5, va="bottom", color=S.FAILURE)


def toy_model():
    """Schematic transformer: 8 layer columns of 4 heads (circles) + 1 MLP (square); background edges plus
    one connected circuit from input to answer."""
    rng = np.random.default_rng(4)
    P = {"input": (-1.1, 0.5), "answer": (8.1, 0.5)}
    for L in range(8):
        for h in range(4):
            P[f"a{L}.{h}"] = (L, 1.0 - h * 0.2)
        P[f"m{L}"] = (L, 0.08)
    nodes = [n for n in P if n not in ("input", "answer")]
    lay = lambda n: -1 if n == "input" else (8 if n == "answer" else int(n[1]))
    circ = [("input", "a0.1"), ("input", "m0"), ("a0.1", "m1"), ("m0", "a2.3"), ("m1", "a3.0"), ("a2.3", "m4"),
            ("a3.0", "m4"), ("m4", "a5.2"), ("a3.0", "a6.1"), ("a5.2", "m7"), ("a6.1", "answer"), ("m7", "answer")]
    bg = set()
    while len(bg) < 70:
        s = nodes[rng.integers(len(nodes))] if rng.random() > 0.08 else "input"
        t = nodes[rng.integers(len(nodes))] if rng.random() > 0.1 else "answer"
        if lay(s) < lay(t) and lay(t) - lay(s) <= 3 and (s, t) not in circ:
            bg.add((s, t))
    return P, sorted(bg), circ


def model_sketch(ax, P, bg, circ, full):
    ax.set_xlim(-1.6, 8.6)
    ax.set_ylim(-0.12, 1.12)
    ax.axis("off")
    on = {n for e in circ for n in e}
    for s, t in bg + ([] if full else []):
        c = bezier(P[s], P[t], 0.0, 30)
        ax.plot(c[:, 0], c[:, 1], color="#8d94a1" if full else "#e3e6eb", lw=0.7, zorder=1)
    for s, t in circ:
        c = bezier(P[s], P[t], 0.0, 30)
        ax.plot(c[:, 0], c[:, 1], color="#8d94a1" if full else S.CORE, lw=0.7 if full else 2.4, zorder=2,
                solid_capstyle="round")
    for n, (x, y) in P.items():
        if n in ("input", "answer"):
            ax.scatter(x, y, s=55, color=S.INK, zorder=4)
            continue
        lit = full or n in on
        ax.scatter(x, y, s=30 if n[0] == "m" else 24, marker="s" if n[0] == "m" else "o", zorder=3,
                   color=(S.INK if full else S.CORE) if lit else "#d9dce2", edgecolor=S.BG, lw=0.6)
    ax.text(P["input"][0] - 0.35, 0.5, "input", fontsize=8, ha="right", va="center")


def faithfulness_d(fig):
    """Variant D: same model twice (all active / circuit only), each feeding a bar of how well it gets the answer."""
    fig.text(0.56, 0.86, r"\textbf{Faithfulness}", fontsize=13,
             va="bottom")
    P, bg, circ = toy_model()
    c = pd.read_csv(os.path.join(RES, "nb2_signal/step2.5_circuits/circuits.csv"))
    v = np.concatenate([c.faith_success.values, c.faith_failure.values])
    cols = [S.SUCCESS] * len(c) + [S.FAILURE] * len(c)
    rows = ((0.695, "full model", "", True),
            (0.535, r"circuit only (5\% of edges)", "", False))
    for y0, name, sub, full in rows:
        g = fig.add_axes([0.56, y0, 0.2, 0.11])
        model_sketch(g, P, bg, circ, full)
        fig.text(0.56, y0 + 0.115, rf"\textbf{{{name}}}", fontsize=10, va="bottom")
        fig.add_artist(plt.Line2D([0.758, 0.79], [y0 + 0.055] * 2, color=S.INK, lw=1, transform=fig.transFigure))
        fig.text(0.79, y0 + 0.055, r"$\blacktriangleright$", fontsize=7, va="center", ha="center")
        b = fig.add_axes([0.8, y0 + 0.03, 0.155, 0.05])
        b.set_xlim(0, 100)
        b.set_ylim(-1, 1)
        b.axis("off")
        b.barh([0], [100], height=0.9, color="#eef0f3")
        if full:
            b.barh([0], [100], height=0.9, color=S.INK)
            b.text(50, 0, r"\textbf{100\%}", fontsize=9.5, ha="center", va="center", color=S.BG)
        else:
            b.axvline(70, ymin=0.05, ymax=0.95, color=S.MUTED, lw=1.1, ls=(0, (3, 2)))
            b.text(68, 0, r"CircuitLoRA's bar", fontsize=7.5, ha="right", va="center", color=S.MUTED)
            rng = np.random.default_rng(3)
            b.scatter(v, rng.uniform(-0.35, 0.35, len(v)), s=26, c=cols, edgecolor=S.BG, lw=0.6, zorder=3)
            b.text(92.5, -1.05, rf"\textbf{{{v.min():.0f}--{v.max():.0f}\%}}", fontsize=9.5, ha="center", va="top")
    fig.text(0.8 + 0.0775, 0.79, r"answer recovered", fontsize=9, ha="center", va="bottom")


def placement_d(fig):
    """Variant D: each method's actual adapters at the medium budget on one 24-layer x 4-module grid."""
    import json
    kind = {"attention.query_key_value": 0, "attention.dense": 1, "mlp.dense_h_to_4h": 2, "mlp.dense_4h_to_h": 3}
    d = os.path.join(RES, "nb4_final")
    sets = json.load(open(os.path.join(d, "step4.8_module_final/sets.json")))
    parse = lambda pl: {(int(k.split("layers.")[1].split(".")[0]), kind[k.split("layers.")[1].split(".", 1)[1]])
                        for k in pl}
    cl_layers = json.load(open(os.path.join(d, "step4.1_circuitlora/circuitlora_layers_083eb4cb.json")))["ranking"][:2]
    rows = [("ContrastLoRA", parse(sets["contrast_module/medium"]["placement"]), sets["contrast_module/medium"]["params"],
             "ours: where solved and failed differ"),
            ("AttrSize", parse(sets["attrsize_module/medium"]["placement"]), sets["attrsize_module/medium"]["params"],
             "same, without solved vs failed"),
            ("CircuitLoRA", {(L, m) for L in cl_layers for m in range(4)}, 2 * 1048576,
             "layers changed most by a trial fine-tune"),
            ("Random", parse(sets["random_module/medium/s0"]["placement"]), sets["random_module/medium/s0"]["params"],
             "one of 3 random draws")]
    fig.text(0.03, 0.86, r"\textbf{Adapter placement, medium budget}", fontsize=13, va="bottom")
    fig.text(0.03, 0.83, r"$\approx$2.2M trainable parameters: 2 of 24 layers, or 10 of 96 modules", fontsize=10,
             va="bottom")
    ax = fig.add_axes([0.03, 0.5, 0.5, 0.31])
    ax.set_xlim(-7.5, 27.5)
    ax.set_ylim(-0.75, 4 * 1.55 + 0.6)
    ax.axis("off")
    for i, (name, on, params, sub) in enumerate(rows):
        y = (3 - i) * 1.55
        col = S.METHOD[name]
        ax.text(-0.6, y + 0.5, name, fontsize=10.5, va="center", ha="right",
                weight="bold" if name == "ContrastLoRA" else "normal")
        for L in range(24):
            for m in range(4):
                ax.add_patch(Rectangle((L + 0.06, y + 0.9 - m * 0.25), 0.88, 0.22,
                                       fc=col if (L, m) in on else S.BLOCK, ec="none"))
        unit = "2 layers" if name == "CircuitLoRA" else f"{len(on)} modules"
        ax.text(24.4, y + 0.5, rf"\shortstack[l]{{{unit}\\{params / 1e6:.2f}M}}", fontsize=9, va="center")
    for L in (0, 6, 12, 18, 23):
        ax.text(L + 0.5, 4 * 1.55 + 0.05, str(L), fontsize=8, ha="center", va="bottom", color=S.MUTED)
    ax.text(-0.3, 4 * 1.55 + 0.05, "layer", fontsize=8, ha="right", va="bottom", color=S.MUTED)
    ax.text(24.4, 4 * 1.55 + 0.05, "adapted", fontsize=8, va="bottom", color=S.MUTED)


def venn(ax, shade, name, rule, acc, passed, picked):
    """Solved circuit (blue, left) and failed circuit (red, right); the scored region in gold or gray."""
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    fill = PICK if picked else "#c4c9d2"
    a, b = Circle((-0.42, 0), 0.9), Circle((0.42, 0), 0.9)
    if shade in ("union", "solved"):
        ax.add_patch(Circle((-0.42, 0), 0.9, fc=fill, ec="none", alpha=0.9))
    if shade in ("union", "failed"):
        ax.add_patch(Circle((0.42, 0), 0.9, fc=fill, ec="none", alpha=0.9))
    if shade == "solved":
        ax.add_patch(Circle((0.42, 0), 0.9, fc=S.BG, ec="none"))
    if shade == "failed":
        ax.add_patch(Circle((-0.42, 0), 0.9, fc=S.BG, ec="none"))
    ax.add_patch(Circle((-0.42, 0), 0.9, fc="none", ec=S.SUCCESS, lw=1.8))
    ax.add_patch(Circle((0.42, 0), 0.9, fc="none", ec=S.FAILURE, lw=1.8))
    if name == "differ":
        ax.text(0, 0, r"$S \neq F$", fontsize=13, ha="center", va="center")
    if name == "underused":
        ax.text(0, 0, r"$S > F$", fontsize=13, ha="center", va="center")
    ax.text(0.5, 1.12, rf"\textbf{{{name}}}", transform=ax.transAxes, fontsize=11.5, ha="center", va="bottom")
    ax.text(0.5, 1.02, rule, transform=ax.transAxes, fontsize=9, ha="center", va="bottom", color=S.MUTED)
    ax.text(0.5, -0.03, (rf"\textbf{{{acc:.1f}\%}}" if picked else f"{acc:.1f}\\%") + " accuracy after fine-tuning",
            transform=ax.transAxes, fontsize=10, ha="center", va="top")
    ax.text(0.5, -0.2, rf"{passed * 100:.0f}\% same modules as AttrSize", transform=ax.transAxes,
            fontsize=8.5, ha="center", va="top", color=S.MUTED)


def main():
    S.use()
    os.makedirs(OUT, exist_ok=True)
    fig = plt.figure(figsize=(13.33, 7.5))

    variant = os.environ.get("VARIANT", "D")

    def drawn(draw, dx=0.0, dy=0.0):
        """Draw a panel (written in full-slide coordinates), then move everything it added by (dx, dy)."""
        n = len(fig.axes), len(fig.texts), len(fig.artists)
        draw()
        for ax in fig.axes[n[0]:]:
            p = ax.get_position()
            ax.set_position([p.x0 + dx, p.y0 + dy, p.width, p.height])
        for t in fig.texts[n[1]:]:
            x, y = t.get_position()
            t.set_position((x + dx, y + dy))
        for a in fig.artists[n[2]:]:
            a.set_xdata(np.asarray(a.get_xdata()) + dx)
            a.set_ydata(np.asarray(a.get_ydata()) + dy)

    # reading order: weak-edge definitions (top), then faithfulness (bottom left), then placement (bottom right)
    drawn(lambda: weak(fig), dy=0.45)
    drawn(lambda: {"C": faithfulness_c, "D": faithfulness_d}.get(variant, faithfulness)(fig), dx=-0.53, dy=-0.43)
    drawn(lambda: {"A": placement_sets, "C": placement_c, "D": placement_d}.get(variant, placement)(fig),
          dx=0.43, dy=-0.43)
    fig.text(0.012, 0.985, r"\textbf{Experimental Methods}", fontsize=17, va="top")
    S.ai_note(fig, "Claude (Anthropic) helped write the relevant code and make the figures.")
    fig.savefig(os.path.join(OUT, "slide_methods.png" if variant == "D" else f"slide_methods{variant}.png"), dpi=300)
    print("ok")


def weak(fig):
    """The four definitions of a weak edge, with validation accuracy and overlap with AttrSize."""
    r = pd.read_csv(os.path.join(RES, "runs_nb3.csv"))
    d = r[(r.eval_split == "validation") & (r.step == "3.3_definition")].groupby("method").acc.mean()
    defs = [("union", "differ", r"used more on solved \emph{or} on failed", d["contrast_differ"], True, True),
            ("union", "underused", r"used more on solved only", d["contrast_differ"], True, False),
            ("solved", "missing", "only in the solved circuit", d["contrast_missing"], False, False),
            ("failed", "misleading", "only in the failed circuit, hurting", d["contrast_misleading"], False, False)]
    ov = pd.read_csv(os.path.join(RES, "nb2_signal/step2.7_signal/signal.csv"), index_col=0).overlap_attrsize
    defs = [(sh, nm, ru, ac, ov[nm], pk) for sh, nm, ru, ac, _, pk in defs]   # overlap with AttrSize's modules
    for i, (shade, name, rule, acc, passed, picked) in enumerate(defs):
        ax = fig.add_axes([0.05 + i * 0.235, 0.12, 0.19, 0.2])
        venn(ax, shade, name, rule, acc, passed, picked)
    fig.text(0.03, 0.43, r"\textbf{Definitions of a weak edge}", fontsize=13, va="bottom")
    fig.text(0.03, 0.405, r"each one used to place adapters, then fine-tuned and scored on the validation set",
             fontsize=10, va="bottom")


if __name__ == "__main__":
    main()
