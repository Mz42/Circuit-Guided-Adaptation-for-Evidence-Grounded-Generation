"""Poster circuit figure: real Pythia-1.4B EAP-IG scores drawn as a computation graph.

The residual stream runs left -> right. Each layer hangs an attention block above it and an MLP
block below it (Pythia runs them in parallel). Each block has a read port (qkv / mlp in) and a
write port (attn out / mlp out): the four modules we can put adapters on. EAP-IG edges (head or MLP
-> head q/k/v or MLP) are summed into writer-port -> reader-port pairs and drawn as arcs: above the
stream when the reader is attention, below when it is an MLP.
"""
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch

import style as S

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
OUT = os.path.join(HERE, "out")
NL = 24
DX = 0.26          # port offset from layer centre: read port left, write port right
BY = 1.15          # block centre distance from the stream
PY = 0.42          # port distance from the stream
KINDS = ["query_key_value", "attention.dense", "dense_h_to_4h", "dense_4h_to_h"]
PORT = {"qkv": (-DX, PY), "ao": (DX, PY), "mi": (-DX, -PY), "mo": (DX, -PY)}
X_EMB, X_OUT = -1.4, NL + 0.4


# ------------------------------------------------------------------ data

def writer(node):
    if node == "input":
        return "emb"
    m = re.match(r"a(\d+)\.h\d+$", node)
    return f"ao{m.group(1)}" if m else f"mo{node[1:]}"


def reader(node):
    if node == "logits":
        return "out"
    m = re.match(r"a(\d+)\.h\d+<[qkv]>$", node)
    return f"qkv{m.group(1)}" if m else f"mi{node[1:]}"


def port_xy(p):
    if p == "emb":
        return (X_EMB, 0.0)
    if p == "out":
        return (X_OUT, 0.0)
    kind, L = re.match(r"([a-z]+)(\d+)", p).groups()
    dx, dy = PORT[kind]
    return (int(L) + dx, dy)


def module_pairs(edges, score, signed):
    src, dst = zip(*(e.split("->") for e in edges))
    df = pd.DataFrame({"w": [writer(s) for s in src], "r": [reader(d) for d in dst],
                       "score": score, "signed": signed})
    return df.groupby(["w", "r"]).sum().reset_index()


def head_weight(edges, score):
    """Per-head total score (both ends), for shading head dots."""
    out = {}
    for e, s in zip(edges, score):
        for n in e.split("->"):
            m = re.match(r"a(\d+)\.h(\d+)", n)
            if m:
                k = (int(m.group(1)), int(m.group(2)))
                out[k] = out.get(k, 0.0) + s
    return out


def chosen(names):
    out = set()
    for name in names:
        L = int(re.search(r"layers\.(\d+)\.", name).group(1))
        out.add(("qkv", "ao", "mi", "mo")[next(i for i, k in enumerate(KINDS) if name.endswith(k))] + str(L))
    return out


# ------------------------------------------------------------------ drawing

def arc(p0, p1, up, n=40):
    """Cubic Bezier from p0 to p1 bowing away from the stream; height grows with span."""
    (x0, y0), (x1, y1) = p0, p1
    h = (BY + 0.7 + 0.28 * abs(x1 - x0)) * (1 if up else -1)
    c0, c1 = (x0, h), (x1, h)
    t = np.linspace(0, 1, n)[:, None]
    P = [np.array(p) for p in (p0, c0, c1, p1)]
    return (1 - t) ** 3 * P[0] + 3 * (1 - t) ** 2 * t * P[1] + 3 * (1 - t) * t ** 2 * P[2] + t ** 3 * P[3]


def draw(ax, pairs, heads, sel, title, sub, pos_label, neg_label, n_top=100, n_ghost=300):
    ax.set_xlim(X_EMB - 1.2, X_OUT + 0.8)
    ax.set_ylim(-6.2, 8.6)
    ax.axis("off")

    pairs = pairs.sort_values("score", ascending=False).reset_index(drop=True)
    is_up = lambda r: r.startswith("qkv") or r == "out"

    # ghost edges, then coloured top edges (weakest first so strong ones sit on top)
    g = pairs.iloc[n_top:n_top + n_ghost]
    ax.add_collection(LineCollection([arc(port_xy(w), port_xy(r), is_up(r), 24) for w, r in zip(g.w, g.r)],
                                     colors=S.GHOST, lw=0.4, alpha=0.25, zorder=1, capstyle="round"))
    top = pairs.iloc[:n_top].iloc[::-1]
    rel = np.sqrt(top.score / top.score.max()).to_numpy()
    bins = np.digitize(rel, [0.35, 0.55, 0.8])                 # 4 width steps
    lw = np.array([0.6, 1.2, 2.2, 3.6])[bins]
    al = np.array([0.45, 0.6, 0.8, 0.95])[bins]
    for (w, r, s), l, a in zip(top[["w", "r", "signed"]].itertuples(index=False), lw, al):
        ax.plot(*arc(port_xy(w), port_xy(r), is_up(r)).T, color=S.SUCCESS if s >= 0 else S.FAILURE,
                lw=l, alpha=a, zorder=2, solid_capstyle="round")

    # residual stream
    ax.plot([X_EMB, X_OUT], [0, 0], color=S.STREAM, lw=7, zorder=3, solid_capstyle="round")
    hmax = max(heads.values())
    for L in range(NL):
        for up, kind_r, kind_w in ((True, "qkv", "ao"), (False, "mi", "mo")):
            sgn = 1 if up else -1
            # stems: stream -> read port -> block -> write port -> stream
            for dx in (-DX, DX):
                ax.plot([L + dx, L + dx], [0, sgn * (BY - 0.32)], color=S.LINE, lw=1, zorder=3)
                ax.plot([L + dx, L], [sgn * (BY - 0.32), sgn * (BY - 0.32)], color=S.LINE, lw=1, zorder=3)
            ax.add_patch(FancyBboxPatch((L - 0.2, sgn * BY - 0.3), 0.4, 0.6, boxstyle="round,pad=0.02,rounding_size=0.08",
                                        fc=S.BLOCK, ec=S.LINE, lw=0.8, zorder=4))
            if up:   # 16 heads as a 4x4 grid, shaded by how much circuit runs through them
                for h in range(16):
                    v = heads.get((L, h), 0) / hmax
                    ax.scatter(L - 0.12 + 0.08 * (h % 4), BY - 0.12 + 0.08 * (h // 4), s=3 + 22 * v ** 0.6,
                               c=[S.INK], alpha=0.25 + 0.75 * v ** 0.6, lw=0, zorder=5)
            for kind in (kind_r, kind_w):
                on = f"{kind}{L}" in sel
                x, y = port_xy(f"{kind}{L}")
                ax.add_patch(FancyBboxPatch((x - 0.075, y - 0.13), 0.15, 0.26, boxstyle="round,pad=0.01,rounding_size=0.04",
                                            fc=S.GOLD if on else S.BG, ec=S.INK if on else S.LINE, lw=1.1 if on else 0.8,
                                            zorder=6, path_effects=[pe.withStroke(linewidth=3, foreground=S.BG)] if on else None))
        if L % 4 == 0 or L == NL - 1:
            ax.text(L, -BY - 0.75, str(L), ha="center", va="center", fontsize=9, color=S.MUTED)

    # ends and labels
    for x, t in ((X_EMB, "embed"), (X_OUT, "logits")):
        ax.add_patch(FancyBboxPatch((x - 0.5, -0.3), 1.0, 0.6, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    fc=S.INK, ec="none", zorder=6))
        ax.text(x, 0, t, ha="center", va="center", fontsize=9, color=S.BG, weight="bold", zorder=7)
    ax.text(X_EMB - 1.1, BY, "attention", ha="left", va="center", fontsize=9, color=S.MUTED)
    ax.text(X_EMB - 1.1, -BY, "MLP", ha="left", va="center", fontsize=9, color=S.MUTED)
    ax.text(X_EMB - 1.1, -BY - 0.75, "layer", ha="left", va="center", fontsize=9, color=S.MUTED)
    ax.text(0, 1.0, title, transform=ax.transAxes, fontsize=18, weight="bold", color=S.INK, va="top")
    ax.text(0, 0.945, sub, transform=ax.transAxes, fontsize=10.5, color=S.MUTED, va="top")

    handles = [Line2D([], [], color=S.SUCCESS, lw=3, label=pos_label),
               Line2D([], [], color=S.FAILURE, lw=3, label=neg_label),
               Patch(fc=S.GOLD, ec=S.INK, label="adapter placed here")]
    ax.legend(handles=handles, loc="lower right", ncol=3, frameon=False, fontsize=10.5,
              bbox_to_anchor=(1, -0.02), handlelength=1.6, columnspacing=2.2)


def main():
    S.use()
    os.makedirs(OUT, exist_ok=True)
    z = np.load(os.path.join(HERE, "cache/pythia_edges.npz"))
    edges = list(z["edges"])
    pairs = module_pairs(edges, z["differ"], z["signed"])
    heads = head_weight(edges, z["differ"])
    sets = json.load(open(os.path.join(RES, "nb4_final/step4.8_module_final/sets.json")))
    sel = chosen(sets["contrast_module/medium"]["placement"])

    fig, ax = plt.subplots(figsize=(16, 8))
    draw(ax, pairs, heads, sel, "Where the base model's computation splits",
         f"Pythia-1.4B · EAP-IG edges summed to module pairs · top 100 of {len(pairs):,} shown · "
         "arcs above feed attention, below feed MLPs",
         "stronger when the model is right", "stronger when it is wrong")
    fig.savefig(os.path.join(OUT, "circuit_contrast.png"), dpi=300, bbox_inches="tight")
    print("pairs", len(pairs), "selected", sorted(sel))


if __name__ == "__main__":
    main()
