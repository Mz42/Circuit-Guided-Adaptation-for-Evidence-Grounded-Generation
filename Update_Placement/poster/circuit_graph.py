"""Poster circuit figure: the pruned success/failure circuit of Pythia-1.4B as a feed-forward graph.

Nodes are attention heads and MLPs (q/k/v inputs merged), placed in layer order left -> right;
only the endpoints of the top-N edges by the ContrastLoRA 'differ' score are shown. Empty layers
are squeezed out. Within a layer, nodes are ordered by the barycentre heuristic to cut crossings.
"""
import json
import os
import re

import matplotlib as mpl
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
KINDS = {"query_key_value": "qkv", "attention.dense": "ao", "dense_h_to_4h": "mi", "dense_4h_to_h": "mo"}


def layer(n):
    if n == "input":
        return -1
    if n == "logits":
        return 99
    return int(re.match(r"[am](\d+)", n).group(1))


def label(n):
    if n in ("input", "logits"):
        return {"input": "input", "logits": "answer"}[n]
    m = re.match(r"a(\d+)\.h(\d+)", n)
    return f"L{m.group(1)}.H{m.group(2)}" if m else f"MLP {n[1:]}"


def node_edges(edges, score, signed, n_top):
    src, dst = zip(*(e.split("->") for e in edges))
    df = pd.DataFrame({"src": src, "dst": [re.sub(r"<[qkv]>$", "", d) for d in dst], "score": score, "signed": signed})
    df = df.groupby(["src", "dst"], sort=False).sum().reset_index()
    return df.nlargest(n_top, "score").reset_index(drop=True)


def layout(df, fixed=False, sweeps=30):
    """x = column, y = order within column. fixed=True keeps every layer (input, 0..23, answer) as a column,
    so two panels line up; otherwise empty layers are squeezed out."""
    nodes = sorted(set(df.src) | set(df.dst), key=lambda n: (layer(n), n))
    cols = [-1] + list(range(24)) + [99] if fixed else sorted({layer(n) for n in nodes})
    x = {n: cols.index(layer(n)) for n in nodes}
    by_col = {c: ns for c in range(len(cols)) if (ns := [n for n in nodes if x[n] == c])}
    y = {}
    for c, ns in by_col.items():
        for i, n in enumerate(ns):
            y[n] = i - (len(ns) - 1) / 2
    nbr = {n: [] for n in nodes}
    for s, d, w in zip(df.src, df.dst, df.score):
        nbr[s].append((d, w))
        nbr[d].append((s, w))
    for it in range(sweeps):   # weighted barycentre, alternating left->right and right->left
        order = sorted(by_col) if it % 2 == 0 else sorted(by_col, reverse=True)
        for c in order:
            ns = by_col[c]
            bc = {n: sum(w * y[m] for m, w in nbr[n]) / sum(w for _, w in nbr[n]) for n in ns}
            ns.sort(key=lambda n: bc[n])
            for i, n in enumerate(ns):
                y[n] = i - (len(ns) - 1) / 2
    return x, y, cols


def chosen(names):
    out = set()
    for name in names:
        L = int(re.search(r"layers\.(\d+)\.", name).group(1))
        out.add(next(v for k, v in KINDS.items() if name.endswith(k)) + str(L))
    return out


def is_adapted(n, sel):
    if n in ("input", "logits"):
        return False
    L = layer(n)
    return ({f"qkv{L}", f"ao{L}"} if n.startswith("a") else {f"mi{L}", f"mo{L}"}) & sel


def bezier(p0, p1, bow=0.0, n=60):
    """Horizontal-tangent cubic; `bow` lifts the middle so long skips arc around nodes in between."""
    (x0, y0), (x1, y1) = p0, p1
    k = (x1 - x0) * 0.5
    P = np.array([p0, (x0 + k, y0 + bow), (x1 - k, y1 + bow), p1], float)
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * P[0] + 3 * (1 - t) ** 2 * t * P[1] + 3 * (1 - t) * t ** 2 * P[2] + t ** 3 * P[3]


def draw_graph(ax, df, sel, XS=1.55, YS=1.75, W=1.2, H=0.62, fixed=False, mono=None, fs=8.5, axis=True):
    """Draw the graph into ax. mono = one colour for all edges (magnitude only) instead of sign colours."""
    x, y, cols = layout(df, fixed)
    P = {n: (x[n] * XS, y[n] * YS) for n in x}

    # column labels
    ymin = min(v for _, v in P.values()) - H / 2 - 0.5
    if axis:
        ax.text(-W / 2, ymin, "layer", ha="right", va="top", fontsize=9, color=S.MUTED)
    for c, L in enumerate(cols):
        if axis and 0 <= L < 99 and (not fixed or L % 2 == 1 or L == 0):
            ax.text(c * XS, ymin, str(L), ha="center", va="top", fontsize=9, color=S.MUTED)

    # edges: weakest first; width / alpha in 4 steps of sqrt(score)
    d = df.iloc[::-1]
    rel = np.sqrt(d.score / d.score.max()).to_numpy()
    b = np.digitize(rel, [0.35, 0.55, 0.8])
    for (s, t, sg), lw, a in zip(d[["src", "dst", "signed"]].itertuples(index=False),
                                 np.array([0.8, 1.5, 2.6, 4.2])[b], np.array([0.45, 0.6, 0.8, 0.95])[b]):
        p0 = (P[s][0] + W / 2, P[s][1])
        p1 = (P[t][0] - W / 2, P[t][1])
        span = x[t] - x[s]
        side = np.sign(P[s][1] + P[t][1]) or (1 if hash(s + t) % 2 else -1)
        bow = side * YS * 0.45 * min(max(0, span - 1), 5) ** 0.6
        ax.plot(*bezier(p0, p1, bow).T, color=mono or (S.SUCCESS if sg >= 0 else S.FAILURE), lw=lw, alpha=a,
                solid_capstyle="round", zorder=1)

    # nodes
    for n, (px, py) in P.items():
        end = n in ("input", "logits")
        on = bool(is_adapted(n, sel))
        mlp = n.startswith("m")
        fc = S.INK if end else (S.GOLD if on else (S.MLP_FILL if mlp else S.BG))
        ax.add_patch(FancyBboxPatch((px - W / 2, py - H / 2), W, H, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fc, ec=S.INK if (on or end) else S.LINE, lw=1.4 if on else 1.0, zorder=3,
                                    path_effects=[pe.withStroke(linewidth=4, foreground=S.BG)]))
        ax.text(px, py, label(n), ha="center", va="center", fontsize=fs, zorder=4,
                color=S.BG if end else S.INK, weight="bold" if (on or end or mlp) else "normal")

    ax.set_xlim(-W, (len(cols) - 1) * XS + W)
    ax.set_ylim(ymin - 0.45, max(v for _, v in P.values()) + H / 2 + 0.5)
    ax.set_aspect("equal")
    ax.axis("off")


def draw(ax, df, sel, title, sub, pos_label, neg_label):
    draw_graph(ax, df, sel)
    fig = ax.figure
    fig.text(0.02, 0.97, title, fontsize=18, weight="bold", color=S.INK, va="top")
    fig.text(0.02, 0.905, sub, fontsize=10.5, color=S.MUTED, va="top")
    handles = [Line2D([], [], color=S.SUCCESS, lw=3, label=pos_label),
               Line2D([], [], color=S.FAILURE, lw=3, label=neg_label),
               Patch(fc=S.GOLD, ec=S.INK, label="module given an adapter"),
               Patch(fc=S.MLP_FILL, ec=S.LINE, label="MLP"), Patch(fc=S.BG, ec=S.LINE, label="attention head")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 0.86), ncol=5, frameon=False, fontsize=10,
              handlelength=1.4, columnspacing=1.6)


def main(n_top=60):
    S.use()
    os.makedirs(OUT, exist_ok=True)
    z = np.load(os.path.join(HERE, "cache/pythia_edges.npz"))
    df = node_edges(list(z["edges"]), z["differ"], z["signed"], n_top)
    sets = json.load(open(os.path.join(RES, "nb4_final/step4.8_module_final/sets.json")))
    sel = chosen(sets["contrast_module/medium"]["placement"])
    fig, ax = plt.subplots(figsize=(16, 8))
    fig.subplots_adjust(left=0.02, right=0.99, top=0.83, bottom=0.02)
    draw(ax, df, sel, "Where the base model's computation splits",
         f"Pythia-1.4B · the {n_top} edges whose EAP-IG attribution differs most between problems it solves and fails "
         "(of 231,493)",
         "stronger when the model is right", "stronger when it is wrong")
    fig.savefig(os.path.join(OUT, "circuit_graph.png"), dpi=300, bbox_inches="tight")
    print(len(set(df.src) | set(df.dst)), "nodes")


if __name__ == "__main__":
    main()


def draw_compact(ax, df, sel, mono=None, label_top=8):
    """Dense version for small panels: markers instead of labelled boxes (circle = head, square = MLP),
    axes stretched to fill the panel. Labels only on adapter nodes and the `label_top` busiest others."""
    x, y, cols = layout(df)
    ymax = max(abs(v) for v in y.values()) or 1
    P = {n: (x[n] + {"input": -0.5, "logits": 0.5}.get(n, 0), y[n] / ymax) for n in x}

    d = df.iloc[::-1]
    rel = np.sqrt(d.score / d.score.max()).to_numpy()
    b = np.digitize(rel, [0.35, 0.55, 0.8])
    for (s, t, sg), lw, a in zip(d[["src", "dst", "signed"]].itertuples(index=False),
                                 np.array([0.8, 1.4, 2.4, 3.8])[b], np.array([0.45, 0.6, 0.8, 0.95])[b]):
        span = x[t] - x[s]
        side = np.sign(P[s][1] + P[t][1]) or (1 if hash(s + t) % 2 else -1)
        bow = side * 0.28 * min(max(0, span - 1), 5) ** 0.6
        ax.plot(*bezier(P[s], P[t], bow).T, color=mono or (S.SUCCESS if sg >= 0 else S.FAILURE), lw=lw, alpha=a,
                solid_capstyle="round", zorder=1)

    deg = pd.concat([df.groupby("src").score.sum(), df.groupby("dst").score.sum()]).groupby(level=0).sum()
    busy = set(deg.drop(["input", "logits"], errors="ignore").nlargest(label_top).index)
    for n, (px, py) in P.items():
        end = n in ("input", "logits")
        on = bool(is_adapted(n, sel))
        mlp = n.startswith("m")
        if end:
            ax.add_patch(FancyBboxPatch((px - 0.55, py - 0.13), 1.1, 0.26, boxstyle="round,pad=0.02,rounding_size=0.08",
                                        fc=S.INK, ec="none", zorder=3))
            ax.text(px, py, label(n), ha="center", va="center", fontsize=8, color=S.BG, weight="bold", zorder=4)
            continue
        ax.scatter(px, py, s=95 if on else 55, marker="s" if mlp else "o", zorder=3,
                   fc=S.GOLD if on else (S.MLP_FILL if mlp else S.BG), ec=S.INK if on else "#8d95a5", lw=1.3 if on else 1.0)
        if on or n in busy:
            ax.text(px, py + 0.13, label(n), ha="center", va="bottom", fontsize=7, zorder=4,
                    color=S.INK, weight="bold" if on else "normal",
                    path_effects=[pe.withStroke(linewidth=2.5, foreground=S.BG)])
    for c, L in enumerate(cols):
        if 0 <= L < 99:
            ax.text(c, -1.45, str(L), ha="center", va="center", fontsize=8, color=S.MUTED)
    ax.text(-1.1, -1.45, "layer", ha="left", va="center", fontsize=8, color=S.MUTED)
    ax.set_xlim(-1.15, len(cols) + 0.15)
    ax.set_ylim(-1.6, 1.35)
    ax.axis("off")


MLP_ROW = -1.0


def full_positions(df, n_heads=16, n_layers=24):
    """Every node of the model on a grid: column = layer, top 16 rows = attention heads, bottom row = MLP.
    Head order inside a layer carries no meaning, so circuit heads take the free head row nearest their
    crossing-minimising position; the other heads fill the remaining rows."""
    x, y, _ = layout(df, fixed=True)
    span = max(abs(v) for v in y.values()) or 1
    rows = np.linspace(-0.72, 1.0, n_heads)
    P = {"input": (-0.6, 0.14), "logits": (n_layers + 0.6, 0.14)}
    for L in range(n_layers):
        P[f"m{L}"] = (L, MLP_ROW)
        free = list(range(n_heads))
        circ = sorted((n for n in x if n.startswith("a") and layer(n) == L), key=lambda n: abs(y[n]))
        for n in circ:
            i = min(free, key=lambda k: abs(rows[k] - (0.14 + 0.86 * y[n] / span)))
            free.remove(i)
            P[n] = (L, rows[i])
        rest = [n for n in (f"a{L}.h{h}" for h in range(n_heads)) if n not in P]
        for n, i in zip(rest, free):
            P[n] = (L, rows[i])
    return P


def draw_full(ax, df, ghost, sel, mono=None, label_top=6, core=None, tint=S.CORE):
    """Whole model in the background: all nodes, the circuit `ghost` as a faint haze, its strongest `core`
    edges (top 1%) tinted by strength; the contrast edges `df` on top."""
    P = full_positions(df)
    seg = [bezier(P[s], P[t], 0.0, 16) for s, t in zip(ghost.src, ghost.dst)]
    ax.add_collection(LineCollection(seg, colors="#9aa3b5", lw=0.3, alpha=min(0.07, 210 / len(seg)), zorder=0))
    if core is not None:
        c = core.sort_values("score")
        w = np.sqrt(c.score / c.score.max()).to_numpy()
        rgba = np.tile(mpl.colors.to_rgba(tint), (len(c), 1))
        rgba[:, 3] = 0.06 + 0.38 * w
        seg = [bezier(P[s], P[t], 0.06 * np.sign(P[s][1] + P[t][1] + 1e-9), 24) for s, t in zip(c.src, c.dst)]
        ax.add_collection(LineCollection(seg, colors=rgba, lw=0.4 + 1.6 * w, zorder=0.5, capstyle="round"))
        hot = set(c.src) | set(c.dst)
    else:
        hot = set()
    for n, (px, py) in P.items():
        if n not in ("input", "logits"):
            ax.scatter(px, py, s=12 if n in hot else 7, marker="s" if n.startswith("m") else "o",
                       c=tint if n in hot else "#c9ced8", alpha=0.75 if n in hot else 1, lw=0, zorder=1)

    d = df.iloc[::-1]
    rel = np.sqrt(d.score / d.score.max()).to_numpy()
    b = np.digitize(rel, [0.35, 0.55, 0.8])
    for (s, t, sg), lw, a in zip(d[["src", "dst", "signed"]].itertuples(index=False),
                                 np.array([0.9, 1.5, 2.5, 3.8])[b], np.array([0.55, 0.7, 0.85, 0.95])[b]):
        span = P[t][0] - P[s][0]
        side = np.sign(P[s][1] + P[t][1]) or (1 if hash(s + t) % 2 else -1)
        bow = side * 0.12 * min(max(0, span - 1), 6) ** 0.6
        ax.plot(*bezier(P[s], P[t], bow).T, color=mono or (S.SUCCESS if sg >= 0 else S.FAILURE), lw=lw, alpha=a,
                solid_capstyle="round", zorder=2,
                path_effects=[pe.Stroke(linewidth=lw + 2.2, foreground=S.BG, alpha=0.8), pe.Normal()])

    circ = (set(df.src) | set(df.dst)) - {"input", "logits"}
    for n in circ:
        if is_adapted(n, sel):
            ax.scatter(*P[n], s=420, c=S.GOLD, alpha=0.22, lw=0, zorder=2.5)
    deg = pd.concat([df.groupby("src").score.sum(), df.groupby("dst").score.sum()]).groupby(level=0).sum()
    busy = set(deg.reindex(list(circ)).nlargest(label_top).index)
    for n in circ:
        px, py = P[n]
        on = bool(is_adapted(n, sel))
        mlp = n.startswith("m")
        ax.scatter(px, py, s=90 if on else 48, marker="s" if mlp else "o", zorder=3,
                   fc=S.GOLD if on else (S.MLP_FILL if mlp else S.BG), ec=S.INK if on else "#6b7280",
                   lw=1.3 if on else 1.0)
        if on or n in busy:
            ax.text(px, py + 0.075, label(n), ha="center", va="bottom", fontsize=7, zorder=4, color=S.INK,
                    weight="bold" if on else "normal", path_effects=[pe.withStroke(linewidth=2.5, foreground=S.BG)])
    for n, t in (("input", "input"), ("logits", "answer")):
        px, py = P[n]
        ax.scatter(px, py, s=110, c=S.INK, zorder=3)
        ax.text(px, py - 0.1, t, ha="center", va="top", fontsize=8.5, color=S.INK, weight="bold")
    for L in range(24):
        ax.text(L, -1.3, str(L), ha="center", va="center", fontsize=7.5, color=S.MUTED)
    ax.text(-1.45, -1.3, "layer", ha="left", va="center", fontsize=7.5, color=S.MUTED)
    # row labels: what each row of the grid is
    ax.plot([-0.32, -0.32], [-0.72, 1.0], color=S.LINE, lw=1)
    ax.text(-0.42, 0.62, "16 attention\nheads", ha="right", va="center", fontsize=7.5, color=S.MUTED, linespacing=1.1)
    ax.text(-0.42, MLP_ROW, "MLP", ha="right", va="center", fontsize=7.5, color=S.MUTED)
    ax.axhspan(MLP_ROW - 0.07, MLP_ROW + 0.07, xmin=0.06, xmax=0.95, color=S.MLP_FILL, alpha=0.35, lw=0, zorder=0)
    ax.set_xlim(-1.5, 25.4)
    ax.set_ylim(-1.38, 1.18)
    ax.axis("off")


def draw_pruned(ax, df, context, sel, mono=None, label_top=5, n_context=90):
    """Clean circuit: only the nodes of the top edges `df`, laid out by layer; faint `context` edges = other
    circuit edges among those same nodes; strongest edges coloured on top; adapter nodes in gold."""
    x, y, cols = layout(df)
    ymax = max(abs(v) for v in y.values()) or 1
    P = {n: (x[n] + {"input": -0.4, "logits": 0.4}.get(n, 0), y[n] / ymax) for n in x}
    shown = set(P)
    ctx = context[context.src.isin(shown) & context.dst.isin(shown)]
    ctx = ctx.merge(df[["src", "dst"]], how="left", indicator=True).query('_merge == "left_only"')
    ctx = ctx.nlargest(n_context, "score")

    def bow_of(s, t):
        span = x[t] - x[s]
        side = np.sign(P[s][1] + P[t][1]) or (1 if hash(s + t) % 2 else -1)
        return side * 0.25 * min(max(0, span - 1), 5) ** 0.6

    ax.add_collection(LineCollection([bezier(P[s], P[t], bow_of(s, t), 30) for s, t in zip(ctx.src, ctx.dst)],
                                     colors="#b9c0cc", lw=0.8, alpha=0.55, zorder=0, capstyle="round"))
    d = df.iloc[::-1]
    rel = np.sqrt(d.score / d.score.max()).to_numpy()
    b = np.digitize(rel, [0.35, 0.55, 0.8])
    for (s, t, sg), lw, a in zip(d[["src", "dst", "signed"]].itertuples(index=False),
                                 np.array([1.0, 1.7, 2.7, 4.2])[b], np.array([0.6, 0.72, 0.85, 0.95])[b]):
        ax.plot(*bezier(P[s], P[t], bow_of(s, t)).T, color=mono or (S.SUCCESS if sg >= 0 else S.FAILURE),
                lw=lw, alpha=a, solid_capstyle="round", zorder=2,
                path_effects=[pe.Stroke(linewidth=lw + 2.4, foreground=S.BG, alpha=0.9), pe.Normal()])

    deg = pd.concat([df.groupby("src").score.sum(), df.groupby("dst").score.sum()]).groupby(level=0).sum()
    inner = [n for n in P if n not in ("input", "logits")]
    busy = set(deg.reindex(inner).nlargest(label_top).index)
    for n in inner:
        px, py = P[n]
        on = bool(is_adapted(n, sel))
        mlp = n.startswith("m")
        if on:
            ax.scatter(px, py, s=520, c=S.GOLD, alpha=0.25, lw=0, zorder=2.5)
        ax.scatter(px, py, s=120 if on else 70, marker="s" if mlp else "o", zorder=3,
                   fc=S.GOLD if on else (S.MLP_FILL if mlp else S.BG), ec=S.INK if on else "#6b7280",
                   lw=1.4 if on else 1.1)
        if on or n in busy:
            ax.text(px, py + 0.1, label(n), ha="center", va="bottom", fontsize=8, zorder=4, color=S.INK,
                    path_effects=[pe.withStroke(linewidth=3, foreground=S.BG)])
    for n, t in (("input", "input"), ("logits", "answer")):
        px, py = P[n]
        ax.scatter(px, py, s=130, c=S.INK, zorder=3)
        ax.text(px, py - 0.12, t, ha="center", va="top", fontsize=9, color=S.INK)
    for c, L in enumerate(cols):
        if 0 <= L < 99:
            ax.text(c, -1.42, str(L), ha="center", va="center", fontsize=8, color=S.MUTED)
    ax.text(-0.9, -1.42, "layer", ha="right", va="center", fontsize=8, color=S.MUTED)
    ax.set_xlim(-1.3, len(cols) - 0.1)
    ax.set_ylim(-1.55, 1.3)
    ax.axis("off")
