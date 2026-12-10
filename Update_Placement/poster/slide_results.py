"""Slide body: 'Results (arithmetic)'. Draft layout.

Left: test accuracy vs. adapter parameters for the four placement methods (3 seeds each, mean line + seed dots),
with dashed reference lines. Right top: paired differences with 95% bootstrap CIs (step 4.8 comparisons.json).
Right bottom: per-category gain of ContrastLoRA over CircuitLoRA at the medium budget (error analysis).
Numbers: results/runs_nb4.csv (test split) and results/nb4_final/step4.8_module_final/comparisons.json.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style as S
from circuit_graph import OUT, RES

COL = {"ContrastLoRA": "#e0a020", "CircuitLoRA": S.METHOD["CircuitLoRA"], "AttrSize": "#2f8f6f",
       "Random": "#8a919c"}      # gold/green darkened so lines read on white (validator: lightness band)
BUDGETS = ["small", "medium", "large"]
CATS = {"addsub/add/carry/1-100": "add, carry", "addsub/add/nocarry/301-500": "add, no carry",
        "addsub/sub/borrow/101-300": "sub, borrow", "addsub/sub/noborrow/301-500": "sub, no borrow",
        "function/slope1-10": "function, slope 1--10", "function/slope11-20": "function, slope 11--20"}


def runs():
    r = pd.read_csv(os.path.join(RES, "runs_nb4.csv"))
    r = r[r.eval_split == "test"]
    pick = lambda step, m, b: r[(r.step == step) & (r.method == m) & (r.budget == b)]
    rows = {"ContrastLoRA": [pick("4.8_module_final", "contrast_module", "small"),
                             pick("4.7_modules", "contrast_module", "medium"), pick("4.7_modules", "contrast_module", "large")],
            "AttrSize": [pick("4.8_module_final", "contrast_module", "small"),       # same set as ContrastLoRA at small
                         pick("4.7_modules", "attrsize_module", "medium"), pick("4.7_modules", "attrsize_module", "large")],
            # at small CircuitLoRA's layer 0 is the same set as layer-unit ContrastLoRA, so its runs are logged as "contrast"
            "CircuitLoRA": [pick("4.3_selected", "contrast", "small")] + [pick("4.3_selected", "circuitlora", b)
                                                                          for b in BUDGETS[1:]],
            "Random": [pick("4.8_module_final", "random_module", b) for b in BUDGETS]}
    ref = r[r.step == "4.5_reference"].groupby("method").acc.mean()
    ft = r[(r.step == "4.5_reference") & (r.method == "full_ft")]
    mix = {}
    for name, m in (("ContrastLoRA", "contrast_mixed"), ("CircuitLoRA", "circuitlora_mixed"), ("Random", "random_mixed")):
        d = r[(r.step == "4.4_mixed") & (r.method == m)]
        hi = sorted({int(k.split("layers.")[1].split(".")[0]) for k, v in json.loads(d.placement.iloc[0]).items() if v == 32})
        mix[name] = dict(acc=d.acc, layers=hi)
    # same 5 layers without the rank-8 adapters elsewhere (selected-only, layer unit, large budget)
    mix["ContrastLoRA"]["base"] = pick("4.3_selected", "contrast", "large").acc
    mix["CircuitLoRA"]["base"] = pick("4.3_selected", "circuitlora", "large").acc
    return rows, ref, mix, ft


def curve(ax, rows, ref, comp):
    x = np.arange(3)
    for name, rs in rows.items():
        m = [d.acc.mean() for d in rs]
        ax.fill_between(x, [d.acc.min() for d in rs], [d.acc.max() for d in rs], color=COL[name], alpha=0.2,
                        lw=0, zorder=1)                                   # range over the 3 seeds
        lw = 3 if name == "ContrastLoRA" else 2
        ax.plot(x, m, color=COL[name], lw=lw, zorder=3, solid_capstyle="round")
        ax.scatter(x, m, s=70 if name == "ContrastLoRA" else 45, color=COL[name], edgecolor=S.BG, lw=1.5, zorder=4)
        dy = {"ContrastLoRA": 0.35, "AttrSize": -0.45, "CircuitLoRA": -0.45, "Random": 0}[name]
        ax.text(2.12, m[-1] + dy, rf"\textbf{{{name}}}" if name == "ContrastLoRA" else name, color=S.INK,
                fontsize=11, va="center")
    for key, lab in (("lora_r16", r"LoRA rank 16, all modules (12.6M)"), ("full_ft", "full fine-tuning (1.4B)"),
                     ("lora_r2", r"LoRA rank 2, all modules (1.6M)")):
        ax.axhline(ref[key], color=S.MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(2.72 if key == "lora_r2" else -0.27, ref[key] + 0.12, lab, fontsize=8.5, color=S.MUTED, va="bottom", ha="right" if key == "lora_r2" else "left", bbox=dict(fc=S.BG, ec="none", pad=1.5), zorder=5)
    for i, b in enumerate(BUDGETS):                                       # ContrastLoRA - CircuitLoRA on the chart
        c = comp[f"contrast_module_minus_circuitlora/{b}"]
        top, bot = rows["ContrastLoRA"][i].acc.mean(), rows["CircuitLoRA"][i].acc.mean()
        xb = x[i] + 0.07
        ax.plot([xb - 0.025, xb, xb, xb - 0.025], [top, top, bot, bot], color=S.INK, lw=1.1, zorder=5)
        prim = b == "medium"
        head = f"{c['diff']:+.2f}"
        head = r"\textbf{" + head + r"} $\star$" if prim else head
        ci = f"[{c['ci_low']:+.2f}, {c['ci_high']:+.2f}]"
        ax.text(x[i], 87.6, r"\shortstack{" + head + r"\\{\scriptsize " + ci + "}}", fontsize=12 if prim else 10.5,
                ha="center", va="center", zorder=6)
    ax.set_xticks(x)
    ax.set_xticklabels([r"\shortstack{small\\$\approx$1.1M}", r"\shortstack{medium\\$\approx$2.2M}",
                        r"\shortstack{large\\$\approx$5.2M}"])
    ax.set_xlim(-0.3, 2.75)
    ax.set_yticks(range(72, 87, 2))
    ax.set_ylim(71, 89.2)
    ax.set_ylabel("test accuracy (\\%)")
    ax.text(0.0, 1.02, r"\textbf{Test accuracy by parameter budget}", transform=ax.transAxes, fontsize=13,
            va="bottom")
    ax.text(0.99, 0.02, "untuned model: 23.0\\%", transform=ax.transAxes, fontsize=8.5, color=S.MUTED, ha="right")
    clean(ax)
    ax.grid(axis="y", color="#eceef2", lw=0.8)


def per_category(ax, rows):
    c = rows["ContrastLoRA"][1]
    k = rows["CircuitLoRA"][1]
    gain = [c[f"acc_{cat}"].mean() - k[f"acc_{cat}"].mean() for cat in CATS]
    order = np.argsort(gain)
    y = np.arange(len(CATS))
    g = np.array(gain)[order]
    ax.barh(y, g, height=0.62, color=[COL["ContrastLoRA"] if v > 0 else S.FAILURE for v in g], zorder=2)
    for yi, v in zip(y, g):
        ax.text(v + (0.15 if v >= 0 else -0.15), yi, f"{v:+.1f}", fontsize=8.5, va="center",
                ha="left" if v >= 0 else "right")
    ax.set_yticks(y, [list(CATS.values())[i] for i in order], fontsize=9)
    ax.axvline(0, color=S.INK, lw=1)
    lim = max(abs(g)) + 1.2
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("ContrastLoRA $-$ CircuitLoRA (points)")
    ax.text(0.0, 1.02, r"\textbf{Gain over CircuitLoRA by category (medium)}", transform=ax.transAxes, fontsize=13, va="bottom")
    clean(ax, left=False)
    ax.tick_params(axis="y", length=0)


def crossover(ax, rows, mix, comp):
    """Each method's own top-5 layers alone vs the same layers inside the mixed-rank setup: the methods swap places."""
    for name in ("CircuitLoRA", "ContrastLoRA"):
        a = [mix[name]["base"], mix[name]["acc"]]
        m = [d.mean() for d in a]
        ax.fill_between([0, 1], [d.min() for d in a], [d.max() for d in a], color=COL[name], alpha=0.2, lw=0)
        ax.plot([0, 1], m, color=COL[name], lw=3 if name == "ContrastLoRA" else 2, zorder=3)
        ax.scatter([0, 1], m, s=60, color=COL[name], edgecolor=S.BG, lw=1.5, zorder=4)
        for xi, v in zip((0, 1), m):
            ax.text(xi + (-0.06 if xi == 0 else 0.06), v, f"{v + 1e-9:.1f}", fontsize=9.5, va="center",
                    ha="right" if xi == 0 else "left")
        ax.text(1.27, m[1], rf"\textbf{{{name}}}" if name == "ContrastLoRA" else name, fontsize=10, va="center")
    for xi, key in ((0, "contrast_layer_minus_circuitlora/large"), (1, "contrast_mixed_minus_circuitlora_mixed/mixed")):
        c = comp[key]
        ax.text(xi, 86.6, r"\shortstack{" + f"{c['diff']:+.2f}" + r"\\{\scriptsize " +
                f"[{c['ci_low']:+.2f}, {c['ci_high']:+.2f}]" + "}}", fontsize=10, ha="center", va="center")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([r"\shortstack{top 5 layers only\\5.2M}",
                        r"\shortstack{same 5 layers at rank 32\\+ rank 8 on all others, 10.2M}"], fontsize=9)
    ax.set_xlim(-0.45, 1.75)
    ax.set_ylim(81.5, 87.4)
    ax.set_yticks([82, 84, 86])
    ax.grid(axis="y", color="#eceef2", lw=0.8)
    ax.text(0.0, 1.03, r"\textbf{Adding rank 8 everywhere (mixed rank)}", transform=ax.transAxes, fontsize=13,
            va="bottom")
    clean(ax)


def by_category(ax, rows, ref_cat):
    """Medium budget, accuracy per category: where methods separate and where all of them stall."""
    order = ["function/slope1-10", "addsub/add/carry/1-100", "function/slope11-20", "addsub/sub/borrow/101-300",
             "addsub/add/nocarry/301-500", "addsub/sub/noborrow/301-500"]
    y = np.arange(len(order))[::-1]
    for name, off in (("Random", 0), ("CircuitLoRA", 0), ("ContrastLoRA", 0)):
        v = [rows[name][1][f"acc_{c}"].mean() for c in order]
        ax.scatter(v, y, s=70 if name == "ContrastLoRA" else 45, color=COL[name], edgecolor=S.BG, lw=1.2,
                   zorder=4 if name == "ContrastLoRA" else 3)
    ax.scatter(ref_cat, y, s=60, facecolor="none", edgecolor=S.INK, lw=1.2, zorder=5, label="full fine-tuning")
    ax.axhspan(-0.5, 1.5, color="#f6edd2", alpha=0.6, lw=0, zorder=0)
    ax.text(100.5, 0.5, r"\shortstack[r]{larger numbers (301--500):\\every method stalls}", fontsize=8.5,
            color=S.MUTED, va="center", ha="right")
    ax.set_yticks(y, [CATS[c] for c in order], fontsize=9)
    ax.set_xlim(62, 101)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.grid(axis="x", color="#eceef2", lw=0.8)
    ax.set_xlabel("test accuracy (\\%), medium budget", fontsize=9)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8.5, handletextpad=0.3,
              borderaxespad=0.2)
    ax.text(0.0, 1.03, r"\textbf{Accuracy by problem type}", transform=ax.transAxes, fontsize=13, va="bottom")
    clean(ax, left=False)
    ax.tick_params(axis="y", length=0)


def rank_layers(ax, mix):
    """Which 5 layers got rank 32 in the mixed-rank setup, per method."""
    names = ["CircuitLoRA", "ContrastLoRA"]
    for i, name in enumerate(names):
        for L in range(24):
            on = L in mix[name]["layers"]
            ax.add_patch(plt.Rectangle((L + 0.06, i + 0.12), 0.88, 0.76, fc=COL[name] if on else "#eef0f3",
                                       ec="none"))
    ax.set_xlim(0, 24)
    ax.set_ylim(-0.1, 2)
    ax.set_yticks([0.5, 1.5], names, fontsize=9)
    ax.set_xticks([L + 0.5 for L in (0, 4, 8, 12, 16, 20, 23)], [0, 4, 8, 12, 16, 20, 23], fontsize=8.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("layer", fontsize=9)
    ax.text(0.0, 1.06, r"\parbox{4.6in}{\raggedright Layers given rank 32. CircuitLoRA's are early; ours are mid-network, "
            r"where solved and failed problems differ. Our guess: with an adapter on every layer, extra capacity "
            r"helps more early.}", transform=ax.transAxes, fontsize=9, color=S.MUTED, va="bottom")


def clean(ax, left=True):
    for s in ("top", "right") + (() if left else ("left",)):
        ax.spines[s].set_visible(False)
    for s in ax.spines.values():
        s.set_color("#c4c9d2")


def main():
    S.use()
    rows, ref, mix, ft = runs()
    comp = json.load(open(os.path.join(RES, "nb4_final/step4.8_module_final/comparisons.json")))
    comp["contrast_layer_minus_circuitlora/large"] = json.load(open(os.path.join(
        RES, "nb4_final/step4.6_report/headline.json")))["budgets_other"]["large"]
    fig = plt.figure(figsize=(13.33, 7.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.6, 0.4], height_ratios=[0.5, 0.5], hspace=0.55, wspace=0.38,
                          left=0.06, right=0.96, top=0.88, bottom=0.17)
    curve(fig.add_subplot(gs[:, 0]), rows, ref, comp)
    crossover(fig.add_subplot(gs[0, 1]), rows, mix, comp)
    order = ["function/slope1-10", "addsub/add/carry/1-100", "function/slope11-20", "addsub/sub/borrow/101-300",
             "addsub/add/nocarry/301-500", "addsub/sub/noborrow/301-500"]
    by_category(fig.add_subplot(gs[1, 1]), rows, [ft[f"acc_{c}"].mean() for c in order])
    fig.text(0.012, 0.985, r"\textbf{Results: Arithmetic (Pythia-1.4B)}", fontsize=17, va="top")
    fig.text(0.06, 0.105, r"\parbox{11.6in}{\itshape " "Test set (2,000 problems), 3 seeds per run; shading shows the range across seeds. Numbers above the chart: ContrastLoRA "
             "minus CircuitLoRA with a 95\\% bootstrap CI. $\\star$ = the main comparison, planned before testing. "
             "Mixed rank: the rank-8 learning rate was not tuned.}", va="top",
             fontsize=8.5, color=S.MUTED, style="italic")
    S.ai_note(fig, "Claude (Anthropic) helped write the relevant code and make the figures.")
    fig.savefig(os.path.join(OUT, "slide_results.png"), dpi=300)
    print("ok")


if __name__ == "__main__":
    main()
