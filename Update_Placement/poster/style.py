"""Shared poster look: one palette and font for every figure (light, print-friendly)."""
import matplotlib as mpl

BG = "#ffffff"
INK = "#1b1f2a"       # main text, outlines of selected modules
MUTED = "#6b7280"
LINE = "#b8bfcc"      # block outlines, stems
BLOCK = "#f3f4f7"     # block fill
MLP_FILL = "#e9e4f3"  # MLP node fill
STREAM = "#d9dde5"    # residual stream
GHOST = "#c9ced8"     # background edges
SUCCESS = "#2166ac"   # edge stronger when the base model is right
FAILURE = "#d6604d"   # edge stronger when it is wrong
GOLD = "#f2b134"      # where adapters go
CORE = "#7fb7b0"      # strongest 1% of circuit edges (neutral teal, distinct from the sign colours)

METHOD = {            # fixed method colours for result plots
    "ContrastLoRA": GOLD, "CircuitLoRA": "#7b5ea7", "AttrSize": "#3aa17e", "Random": "#9aa1ad",
}

def use():
    mpl.rcParams.update({
        "font.family": "serif", "font.size": 11, "text.usetex": True,
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": MUTED, "pdf.fonttype": 42, "svg.fonttype": "none",
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
    })


def ai_note(fig, text, y=0.012, h=0.042):
    """AI-use strip at the bottom of a slide: gold rule on the left, beige band (matches the update-method slides)."""
    from matplotlib.patches import Rectangle
    fig.add_artist(Rectangle((0.012, y), 0.976, h, transform=fig.transFigure, fc="#f1efe9", ec="none"))
    fig.add_artist(Rectangle((0.012, y), 0.003, h, transform=fig.transFigure, fc=GOLD, ec="none"))
    fig.text(0.024, y + h / 2, r"\textbf{AI use:} " + text, fontsize=9.5, va="center", color=INK)
