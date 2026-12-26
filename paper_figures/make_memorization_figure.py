"""Figure 5 of the paper: the two record-level memorization tests and their results.
Usage: python make_memorization_figure.py <output_folder>"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

plt.rcParams.update({"font.family": "Liberation Sans", "pdf.fonttype": 42})

NAVY = "#1F3A5F"
TERRA = "#C8693A"
GREY = "#6B7280"
TEXT = "#1A1A1A"


def arrow(ax, p, q, color=NAVY, lw=1.2, ms=9, rad=0.0, z=6, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


def rbox(ax, x, y, w, h, fc, ec="none", lw=0.8, r=0.06, z=1, alpha=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha))



W, H = 7.48, 2.75
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
LIGHT, EDGE = "#F3F5F8", "#B8C2CF"

cols = [
    ("A", "Distance to the training set",
     "Are synthetic AF recordings closer to the\nreal training recordings than held-out real\nAF recordings are?",
     "ratio of mean nearest-neighbor distances,\nsynthetic vs. held-out real AF",
     "0.9955", "copying would give a ratio well below 1"),
    ("B", "Distance to its own source record",
     "Is each synthetic recording nearest to the one\nreal recording it was conditioned on, among\nall training recordings?",
     "rank of the own source record among\nall training recordings",
     "0 of 1,210 at rank one", "copying would put nearly all at rank one"),
]
bw, gap = 3.50, 0.28
x0 = (W - 2 * bw - gap) / 2
for i, (key, title, q, meas, val, note) in enumerate(cols):
    x = x0 + i * (bw + gap)
    # question card
    rbox(ax, x, 1.62, bw, 1.02, LIGHT, ec=EDGE, lw=0.8, r=0.05, z=1)
    ax.add_patch(Circle((x + 0.24, 2.38), 0.13, fc=NAVY, ec="none", zorder=3))
    ax.text(x + 0.24, 2.38, key, color="white", fontsize=8, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(x + 0.45, 2.38, f"Test {key}: {title}", color=NAVY, fontsize=7.8, fontweight="bold", va="center", zorder=4)
    ax.text(x + bw / 2, 2.12, q, color=TEXT, fontsize=6.8, ha="center", va="top", linespacing=1.3, zorder=4)
    arrow(ax, (x + bw / 2, 1.60), (x + bw / 2, 1.44), color=GREY, lw=1.0, ms=7)
    # measure card
    rbox(ax, x, 0.96, bw, 0.46, "white", ec=EDGE, lw=0.8, r=0.04, z=1)
    ax.text(x + bw / 2, 1.19, meas, color=GREY, fontsize=6.6, ha="center", va="center", linespacing=1.3, zorder=4)
    arrow(ax, (x + bw / 2, 0.94), (x + bw / 2, 0.78), color=TERRA, lw=1.0, ms=7)
    # result card
    rbox(ax, x, 0.12, bw, 0.64, NAVY, r=0.04, z=1)
    ax.text(x + bw / 2, 0.53, val, color="white", fontsize=9.5, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(x + bw / 2, 0.28, note, color="#D9E2EC", fontsize=6.6, ha="center", va="center", zorder=4)

for ext in ("png", "pdf"):
    fig.savefig(Path(sys.argv[1]) / f"Figure_5.{ext}", dpi=300 if ext == "png" else None)
