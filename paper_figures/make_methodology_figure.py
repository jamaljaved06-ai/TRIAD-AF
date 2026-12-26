"""Figure 2 of the paper: the TRIAD-AF methodology in eight steps.
Usage: python make_methodology_figure.py <output_folder>"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

plt.rcParams.update({"font.family": "Liberation Sans", "pdf.fonttype": 42, "ps.fonttype": 42})

NAVY = "#1F3A5F"
TERRA = "#C8693A"
GREY = "#6B7280"
LIGHT = "#F3F5F8"
EDGE = "#B8C2CF"
TEXT = "#1A1A1A"

W, H = 7.48, 5.35
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def stage(x, y, w, h, num, title, accent=NAVY):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=LIGHT, ec=EDGE, lw=0.8, zorder=1))
    band = 0.27
    ax.add_patch(FancyBboxPatch((x, y + h - band), w, band, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=accent, ec=accent, lw=0.8, zorder=2))
    ax.add_patch(Rectangle((x, y + h - band), w, band * 0.45, fc=accent, ec="none", zorder=2))
    ax.add_patch(plt.Circle((x + 0.17, y + h - band / 2), 0.095, fc="white", ec="none", zorder=3))
    ax.text(x + 0.17, y + h - band / 2, str(num), ha="center", va="center", fontsize=7.5,
            fontweight="bold", color=accent, zorder=4)
    ax.text(x + 0.32, y + h - band / 2, title, ha="left", va="center", fontsize=7.6,
            fontweight="bold", color="white", zorder=4)
    return x, y, w, h


def txt(x, y, s, size=6.4, color=TEXT, weight="normal", ha="left", style="normal"):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va="top",
            fontstyle=style, linespacing=1.25, zorder=5)


def arrow(p, q, color=NAVY, lw=1.3, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, color=color, lw=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=6,
                                 shrinkA=0, shrinkB=0))


def ecg(n=500, irregular=False, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    sig = np.zeros(n)
    beats = np.cumsum(rng.uniform(0.17, 0.33, 8)) if irregular else np.arange(0.08, 1.0, 0.22)
    for b in beats:
        if b > 0.97:
            break
        if not irregular:
            sig += 0.12 * np.exp(-((t - (b - 0.045)) / 0.012) ** 2)
        sig += 1.0 * np.exp(-((t - b) / 0.0045) ** 2) - 0.25 * np.exp(-((t - b - 0.012) / 0.006) ** 2)
        sig += 0.22 * np.exp(-((t - (b + 0.09)) / 0.025) ** 2)
    if irregular:
        sig += 0.04 * np.sin(2 * np.pi * 45 * t)
    return t, sig


def mini_ecg(x, y, w, h, color=NAVY, irregular=False, seed=0, lw=0.8):
    t, s = ecg(irregular=irregular, seed=seed)
    s = (s - s.min()) / (s.max() - s.min())
    ax.plot(x + t * w, y + s * h, color=color, lw=lw, zorder=5, solid_capstyle="round")


# ---------------- geometry
m = 0.10
gap = 0.22
bw = (W - 2 * m - 3 * gap) / 4
row1_y, row1_h = 2.78, 2.42
row2_y, row2_h = 0.42, 2.10
xs = [m + i * (bw + gap) for i in range(4)]

# ---------------- row 1
# 1 Data acquisition
x, y, w, h = stage(xs[0], row1_y, bw, row1_h, 1, "Data acquisition")
mini_ecg(x + 0.12, y + h - 0.70, w - 0.24, 0.30, seed=1)
txt(x + 0.10, y + h - 0.80, "Twelve-lead ECG recordings,\n10 s each", 6.4)
txt(x + 0.10, y + h - 1.17, "Development data", 6.4, weight="bold")
txt(x + 0.10, y + h - 1.34, "one public clinical database,\nused to build the models", 6.2)
txt(x + 0.10, y + h - 1.65, "(PTB-XL)", 5.4, GREY)
txt(x + 0.10, y + h - 1.83, "Test data", 6.4, weight="bold")
txt(x + 0.10, y + h - 2.00, "three hospital databases,\nnever seen in development", 6.2)
txt(x + 0.10, y + h - 2.31, "(Chapman-Shaoxing, Ningbo, Georgia)", 5.4, GREY)

# 2 Preprocessing
x, y, w, h = stage(xs[1], row1_y, bw, row1_h, 2, "Preprocessing")
t, s = ecg(seed=2)
rng = np.random.default_rng(3)
noisy = s + 0.25 * np.sin(2 * np.pi * 1.5 * t) + 0.06 * rng.standard_normal(len(t))
for arr, yy, col in [(noisy, y + h - 0.68, "#9AA6B2"), (s, y + h - 1.10, NAVY)]:
    a = (arr - arr.min()) / (arr.max() - arr.min())
    ax.plot(x + 0.12 + t * (w - 0.24), yy + a * 0.28, color=col, lw=0.7, zorder=5)
ax.text(x + w / 2, y + h - 0.71, "raw", fontsize=5.2, color=GREY, ha="center", va="top")
ax.text(x + w / 2, y + h - 1.13, "filtered", fontsize=5.2, color=GREY, ha="center", va="top")
txt(x + 0.10, y + h - 1.30, "\u2022 Band-pass filtering removes\n   baseline drift and noise", 6.2)
txt(x + 0.10, y + h - 1.66, "\u2022 Each lead standardized with\n   training-set statistics", 6.2)
txt(x + 0.10, y + h - 2.02, "\u2022 Patient-wise split into\n   training, validation, test", 6.2)

# 3 Label formulation
x, y, w, h = stage(xs[2], row1_y, bw, row1_h, 3, "Label formulation")
txt(x + 0.10, y + h - 0.40, "Each recording gets six yes/no\nlabels (it may carry several):", 6.2)
labels = ["Normal ECG", "Myocardial infarction", "ST/T change", "Conduction disturbance",
          "Hypertrophy", "Atrial fibrillation (AF)"]
cy = y + h - 0.86
for i, lab in enumerate(labels):
    af = i == 5
    ax.add_patch(FancyBboxPatch((x + 0.12, cy - 0.205), w - 0.24, 0.17,
                                boxstyle="round,pad=0,rounding_size=0.04",
                                fc=TERRA if af else "white", ec=TERRA if af else EDGE, lw=0.6, zorder=4))
    ax.text(x + 0.20, cy - 0.12, lab, fontsize=6.1, color="white" if af else TEXT,
            fontweight="bold" if af else "normal", va="center", zorder=5)
    cy -= 0.215
txt(x + 0.10, cy - 0.06, "AF added as its own class", 5.6, TERRA, style="italic")

# 4 Class-imbalance handling
x4, y4, w4, h4 = stage(xs[3], row1_y, bw, row1_h, 4, "AF imbalance handling", accent=NAVY)
txt(x4 + 0.10, y4 + h4 - 0.38, "AF is rare, so four strategies\nare compared, one at a time:", 6.2)
opts = [("a", "No augmentation", "baseline"),
        ("b", "MLSMOTE", "interpolation: new ECGs mixed\nfrom similar real ECGs"),
        ("c", "AtriaDiff", "our diffusion generator: synthetic\nAF ECGs, checked for copying"),
        ("d", "Class weighting", "AF errors weigh more\nin the training loss")]
cy = y4 + h4 - 0.74
for key, head, sub in opts:
    gen = key == "c"
    col = TERRA if gen else NAVY
    ax.add_patch(plt.Circle((x4 + 0.19, cy - 0.06), 0.065, fc=col, ec="none", zorder=5))
    ax.text(x4 + 0.19, cy - 0.06, key, fontsize=5.6, color="white", ha="center", va="center",
            fontweight="bold", zorder=6)
    txt(x4 + 0.31, cy, head, 6.2, col if gen else TEXT, weight="bold")
    txt(x4 + 0.31, cy - 0.15, sub, 5.6, GREY)
    cy -= 0.44 if "\n" in sub else 0.33

# ---------------- row 2
# 5 Classification model
x, y, w, h = stage(xs[0], row2_y, bw, row2_h, 5, "AJ-ResNet classifier")
gy = y + h - 0.58   # centre line of the graphic row
mini_ecg(x + 0.12, gy - 0.10, 0.40, 0.20, seed=5)
ax.text(x + 0.32, gy - 0.14, "12 leads", fontsize=5.0, color=GREY, ha="center", va="top")
for i, (hh, cc) in enumerate([(0.26, "#7C8FA8"), (0.21, "#5E7491"), (0.16, "#41597A"), (0.11, NAVY)]):
    ax.add_patch(Rectangle((x + 0.64 + i * 0.12, gy - hh / 2), 0.085, hh, fc=cc, ec="none", zorder=5))
arrow((x + 1.15, gy), (x + 1.30, gy), lw=0.8)
for i in range(6):
    ax.add_patch(Rectangle((x + 1.34, gy - 0.14 + i * 0.05), 0.20, 0.036,
                           fc=TERRA if i == 0 else "#9AA6B2", ec="none", zorder=5))
ax.text(x + 1.44, gy - 0.18, "6 classes", fontsize=5.0, color=GREY, ha="center", va="top")
txt(x + 0.10, y + h - 0.92, "Customized one-dimensional\ndeep residual network", 6.2, weight="bold")
txt(x + 0.10, y + h - 1.24, "\u2022 Widened stages for the\n   12-lead signal", 6.2)
txt(x + 0.10, y + h - 1.54, "\u2022 Six-label output, one\n   probability per class", 6.2)
txt(x + 0.10, y + h - 1.84, "\u2022 Per-class thresholds from\n   validation data", 6.2)

# 6 Evaluation
x, y, w, h = stage(xs[1], row2_y, bw, row2_h, 6, "Evaluation")
txt(x + 0.10, y + h - 0.40, "Same models tested in three\nsettings:", 6.2)
evs = [("Internal test", "held-out patients"), ("Low-data", "only 10% of real AF kept"),
       ("External, frozen", "other hospitals, no retuning")]
cy = y + h - 0.80
for head, sub in evs:
    ax.add_patch(Rectangle((x + 0.12, cy - 0.27), 0.035, 0.27, fc=NAVY, ec="none", zorder=5))
    txt(x + 0.22, cy, head, 6.2, weight="bold")
    txt(x + 0.22, cy - 0.15, sub, 5.8, GREY)
    cy -= 0.36
txt(x + 0.10, cy + 0.02, "AUROC, AUPRC, F1, sensitivity,\nspecificity, PPV, paired tests", 5.6, GREY)

# 7 Explainability
x, y, w, h = stage(xs[2], row2_y, bw, row2_h, 7, "Explainability")
t, s = ecg(seed=7)
s = (s - s.min()) / (s.max() - s.min())
xx = x + 0.12 + t * (w - 0.24)
rel = np.convolve(np.abs(np.gradient(s)), np.ones(15) / 15, mode="same")
rel = rel / rel.max()
for i in range(0, len(t) - 1, 4):
    ax.add_patch(Rectangle((xx[i], y + h - 0.70), xx[min(i + 4, len(t) - 1)] - xx[i], 0.34,
                           fc=TERRA, alpha=0.08 + 0.55 * rel[i], ec="none", zorder=4))
ax.plot(xx, y + h - 0.68 + s * 0.30, color=NAVY, lw=0.7, zorder=5)
txt(x + 0.10, y + h - 0.82, "Integrated Gradients and\nLayer-wise Relevance Propagation", 6.2, weight="bold")
txt(x + 0.10, y + h - 1.18, "\u2022 Which leads drive the AF\n   decision", 6.2)
txt(x + 0.10, y + h - 1.54, "\u2022 Which part of the heartbeat,\n   corrected for signal amplitude", 6.2)

# Key findings (graphical)
x, y, w, h = stage(xs[3], row2_y, bw, row2_h, 8, "Key findings", accent=TERRA)
from matplotlib.patches import Wedge as _W
rows = 5
top = y + h - 0.30
step = (h - 0.36) / rows
ix = x + 0.12          # icon box left
iw, ih = 0.42, step - 0.08
tx = x + 0.58          # text left
def row_y(k):
    return top - (k + 1) * step + 0.04

# 1 AF best identified: six bars, AF tallest
yy = row_y(0)
for i, hgt in enumerate([0.70, 0.62, 0.66, 0.64, 0.52, 0.95]):
    ax.add_patch(Rectangle((ix + i * 0.068, yy), 0.05, ih * hgt, fc=TERRA if i == 5 else "#9AA6B2", ec="none", zorder=5))
txt(tx, yy + ih + 0.01, "AF is the best-identified\nof the six labels", 5.5)

# 2 strategies separate abroad: four bars, two up one down
yy = row_y(1)
base = yy + ih * 0.45
ax.plot([ix, ix + iw], [base, base], color=GREY, lw=0.5, ls=":", zorder=5)
for i, (d, col) in enumerate([(0.0, NAVY), (-0.30, "#9AA6B2"), (0.42, TERRA), (0.42, NAVY)]):
    bx = ix + 0.02 + i * 0.105
    ax.add_patch(Rectangle((bx, base if d >= 0 else base + d * ih), 0.07, max(abs(d) * ih, 0.012),
                           fc=col, ec="none", zorder=5))
txt(tx, yy + ih + 0.01, "Abroad: AtriaDiff and class\nweight help; MLSMOTE hurts", 5.5)

# 3 scarce AF: generator recovers most
yy = row_y(2)
ax.add_patch(Rectangle((ix + 0.02, yy), 0.08, ih * 0.95, fc="none", ec=GREY, lw=0.5, ls="--", zorder=5))
ax.add_patch(Rectangle((ix + 0.14, yy), 0.08, ih * 0.40, fc="#9AA6B2", ec="none", zorder=5))
ax.add_patch(Rectangle((ix + 0.26, yy), 0.08, ih * 0.85, fc=TERRA, ec="none", zorder=5))
txt(tx, yy + ih + 0.01, "With scarce AF data,\nAtriaDiff recovers the most", 5.5)

# 4 failure modes: flutter saw-tooth and a fast-rate gauge
yy = row_y(3)
tt = np.linspace(0, 1, 120)
saw = (tt * 7) % 1
ax.plot(ix + tt * 0.20, yy + 0.04 + saw * ih * 0.6, color=NAVY, lw=0.6, zorder=5)
gx, gy = ix + 0.33, yy + 0.06
ax.add_patch(_W((gx, gy), 0.10, 0, 180, width=0.025, fc="#D7DDE5", ec="none", zorder=5))
ax.add_patch(_W((gx, gy), 0.10, 0, 45, width=0.025, fc=TERRA, ec="none", zorder=6))
ax.plot([gx, gx + 0.08 * np.cos(np.radians(30))], [gy, gy + 0.08 * np.sin(np.radians(30))], color=NAVY, lw=0.8, zorder=7)
txt(tx, yy + ih + 0.01, "False alarms on atrial flutter\nand at fast heart rates", 5.5)

# 5 relevance before the QRS
yy = row_y(4)
t5, s5 = ecg(seed=11)
s5 = (s5 - s5.min()) / (s5.max() - s5.min())
for b in np.arange(0.08, 1.0, 0.22):
    ax.add_patch(Rectangle((ix + (b - 0.07) * iw, yy), 0.045 * iw / 0.42 * 0.42, ih * 0.9,
                           fc=TERRA, alpha=0.45, ec="none", zorder=4))
ax.plot(ix + t5 * iw, yy + s5 * ih * 0.85, color=NAVY, lw=0.6, zorder=5)
txt(tx, yy + ih + 0.01, "Per unit of signal, highest\nwhere the P wave should be", 5.5)

# ---------------- arrows
amid = row1_y + row1_h / 2 + 0.25
for i in range(3):
    arrow((xs[i] + bw + 0.02, amid), (xs[i + 1] - 0.02, amid))
bmid = row2_y + row2_h / 2 + 0.25
for i in range(3):
    arrow((xs[i] + bw + 0.02, bmid), (xs[i + 1] - 0.02, bmid))
# wrap from stage 4 to stage 5
yw = (row1_y + row2_y + row2_h) / 2
xc = xs[3] + bw / 2
ax.plot([xc, xc], [row1_y - 0.02, yw], color=NAVY, lw=1.3, zorder=6)
ax.plot([xc, xs[0] + bw / 2], [yw, yw], color=NAVY, lw=1.3, zorder=6)
arrow((xs[0] + bw / 2, yw), (xs[0] + bw / 2, row2_y + row2_h + 0.02))
ax.text((xc + xs[0] + bw / 2) / 2, yw + 0.04, "each strategy trains the same AJ-ResNet classifier, with five random seeds",
        fontsize=5.6, color=GREY, ha="center", va="bottom", style="italic",
        bbox=dict(fc="white", ec="none", pad=0.5), zorder=7)
# test data bypass note: external databases go to evaluation
ax.text(xs[1] + bw / 2, row2_y - 0.08, "the three hospital databases enter only here, after the models are frozen",
        fontsize=5.4, color=GREY, ha="center", va="top", style="italic")

for ext in ("pdf", "png"):
    fig.savefig(Path(sys.argv[1]) / f"Figure_2.{ext}", dpi=300 if ext == "png" else None)
