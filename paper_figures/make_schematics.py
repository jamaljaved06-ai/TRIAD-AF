"""Schematics of the paper (Figures 1 and 2). Usage: python make_schematics.py <output_folder>

Changes for the paper, each a factual correction:
  * sampler steps: the arm C3 augmentation set used 200 DDIM steps and the 50-step corpus
    served the transfer, memorization and low-data experiments, so no single step count
    is printed for the augmentation path;
  * output band: only the frozen classifiers were tested externally, not every component;
  * the long in-figure subtitle is dropped, because the journal caption carries it.
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from pathlib import Path

NAVY, TERRA, SLATE = "#0B1F3A", "#C66B3D", "#5B6B73"
MIST, PAPER, LINE = "#E8EDF1", "#FFFFFF", "#C9D4DC"
STEEL = "#8CA0B3"
DPI = 300
OUT = Path(sys.argv[1])

plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": PAPER,
                     "axes.facecolor": PAPER, "savefig.facecolor": PAPER})


def _beat(n, p_wave=True):
    t = np.linspace(0, 1, n)
    y = np.zeros(n)
    if p_wave:
        y += 0.13 * np.exp(-((t - 0.18) ** 2) / (2 * 0.028 ** 2))
    y += -0.09 * np.exp(-((t - 0.36) ** 2) / (2 * 0.011 ** 2))
    y += 1.00 * np.exp(-((t - 0.40) ** 2) / (2 * 0.010 ** 2))
    y += -0.22 * np.exp(-((t - 0.45) ** 2) / (2 * 0.013 ** 2))
    y += 0.26 * np.exp(-((t - 0.68) ** 2) / (2 * 0.045 ** 2))
    return y


def _strip(kind, n=600, seed=3):
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    pos = 20
    while pos < n - 30:
        rr = 150 if kind == "sinus" else max(70, min(int(rng.normal(130, 42)), 240))
        w = min(rr, n - pos)
        y[pos:pos + w] += _beat(w, p_wave=(kind == "sinus"))[:w]
        pos += rr
    if kind == "af":
        y += 0.035 * np.convolve(rng.normal(0, 1, n), np.ones(7) / 7, mode="same")
    return y + rng.normal(0, 0.006, n)


def mini(ax, x, y, w, h, kind, colour=NAVY, border=SLATE, seed=3, lw=0.75, n=600):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=PAPER, edgecolor=border, lw=1.0, zorder=3))
    s = _strip(kind, n=n, seed=seed)
    s = s / np.abs(s).max()
    xs = np.linspace(x + w * 0.04, x + w * 0.96, len(s))
    ax.plot(xs, y + h * 0.5 + h * 0.34 * s, color=colour, lw=lw, zorder=4)


def noisy(ax, x, y, w, h, mix, border=SLATE, seed=5, colour=NAVY):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=PAPER, edgecolor=border, lw=1.0, zorder=3))
    rng = np.random.default_rng(seed)
    base = _strip("af", n=420, seed=9)
    base = base / np.abs(base).max()
    s = mix * rng.normal(0, 0.38, 420) + (1 - mix) * base
    xs = np.linspace(x + w * 0.04, x + w * 0.96, len(s))
    ax.plot(xs, y + h * 0.5 + h * 0.30 * s, color=colour, lw=0.7, zorder=4)


def arrow(ax, x1, y1, x2, y2, colour=SLATE, lw=1.1, style="-|>"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=5,
                arrowprops=dict(arrowstyle=style, color=colour, lw=lw,
                                shrinkA=0, shrinkB=0, mutation_scale=9))


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=DPI, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print("wrote", stem)


def fitcheck(fig, ax, reg, name):
    fig.canvas.draw()
    rnd = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    bad = []
    for artist, left, right, nm in reg:
        bb = artist.get_window_extent(renderer=rnd)
        xa = inv.transform((bb.x0, bb.y0))[0]
        xb = inv.transform((bb.x1, bb.y0))[0]
        over = max(left - xa, xb - right, 0.0)
        if over > 0.25:
            bad.append(f"{nm} overflows by {over:.2f}")
    if bad:
        raise AssertionError("text overflow:\n  " + "\n  ".join(bad))
    print(f"  {name} fit check: {len(reg)} strings inside their blocks")


def _scaled(ax, x, y, w, h, alpha, colour=NAVY, border=SLATE, seed=5, n=300):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=PAPER, edgecolor=border, lw=0.9, zorder=3))
    sg = _strip("af", n=n, seed=seed)
    sg = sg / np.abs(sg).max()
    xs = np.linspace(x + w * 0.06, x + w * 0.94, len(sg))
    ax.plot(xs, y + h * 0.5 + h * 0.33 * alpha * sg, color=colour, lw=0.65, zorder=4)


def triad():
    fig = plt.figure(figsize=(13.0, 8.0))
    ax = fig.add_axes([0.01, 0.03, 0.98, 0.96])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    reg = []

    def put(x, y, txt, fs, col, bold=False, ha="center", va="center", span=None, name="",
            style=None, z=6):
        t = ax.text(x, y, txt, ha=ha, va=va, color=col, fontsize=fs,
                    fontweight="bold" if bold else "normal", linespacing=1.6, style=style, zorder=z)
        if span is not None:
            reg.append((t, span[0], span[1], name))
        return t

    BL, BR = 5.0, 95.0
    RAIL_L, RAIL_R = 2.2, 97.8

    def row(y0, y1, num, title):
        ax.add_patch(Rectangle((BL, y0), BR - BL, y1 - y0, facecolor=PAPER, edgecolor=STEEL,
                               lw=0.9, zorder=2))
        put(BL + 2.0, y1 - 2.7, num, 11.0, TERRA, bold=True, ha="left", span=(BL + 1.5, BL + 10),
            name=f"{num} numeral")
        t = put(BL + 7.5, y1 - 2.9, title, 9.2, NAVY, bold=True, ha="left", span=(BL + 7, BR - 2),
                name=f"{num} title")
        fig.canvas.draw()
        bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
        inv = ax.transData.inverted()
        wx = inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0]
        ax.plot([BL + 7.5, BL + 7.5 + wx], [y1 - 4.9, y1 - 4.9], color=TERRA, lw=1.4,
                solid_capstyle="butt", zorder=5)

    ax.add_patch(Rectangle((BL, 91), BR - BL, 8, facecolor=MIST, edgecolor=MIST, zorder=2))
    put(BL + 1.5, 97.2, "INPUT", 6.4, TERRA, bold=True, ha="left", span=(BL + 1, BL + 12), name="in tag")
    mini(ax, BL + 1.5, 92.0, 12, 4.6, "af", seed=4, lw=0.55, n=380)
    put(21.0, 95.0, "PTB-XL v1.0.3   ·   21,423 recordings   ·   12 leads   ·   10 s at 100 Hz",
        7.6, NAVY, bold=True, ha="left", span=(20.5, 62), name="input line")
    cw, cg, x0c = 4.9, 0.6, 62.0
    for i, l in enumerate(["NORM", "MI", "STTC", "CD", "HYP", "AFIB"]):
        cx = x0c + i * (cw + cg)
        af = l == "AFIB"
        ax.add_patch(Rectangle((cx, 92.7), cw, 4.6, facecolor=TERRA if af else PAPER,
                               edgecolor=TERRA if af else STEEL, lw=0.9, zorder=3))
        ax.text(cx + cw / 2, 95.0, l, ha="center", va="center", color=PAPER if af else NAVY,
                fontsize=4.7, fontweight="bold" if af else "normal", zorder=4)

    row(68, 88, "I", "Multi-label classification")
    CY = 76.5
    for k in range(4):
        mini(ax, 7.5, 71.4 + k * 2.6, 13, 2.3, "af", seed=5 + k, lw=0.45, n=300)
    put(14.0, 69.6, "12 leads × 1,000 samples", 5.9, SLATE, span=(6, 22), name="I in")
    arrow(ax, 21.5, CY, 25.0, CY, lw=1.0)
    ax.add_patch(Rectangle((26, CY - 5.75), 3.6, 11.5, facecolor=STEEL, edgecolor=STEEL, zorder=3))
    ax.text(27.8, CY, "stem", ha="center", va="center", color=PAPER, fontsize=5.0,
            fontweight="bold", rotation=90, zorder=4)
    for i, (hh, cc, lab) in enumerate(zip([12.0, 9.6, 7.6, 6.0],
                                          ["#4A5F74", "#2F4A63", "#1A3350", NAVY],
                                          ["64", "128", "256", "512"])):
        bx = 32.0 + i * 6.0
        ax.add_patch(Rectangle((bx, CY - hh / 2), 4.4, hh, facecolor=cc, edgecolor=cc, zorder=3))
        ax.text(bx + 2.2, CY, lab, ha="center", va="center", color=PAPER, fontsize=5.2,
                fontweight="bold", rotation=90, zorder=4)
    put(31.0, 69.6, "xresnet1d101   ·   four residual stages   ·   33.1 M parameters", 5.9, SLATE,
        ha="left", span=(25, 62), name="I net")
    arrow(ax, 56.8, CY, 60.5, CY, lw=1.0)
    put(58.6, 79.0, "global pool", 5.6, SLATE, style="italic", span=(53, 64), name="I pool")
    bars = [("NORM", 0.14), ("MI", 0.09), ("STTC", 0.22), ("CD", 0.16), ("HYP", 0.07), ("AFIB", 0.93)]
    BX, BW = 68.0, 22.0
    ax.plot([BX, BX], [69.8, 83.0], color=LINE, lw=0.8, zorder=3)
    for i, (nm, v) in enumerate(bars):
        yy = 82.2 - i * 2.2
        af = nm == "AFIB"
        ax.add_patch(Rectangle((BX, yy - 0.75), BW * v, 1.5, facecolor=TERRA if af else STEEL,
                               edgecolor="none", zorder=4))
        ax.text(BX - 0.8, yy, nm, ha="right", va="center", color=TERRA if af else SLATE,
                fontsize=4.9, fontweight="bold" if af else "normal", zorder=4)
    put(BX + BW / 2, 69.6, "six independent sigmoids, not a softmax", 5.9, SLATE, span=(63, 94),
        name="I out")

    row(38, 65, "II", "AtriaDiff  ·  conditional generation")
    GY = 51.0
    noisy(ax, 7.0, GY - 6, 13, 12, 1.0, seed=31)
    put(13.5, 42.8, "$x_T$   noise", 6.1, SLATE, span=(6, 21), name="II xt")
    arrow(ax, 20.6, GY, 23.4, GY, lw=1.0)
    enc_x, dec_x = [24.5, 30.0, 35.5, 41.0], [55.5, 61.0, 66.5, 72.0]
    hs = [8.6, 6.9, 5.5, 4.4]
    cols = ["#4A5F74", "#2F4A63", "#1A3350", NAVY]
    ATTN = {35.5, 41.0, 55.5, 61.0}
    for bx, hh, cc, lab in zip(enc_x, hs, cols, ["64", "128", "256", "512"]):
        at = bx in ATTN
        ax.add_patch(Rectangle((bx, GY - hh / 2), 4.0, hh, facecolor=cc,
                               edgecolor=TERRA if at else cc, lw=1.5 if at else 1.0, zorder=3))
        ax.text(bx + 2.0, GY, lab, ha="center", va="center", color=PAPER, fontsize=5.0,
                fontweight="bold", rotation=90, zorder=4)
    ax.add_patch(Rectangle((47.0, GY - 2.2), 5.0, 4.4, facecolor=TERRA, edgecolor=TERRA, zorder=3))
    ax.text(49.5, GY, "mid", ha="center", va="center", color=PAPER, fontsize=5.0,
            fontweight="bold", zorder=4)
    for bx, hh, cc, lab in zip(dec_x, list(reversed(hs)), list(reversed(cols)),
                               ["512", "256", "128", "64"]):
        at = bx in ATTN
        ax.add_patch(Rectangle((bx, GY - hh / 2), 4.0, hh, facecolor=cc,
                               edgecolor=TERRA if at else cc, lw=1.5 if at else 1.0, zorder=3))
        ax.text(bx + 2.0, GY, lab, ha="center", va="center", color=PAPER, fontsize=5.0,
                fontweight="bold", rotation=90, zorder=4)
    for (xe, he), (xd, hd), yl in zip(zip(enc_x[:3], hs[:3]),
                                      zip(list(reversed(dec_x))[:3], list(reversed(hs))[-3:][::-1]),
                                      (58.5, 57.4, 56.3)):
        te, td = GY + he / 2, GY + hd / 2
        ax.plot([xe + 2.0, xe + 2.0, xd + 2.0], [te + 0.2, yl, yl], color=STEEL, lw=0.9, zorder=2.5)
        arrow(ax, xd + 2.0, yl, xd + 2.0, td + 0.3, colour=STEEL, lw=0.9)
    put(50.0, 60.0, "skip connections", 5.8, SLATE, style="italic", span=(40, 62), name="II skip")
    put(14.5, 40.2, "terracotta outline: self-attention", 5.3, TERRA, span=(6, 23.5), name="II attn")
    arrow(ax, 76.4, GY, 79.4, GY, colour=TERRA, lw=1.1)
    mini(ax, 80.0, GY - 6, 13, 12, "af", colour=TERRA, border=TERRA, seed=21, lw=0.6, n=320)
    put(86.5, 42.8, "$x_0$   synthetic AF", 6.1, TERRA, bold=True, span=(78, 94), name="II x0")
    put(86.5, 59.8, "DDIM sampling\nguidance 1.5", 5.8, SLATE, span=(78, 94), name="II ddim")
    ax.add_patch(Rectangle((24.5, 39.3), 51.5, 4.4, facecolor=NAVY, edgecolor=NAVY, zorder=3))
    put(50.25, 41.5, "conditioned on   [  sinusoidal timestep  ‖  NORM  MI  STTC  CD  HYP  AFIB  ]",
        6.0, PAPER, bold=True, span=(25, 75.5), name="II cond")
    for xx in (28, 34, 40, 49.5, 59, 65, 71):
        arrow(ax, xx, 43.9, xx, 45.6, colour=TERRA, lw=0.8)
    put(22.4, 44.7, "FiLM", 5.4, TERRA, bold=True, span=(20.8, 24.3), name="II film")

    row(14, 35, "III", "Amplitude-controlled attribution")
    AY = 22.5
    for i, al in enumerate([0.0, 0.25, 0.5, 0.75, 1.0]):
        bx = 7.0 + i * 7.6
        _scaled(ax, bx, AY - 5.5, 6.6, 11, al, colour=TERRA if i == 4 else NAVY,
                border=TERRA if i == 4 else SLATE, seed=13)
        if i < 4:
            arrow(ax, bx + 6.7, AY, bx + 7.5, AY, lw=0.8)
    put(10.3, 15.6, "baseline", 5.6, SLATE, span=(6, 15), name="III base")
    put(41.0, 15.6, "real input", 5.6, TERRA, bold=True, span=(36, 46), name="III input")
    put(25.6, 15.6, "straight-line path, 128 steps", 5.6, SLATE, style="italic", span=(14, 37),
        name="III path")
    arrow(ax, 45.2, AY, 48.6, AY, lw=1.0)
    ax.add_patch(Rectangle((49.2, AY - 5.0), 13.5, 10.0, facecolor=MIST, edgecolor=MIST, zorder=3))
    put(55.95, AY + 1.8, "∫ gradients", 7.0, NAVY, bold=True, span=(49.2, 62.7), name="III ig")
    put(55.95, AY - 2.0, "along the path\nLRP × 2 alongside", 5.5, SLATE, span=(49.2, 62.7),
        name="III ig sub")
    arrow(ax, 63.3, AY, 66.6, AY, lw=1.0)
    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    rel = [0.30, 0.46, 0.44, 0.52, 0.40, 0.55, 1.00, 0.78, 0.68, 0.62, 0.58, 0.54]
    LX, LW = 70.5, 8.0
    for i, (nm, v) in enumerate(zip(leads, rel)):
        yy = 27.6 - i * 0.92
        v1 = nm == "V1"
        ax.add_patch(Rectangle((LX, yy - 0.34), LW * v, 0.68, facecolor=TERRA if v1 else STEEL,
                               edgecolor="none", zorder=4))
        if v1 or nm == "I":
            ax.text(LX - 0.6, yy, nm, ha="right", va="center", color=TERRA if v1 else SLATE,
                    fontsize=4.6, fontweight="bold" if v1 else "normal", zorder=4)
    put(LX + LW / 2, 15.9, "relevance by lead", 5.6, SLATE, span=(66, 80), name="III leads")
    nb = 280
    bw = _beat(nb)
    bxs = np.linspace(83.0, 94.0, nb)
    p0, p1 = int(0.06 * nb), int(0.31 * nb)
    q0, q1 = int(0.33 * nb), int(0.48 * nb)
    ax.add_patch(Rectangle((bxs[p0], 19.0), bxs[p1] - bxs[p0], 8.6, facecolor=TERRA, alpha=0.26,
                           edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((bxs[q0], 19.0), bxs[q1] - bxs[q0], 8.6, facecolor=SLATE, alpha=0.13,
                           edgecolor="none", zorder=3))
    ax.plot(bxs, 20.8 + 5.0 * bw, color=NAVY, lw=0.9, zorder=4)
    put((bxs[p0] + bxs[p1]) / 2, 17.9, "P / PR", 5.3, TERRA, bold=True, span=(81, 95), name="III pr")
    put((bxs[q0] + bxs[q1]) / 2, 17.9, "QRS", 5.3, SLATE, span=(81, 95), name="III qrs")
    put(88.5, 15.9, "per unit of signal", 5.6, SLATE, span=(80, 95), name="III region")

    ax.plot([RAIL_L, RAIL_L], [23.0, 95.0], color=SLATE, lw=1.0, zorder=1)
    ax.plot([RAIL_L, BL - 0.4], [95.0, 95.0], color=SLATE, lw=1.0, zorder=1)
    for yy in (76.5, 51.0, 22.5):
        arrow(ax, RAIL_L, yy, BL - 0.4, yy, lw=1.0)
    ax.plot([RAIL_R, RAIL_R], [10.9, 76.5], color=SLATE, lw=1.0, zorder=1)
    ax.plot([BR + 0.4, RAIL_R], [76.5, 76.5], color=SLATE, lw=1.0, zorder=1)
    ax.plot([50.0, RAIL_R], [10.9, 10.9], color=SLATE, lw=1.0, zorder=1)
    arrow(ax, 50.0, 10.9, 50.0, 9.7, lw=1.0)
    arrow(ax, 50.0, 65.4, 50.0, 67.6, colour=TERRA, lw=1.4)
    put(51.2, 66.5, "6,377 synthetic AF added to the training set (arm C3)", 6.0, TERRA, bold=True,
        ha="left", span=(51, 95), name="feedback")

    ax.add_patch(Rectangle((BL, 1.5), BR - BL, 8.0, facecolor=NAVY, edgecolor=NAVY, zorder=2))
    put(50, 7.0, "Frozen classifiers and thresholds tested once on external data", 8.0, PAPER,
        bold=True, span=(BL + 1, BR - 1), name="out title")
    put(50, 3.6, "Chapman-Shaoxing 10,246   ·   Ningbo 34,904   ·   Georgia 10,258   ·   "
                 "55,408 recordings in total", 7.0, MIST, span=(BL + 1, BR - 1), name="out sub")
    fitcheck(fig, ax, reg, "triad")
    save(fig, "fig1_triad")


def atriadiff():
    fig = plt.figure(figsize=(13.0, 9.0))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    reg = []

    def put(x, y, txt, fs, col, bold=False, ha="center", va="center", span=None, name="",
            style=None, z=6):
        t = ax.text(x, y, txt, ha=ha, va=va, color=col, fontsize=fs,
                    fontweight="bold" if bold else "normal", linespacing=1.6, style=style, zorder=z)
        if span is not None:
            reg.append((t, span[0], span[1], name))
        return t

    BL, BR = 3.0, 97.0

    def band(y0, y1, letter, title):
        ax.add_patch(Rectangle((BL, y0), BR - BL, y1 - y0, facecolor=PAPER, edgecolor=STEEL,
                               lw=0.9, zorder=2))
        put(BL + 1.8, y1 - 2.8, letter, 10.5, TERRA, bold=True, ha="left", span=(BL + 1.4, BL + 8),
            name=f"{letter} letter")
        t = put(BL + 6.5, y1 - 3.0, title, 9.0, NAVY, bold=True, ha="left", span=(BL + 6, BR - 2),
                name=f"{letter} title")
        fig.canvas.draw()
        bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
        inv = ax.transData.inverted()
        wx = inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0]
        ax.plot([BL + 6.5, BL + 6.5 + wx], [y1 - 5.0, y1 - 5.0], color=TERRA, lw=1.4,
                solid_capstyle="butt", zorder=5)

    band(82, 99, "a", "Forward process  ·  Gaussian noise added over 1,000 timesteps, cosine schedule")
    mixes = [0.0, 0.16, 0.38, 0.68, 1.0]
    labs = ["$x_0$   real AF", "$x_t$", "$x_t$", "$x_t$", "$x_T$   noise"]
    for i, (m, lab) in enumerate(zip(mixes, labs)):
        x = 5.0 + i * 18.4
        noisy(ax, x, 85.4, 15.0, 7.8, m, border=TERRA if i == 0 else SLATE,
              colour=TERRA if i == 0 else NAVY, seed=7 + i)
        put(x + 7.5, 83.6, lab, 6.4, TERRA if i == 0 else SLATE, bold=(i in (0, 4)),
            span=(x - 1, x + 16), name=f"a lab {i}")
        if i < 4:
            arrow(ax, x + 15.6, 89.3, x + 17.8, 89.3, lw=1.0)

    band(24, 80, "b", "Denoising network  ·  one-dimensional U-Net, two residual blocks per level, "
                      "four-head self-attention at the two coarsest levels")
    BW, BH = 8.0, 6.0
    xs_enc = [4.5, 15.0, 25.5, 36.0]
    xs_dec = [57.0, 67.5, 78.0, 88.5]
    x_mid, y_mid, MH = 46.5, 35.0, 5.0
    ys = [60.0, 53.5, 47.0, 40.5]
    cols = ["#4A5F74", "#2F4A63", "#1A3350", NAVY]
    chans, lens = ["64", "128", "256", "512"], ["1000", "500", "250", "125"]
    ATTN = {2, 3}

    def blk(x, y, col, ch, ln, attn, name):
        ax.add_patch(Rectangle((x, y - BH / 2), BW, BH, facecolor=col, edgecolor=TERRA if attn else col,
                               lw=1.5 if attn else 1.0, zorder=3))
        t1 = ax.text(x + BW / 2, y + 1.2, f"{ch} ch", ha="center", va="center", color=PAPER,
                     fontsize=5.9, fontweight="bold", zorder=4)
        t2 = ax.text(x + BW / 2, y - 1.4, ln, ha="center", va="center", color=MIST, fontsize=5.4,
                     zorder=4)
        reg.append((t1, x, x + BW, f"{name} ch"))
        reg.append((t2, x, x + BW, f"{name} len"))

    for i in range(4):
        blk(xs_enc[i], ys[i], cols[i], chans[i], lens[i], i in ATTN, f"b enc{i}")
        blk(xs_dec[3 - i], ys[i], cols[i], chans[i], lens[i], i in ATTN, f"b dec{i}")
    ax.add_patch(Rectangle((x_mid, y_mid - MH / 2), 6.0, MH, facecolor=TERRA, edgecolor=TERRA, zorder=3))
    t = ax.text(x_mid + 3.0, y_mid, "mid", ha="center", va="center", color=PAPER, fontsize=5.9,
                fontweight="bold", zorder=4)
    reg.append((t, x_mid, x_mid + 6.0, "b mid"))
    OFF = 1.6
    for i in range(3):
        arrow(ax, xs_enc[i] + BW + 0.3, ys[i] - OFF, xs_enc[i + 1] - 0.3, ys[i + 1] + OFF, lw=1.0)
    arrow(ax, xs_enc[3] + BW + 0.3, ys[3] - OFF, x_mid - 0.3, y_mid + MH / 2 - 0.4, lw=1.0)
    arrow(ax, x_mid + 6.0 + 0.3, y_mid + MH / 2 - 0.4, xs_dec[0] - 0.3, ys[3] - OFF, lw=1.0)
    for j in range(3):
        arrow(ax, xs_dec[j] + BW + 0.3, ys[3 - j] + OFF, xs_dec[j + 1] - 0.3, ys[2 - j] - OFF, lw=1.0)
    wi, hi = fig.get_size_inches() * ax.get_position().size
    ASPECT = wi / hi
    for i, bulge in enumerate((9.0, 9.5, 10.0, 4.5)):
        x0, x1 = xs_enc[i] + BW / 2, xs_dec[3 - i] + BW / 2
        y0 = ys[i] + BH / 2
        rad = -2.0 * bulge / ((x1 - x0) * ASPECT)
        ax.annotate("", xy=(x1, y0), xytext=(x0, y0), zorder=2.5,
                    arrowprops=dict(arrowstyle="-|>", color=STEEL, lw=0.95, shrinkA=0, shrinkB=0,
                                    mutation_scale=8, connectionstyle=f"arc3,rad={rad:.4f}"))
    put(50.5, 69.0, "skip connections", 6.0, SLATE, style="italic", span=(41, 60), name="b skip")
    put(8.5, 68.5, "noisy input $x_t$\n12 × 1000", 6.2, SLATE, span=(4, 21), name="b in")
    put(92.5, 68.5, "predicted noise\n12 × 1000", 6.2, SLATE, span=(79, 97), name="b out")
    ax.add_patch(Rectangle((BL + 1.5, 26.2), BR - BL - 3.0, 4.2, facecolor=MIST, edgecolor=MIST, zorder=3))
    put(50.0, 28.3, "FiLM   ·   per-channel scale and shift from  [  sinusoidal timestep embedding  ‖  "
                    "six-label vector  ]   in every residual block", 6.5, NAVY, bold=True,
        span=(BL + 2, BR - 2), name="b film")
    for x, y, hh in ([(xs_enc[i] + BW / 2, ys[i], BH / 2) for i in range(4)] +
                     [(x_mid + 3.0, y_mid, MH / 2)] +
                     [(xs_dec[3 - i] + BW / 2, ys[i], BH / 2) for i in range(4)]):
        arrow(ax, x, 30.5, x, y - hh - 0.3, colour=TERRA, lw=0.8)

    band(1, 22, "c", "Reverse sampling  ·  DDIM with classifier-free guidance")
    noisy(ax, 5.0, 5.6, 14.0, 9.0, 1.0, seed=31)
    put(12.0, 3.6, "$x_T$   noise", 6.3, SLATE, span=(4, 20), name="c xt")
    ax.add_patch(Rectangle((25.0, 11.4), 23.0, 4.8, facecolor=MIST, edgecolor=MIST, zorder=3))
    put(36.5, 13.8, "conditional   $\\epsilon_\\theta(x_t,\\,c)$", 6.6, NAVY, span=(25, 48), name="c cond")
    ax.add_patch(Rectangle((25.0, 5.0), 23.0, 4.8, facecolor=MIST, edgecolor=MIST, zorder=3))
    put(36.5, 7.4, "unconditional   $\\epsilon_\\theta(x_t)$", 6.6, SLATE, span=(25, 48), name="c uncond")
    arrow(ax, 19.4, 11.4, 24.4, 13.8, lw=1.0)
    arrow(ax, 19.4, 9.8, 24.4, 7.4, lw=1.0)
    ax.add_patch(Rectangle((54.0, 7.2), 14.0, 6.8, facecolor=TERRA, edgecolor=TERRA, zorder=3))
    put(61.0, 10.6, "guidance\n$w = 1.5$", 6.6, PAPER, bold=True, span=(54, 68), name="c guide")
    arrow(ax, 48.4, 13.8, 53.4, 11.9, lw=1.0)
    arrow(ax, 48.4, 7.4, 53.4, 9.3, lw=1.0)
    arrow(ax, 68.4, 10.6, 73.4, 10.6, colour=TERRA, lw=1.1)
    mini(ax, 74.0, 5.6, 19.0, 9.0, "af", colour=TERRA, border=TERRA, seed=21, lw=0.6, n=340)
    put(83.5, 3.6, "$x_0$   synthetic AF", 6.3, TERRA, bold=True, span=(72, 95), name="c x0")
    put(50.0, 1.9, "Label dropout 0.1 during training makes the unconditional prediction available.  "
                   "Values are clamped at the 99.9th percentile of the real distribution.", 6.2, SLATE,
        span=(BL + 2, BR - 2), name="c note")
    fitcheck(fig, ax, reg, "atriadiff")
    save(fig, "fig2_atriadiff")


triad()
atriadiff()
