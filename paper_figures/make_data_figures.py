"""Data figures 3 to 7 of the paper. Every number is copied from the printed outputs of the
notebooks in ../notebooks (11, 14, 18, 20, 25, 26, 27, 28 and 29). Nothing is recomputed here.
Usage: python make_data_figures.py <output_folder>"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

NAVY, TERRA, SLATE = "#0B1F3A", "#C66B3D", "#5B6B73"
MIST, PAPER, LINE, STEEL = "#E8EDF1", "#FFFFFF", "#C9D4DC", "#8CA0B3"
OUT = Path(sys.argv[1])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": SLATE,
                     "axes.labelcolor": NAVY, "xtick.color": SLATE, "ytick.color": SLATE,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlecolor": NAVY,
                     "legend.frameon": False, "figure.facecolor": PAPER})
ARMS = ["C1 none", "C2 MLSMOTE", "C3 AtriaDiff", "C5 class weighting"]
COL = {"C1 none": NAVY, "C2 MLSMOTE": STEEL, "C3 AtriaDiff": TERRA, "C5 class weighting": SLATE}
MRK = {"C1 none": "o", "C2 MLSMOTE": "v", "C3 AtriaDiff": "s", "C5 class weighting": "D"}


def letter(ax, s):
    ax.text(-0.12, 1.06, s, transform=ax.transAxes, fontsize=12, fontweight="bold", color=NAVY,
            va="bottom", ha="left")


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("wrote", stem)


# ------------------------------------------------------------- Figure 3: inside PTB-XL
def fig3():
    fig = plt.figure(figsize=(7.2, 3.3))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 0.25, 1.6, 0.05], hspace=0.65, wspace=0.35)
    cms = {"C1 none": (1998, 14, 17, 135), "C2 MLSMOTE": (1994, 18, 15, 137),
           "C3 AtriaDiff": (1993, 19, 17, 135), "C5 class weighting": (2004, 8, 19, 133)}
    for k, arm in enumerate(ARMS):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        tn, fp, fn, tp = cms[arm]
        m = np.array([[tn, fp], [fn, tp]])
        shade = np.array([[0.0, 1.0], [1.0, 0.0]])
        ax.imshow(shade, cmap=matplotlib.colors.ListedColormap([MIST, "#F3DCCF"]), vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(m):
            ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=8.5,
                    color=TERRA if (i != j) else NAVY, fontweight="bold")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["no AF", "AF"], fontsize=7)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["no AF", "AF"], fontsize=7)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(arm, fontsize=7.8, color=COL[arm] if arm != "C2 MLSMOTE" else SLATE, pad=3)
        if k % 2 == 0:
            ax.set_ylabel("true", fontsize=7)
        if k // 2 == 1:
            ax.set_xlabel("predicted", fontsize=7)
        if k == 0:
            letter(ax, "a")
    ax = fig.add_subplot(gs[:, 3])
    labs = ["NORM", "MI", "STTC", "CD", "HYP", "AF"]
    f1 = [0.86040, 0.75290, 0.78571, 0.77258, 0.64158, 0.89701]
    spec = [0.80266, 0.90768, 0.90268, 0.95866, 0.93849, 0.99304]
    y = np.arange(6)[::-1]
    ax.barh(y + 0.18, f1, height=0.34, color=[TERRA if l == "AF" else STEEL for l in labs], label="F1")
    ax.barh(y - 0.18, spec, height=0.34, color=[NAVY if l == "AF" else LINE for l in labs],
            label="specificity")
    for yy, a, b in zip(y, f1, spec):
        ax.text(a + 0.01, yy + 0.18, f"{a:.3f}", va="center", fontsize=6.5, color=SLATE)
        ax.text(b + 0.01, yy - 0.18, f"{b:.3f}", va="center", fontsize=6.5, color=SLATE)
    ax.set_yticks(y); ax.set_yticklabels(labs)
    ax.get_yticklabels()[5].set_color(TERRA); ax.get_yticklabels()[5].set_fontweight("bold")
    ax.set_xlim(0.5, 1.08); ax.set_xlabel("arm C1, seed ensemble")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7, handles=[
        matplotlib.patches.Patch(color=STEEL, label="F1"),
        matplotlib.patches.Patch(color=LINE, label="specificity")])
    letter(ax, "b")
    save(fig, "fig3_internal")


# ------------------------------------------------------------- Figure 4: forest plot
def fig4():
    rows = [  # cohort, comparison, dAUPRC, lo, hi, dAUROC, lo, hi
        ("Chapman-Shaoxing", "C2 MLSMOTE", -0.05018, -0.06715, -0.03295, -0.00750, -0.00932, -0.00560),
        ("Chapman-Shaoxing", "C3 AtriaDiff", 0.03936, 0.02770, 0.05137, 0.00565, 0.00422, 0.00713),
        ("Chapman-Shaoxing", "C5 class weighting", 0.03971, 0.02929, 0.05027, 0.00650, 0.00522, 0.00784),
        ("Georgia", "C2 MLSMOTE", -0.08481, -0.11398, -0.05599, -0.00322, -0.00763, 0.00128),
        ("Georgia", "C3 AtriaDiff", 0.02444, 0.00921, 0.04122, 0.00278, -0.00121, 0.00680),
        ("Georgia", "C5 class weighting", 0.02395, 0.00862, 0.04100, 0.00713, 0.00344, 0.01122),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    ypos = [5.4, 4.4, 3.4, 1.6, 0.6, -0.4]
    for ax, (lab, i0) in zip(axes, [("difference in AUPRC against C1", 2), ("difference in AUROC against C1", 5)]):
        ax.axvline(0, color=SLATE, lw=0.8)
        for (coh, arm, *v), yy in zip(rows, ypos):
            d, lo, hi = v[i0 - 2], v[i0 - 1], v[i0]
            ax.plot([lo, hi], [yy, yy], color=COL[arm], lw=1.6)
            ax.plot(d, yy, MRK[arm], color=COL[arm], ms=5.5, mec=PAPER, mew=0.6)
            sig = lo > 0 or hi < 0
            if not sig:
                ax.text(hi, yy + 0.32, "n.s.", fontsize=6.5, color=SLATE, ha="right")
        ax.set_xlabel(lab)
        ax.axhspan(-1.0, 2.2, color=MIST, zorder=0, lw=0)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([r[1] for r in rows], fontsize=7.5)
    for a in axes:
        a.text(0.02, 5.95, "Chapman-Shaoxing", transform=matplotlib.transforms.blended_transform_factory(
            a.transAxes, a.transData), fontsize=7.2, color=NAVY, fontweight="bold", va="center")
        a.text(0.02, 1.95, "Georgia", transform=matplotlib.transforms.blended_transform_factory(
            a.transAxes, a.transData), fontsize=7.2, color=NAVY, fontweight="bold", va="center")
    axes[0].set_ylim(-1.0, 6.4)
    for a in axes:
        a.tick_params(axis="y", length=0)
    letter(axes[0], "a"); letter(axes[1], "b")
    fig.subplots_adjust(left=0.2, wspace=0.16)
    save(fig, "fig4_forest")


# ------------------------------------------------------------- Figure 5: regimes
def fig5():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.35]})
    ax = axes[0]
    arms = ["C1-low", "C2-low\nMLSMOTE", "C3-low\nAtriaDiff", "C5-low\nclass wt."]
    vals = [0.8470, 0.8069, 0.9067, 0.8608]
    cols = [NAVY, STEEL, TERRA, SLATE]
    ax.bar(range(4), vals, color=cols, width=0.62)
    ax.axhline(0.9189, color=NAVY, ls="--", lw=0.9)
    ax.text(3.45, 0.9205, "C1, full data", ha="right", va="bottom", fontsize=6.8, color=NAVY)
    ax.axhline(0.8470, color=SLATE, ls=":", lw=0.8)
    for i, (v, r) in enumerate(zip(vals, ["", "-0.557", "+0.830", "+0.193"])):
        ax.text(i, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8, color=NAVY)
        if r:
            ax.text(i, 0.786, r, ha="center", va="bottom", fontsize=6.6, color=PAPER, fontweight="bold")
    ax.set_xticks(range(4)); ax.set_xticklabels(arms, fontsize=7)
    ax.set_ylim(0.78, 0.94); ax.set_ylabel("AF AUPRC, PTB-XL test")
    ax.set_title("121 real AF training records", loc="left", fontsize=8.3)
    letter(ax, "a")

    ax = axes[1]
    cohorts = ["PTB-XL\n(internal)", "Chapman-\nShaoxing", "Georgia"]
    data = {"C1 none": [0.93791, 0.82237, 0.72756], "C2 MLSMOTE": [0.92637, 0.77216, 0.64244],
            "C3 AtriaDiff": [0.92953, 0.86201, 0.75261], "C5 class weighting": [0.94223, 0.86195, 0.75198]}
    chance = [0.07024, 0.17373, 0.05498]
    w = 0.19
    for k, arm in enumerate(ARMS):
        xs = np.arange(3) + (k - 1.5) * w
        ax.bar(xs, data[arm], width=w, color=COL[arm], label=arm)
    for i, c in enumerate(chance):
        ax.plot([i - 0.42, i + 0.42], [c, c], color=SLATE, lw=0.8, ls=":")
    ax.text(-0.42, 0.085, "chance level", fontsize=6.3, color=SLATE, ha="left")
    ax.set_xticks(range(3)); ax.set_xticklabels(cohorts, fontsize=7.2)
    ax.set_ylim(0, 1.22); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_ylabel("AF AUPRC, seed ensemble")
    ax.set_title("full training data, frozen models", loc="left", fontsize=8.3)
    ax.legend(fontsize=6.4, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    letter(ax, "b")
    fig.tight_layout()
    save(fig, "fig5_regimes")


# ------------------------------------------------------------- Figure 6: attribution
def fig6():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    sc = [0.061, 0.086, 0.086, 0.076, 0.070, 0.077, 0.130, 0.088, 0.079, 0.074, 0.087, 0.087]
    ax.bar(range(12), sc, color=[TERRA if l == "V1" else STEEL for l in leads], width=0.7)
    ax.axhline(1 / 12, color=NAVY, ls="--", lw=0.8)
    ax.text(-0.4, 1 / 12 + 0.003, "uniform", ha="left", fontsize=6.6, color=NAVY)
    ax.set_xticks(range(12)); ax.set_xticklabels(leads, fontsize=6.8, rotation=0)
    ax.set_ylabel("share of relevance (IG, arm C1)")
    ax.set_ylim(0, 0.145)
    letter(ax, "a")

    ax = axes[1]
    groups = ["signal\namplitude", "raw relevance\n(IG, C1)", "per unit of\nsignal (IG, C1)",
              "per unit of\nsignal (IG, C3)"]
    qrs = [(2.2425, 2.1822, 2.3007), (2.002, 1.946, 2.059), (0.787, 0.762, 0.813), (0.622, 0.600, 0.648)]
    ppr = [(0.4247, 0.4031, 0.4471), (0.681, 0.654, 0.711), (1.396, 1.352, 1.438), (1.383, 1.341, 1.425)]
    x = np.arange(4)
    for off, d, c, m, lab in ((-0.13, qrs, SLATE, "o", "QRS window"), (0.13, ppr, TERRA, "s", "P/PR window")):
        v = np.array([t[0] for t in d]); lo = np.array([t[1] for t in d]); hi = np.array([t[2] for t in d])
        ax.errorbar(x + off, v, yerr=[v - lo, hi - v], fmt=m, color=c, ms=5.5, capsize=2.5,
                    lw=1.2, label=lab, mec=PAPER, mew=0.6)
    ax.axhline(1.0, color=NAVY, ls="--", lw=0.8)
    ax.text(3.45, 1.03, "uniform", ha="right", fontsize=6.6, color=NAVY)
    ax.axvspan(1.5, 3.5, color=MIST, zorder=0, lw=0)
    ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=6.8)
    ax.set_xlim(-0.5, 3.5); ax.set_ylim(0, 2.5)
    ax.set_ylabel("enrichment (window share / uniform)")
    ax.legend(fontsize=7, loc="upper right")
    letter(ax, "b")
    fig.tight_layout()
    save(fig, "fig6_attribution")


# ------------------------------------------------------------- Figure 7: failure modes
def fig7():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    groups = ["verified AF\n(n = 1,780)", "verified flutter\n(n = 445)", "other\n(n = 8,021)"]
    fire = {"C1 none": [0.9556, 0.65843, 0.0674], "C2 MLSMOTE": [0.9449, 0.69438, 0.0686],
            "C3 AtriaDiff": [0.9669, 0.67416, 0.0595], "C5 class weighting": [0.9691, 0.63146, 0.0607]}
    w = 0.19
    for k, arm in enumerate(ARMS):
        ax.bar(np.arange(3) + (k - 1.5) * w, np.array(fire[arm]) * 100, width=w, color=COL[arm], label=arm)
    ax.set_xticks(range(3)); ax.set_xticklabels(groups, fontsize=7)
    ax.set_ylabel("called AF (%)"); ax.set_ylim(0, 105)
    ax.set_title("Chapman-Shaoxing", loc="left", fontsize=8.3)
    ax.legend(fontsize=6.3, loc="upper right")
    letter(ax, "a")

    ax = axes[1]
    bins = ["<60", "60-79", "80-99", "100-119", "120-139", "140-159", "≥160"]
    n = [3791, 1257, 626, 1280, 374, 240, 425]
    rates = {"C1 none": [0.0013, 0.0008, 0.0112, 0.0187, 0.1524, 0.5750, 0.7271],
             "C2 MLSMOTE": [0.0016, 0.0008, 0.0096, 0.0289, 0.1765, 0.5333, 0.7200],
             "C3 AtriaDiff": [0.0013, 0.0000, 0.0112, 0.0219, 0.1364, 0.5042, 0.6235],
             "C5 class weighting": [0.0018, 0.0008, 0.0144, 0.0219, 0.1497, 0.5292, 0.6094]}
    for arm in ARMS:
        ax.plot(range(7), np.array(rates[arm]) * 100, marker=MRK[arm], color=COL[arm], lw=1.3, ms=4.5,
                label=arm, mec=PAPER, mew=0.5)
    ax.set_xticks(range(7)); ax.set_xticklabels([f"{b}\n{v:,}" for b, v in zip(bins, n)], fontsize=6.4)
    ax.set_xlabel("heart rate (bpm) and number of recordings")
    ax.set_ylabel("false alarms (%)"); ax.set_ylim(0, 80)
    ax.set_title("recordings coded neither AF nor flutter", loc="left", fontsize=8.3)
    letter(ax, "b")
    fig.tight_layout()
    save(fig, "fig7_failures")


fig3(); fig4(); fig5(); fig6(); fig7()
