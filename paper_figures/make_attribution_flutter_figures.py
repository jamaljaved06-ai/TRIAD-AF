"""Figure 13 (Integrated Gradients and two LRP rules compared) and Figure 15 (rhythm irregularity
of verified atrial flutter). Reads the folder written by export_attribution_flutter_kaggle.py.
Usage: python make_attribution_flutter_figures.py <export_folder> <output_folder>"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from pathlib import Path

NAVY, TERRA, SLATE = "#0B1F3A", "#C66B3D", "#5B6B73"
MIST, PAPER, LINE, STEEL = "#E8EDF1", "#FFFFFF", "#C9D4DC", "#8CA0B3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": SLATE,
                     "axes.labelcolor": NAVY, "xtick.color": SLATE, "ytick.color": SLATE,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "figure.facecolor": PAPER})
D = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
METH = [("IG", "Integrated Gradients", NAVY, "o", "-"),
        ("LRP_nocanon", r"LRP, $\epsilon$+ rule", TERRA, "s", "-"),
        ("LRP_A2B1_nocanon", r"LRP, $\alpha$2$\beta$1 rule", STEEL, "^", "-")]


def letter(ax, s):
    ax.text(-0.13, 1.05, s, transform=ax.transAxes, fontsize=12, fontweight="bold", color=NAVY, va="bottom")


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=400, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def windows(ax, ytop):
    ax.axvspan(-200, -80, color=TERRA, alpha=0.10, lw=0, zorder=0)
    ax.axvspan(-60, 60, color=STEEL, alpha=0.18, lw=0, zorder=0)
    ax.text(-140, ytop, "P/PR", ha="center", va="top", fontsize=7, color=TERRA)
    ax.text(0, ytop, "QRS", ha="center", va="top", fontsize=7, color=SLATE)


# ------------------------------------------------------------------ attribution methods
ls = pd.read_csv(D / "lead_scores_summary.csv")
bp = pd.read_csv(D / "beat_profiles_summary.csv")
amp = np.load(D / "amplitude_profiles_abs.npy")
amp = (amp / amp.sum(1, keepdims=True)).mean(0)
offs = np.linspace(-300, 300, 61)

fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.95), gridspec_kw={"width_ratios": [1.25, 1, 1]})
ax = axes[0]
for k, (m, lab, c, mk, _) in enumerate(METH):
    d = ls[ls.run == f"C1_none_{m}"].set_index("lead").loc[LEADS]
    x = np.arange(12) + (k - 1) * 0.24
    ax.errorbar(x, d["mean"], yerr=[d["mean"] - d.ci_low, d.ci_high - d["mean"]], fmt=mk, ms=3.6,
                color=c, lw=0.8, capsize=1.5, label=lab, mec=PAPER, mew=0.4)
ax.axhline(1 / 12, color=SLATE, ls="--", lw=0.7)
ax.set_xticks(range(12)); ax.set_xticklabels(LEADS, fontsize=6.4, rotation=45)
ax.set_ylabel("share of relevance (arm C1)")
ax.legend(fontsize=6.0, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, handletextpad=0.3, columnspacing=0.8)
letter(ax, "a")

ax = axes[1]
for m, lab, c, mk, ls_ in METH:
    d = bp[bp.run == f"C1_none_{m}"]
    ax.plot(d.offset_ms, d["mean"], color=c, lw=1.1, label=lab)
    ax.fill_between(d.offset_ms, d.ci_low, d.ci_high, color=c, alpha=0.15, lw=0)
ax.plot(offs, amp, color="black", lw=0.9, ls=":", label="signal amplitude")
top = max(bp["ci_high"].max(), amp.max()) * 1.08
ax.set_ylim(0, top); windows(ax, top * 0.99)
ax.set_xlabel("time from R peak (ms)"); ax.set_ylabel("share of beat-window relevance")
ax.legend(fontsize=6.0, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, handlelength=1.6, columnspacing=0.8)
letter(ax, "b")

ax = axes[2]
for m, lab, c, _, _ in METH[:2]:
    for arm, ls_, nm in (("C1_none", "-", "C1"), ("C3_diffusion", "--", "C3")):
        d = bp[bp.run == f"{arm}_{m}"]
        ax.plot(d.offset_ms, d["mean"], color=c, lw=1.1, ls=ls_, label=f"{nm}, {lab}")
top3 = bp[bp.run.str.contains("_IG|_LRP_nocanon")]["mean"].max() * 1.12
ax.set_ylim(0, top3); windows(ax, top3 * 0.99)
ax.set_xlabel("time from R peak (ms)")
ax.legend(fontsize=5.9, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, handlelength=2.0, columnspacing=0.8)
letter(ax, "c")
fig.tight_layout(w_pad=1.2)
save(fig, "Figure_13")

# ------------------------------------------------------------------ flutter irregularity
v3 = pd.read_csv(D / "v3_chapman_per_record.csv")
fl = v3[v3.is_verified_flutter]; af = v3[v3.is_verified_af]
called = fl.p_AF_C1_none >= 0.524
bins = np.linspace(0, 0.6, 31)
fig, ax = plt.subplots(figsize=(3.6, 2.55))
ax.hist(fl.cv_rr[~called], bins=bins, density=True, color=STEEL, alpha=0.75,
        label=f"flutter, not called AF by C1 (n = {int((~called).sum())})")
ax.hist(fl.cv_rr[called], bins=bins, density=True, histtype="step", lw=1.4, color=TERRA,
        label=f"flutter, called AF by C1 (n = {int(called.sum())})")
ax.hist(af.cv_rr.dropna(), bins=bins, density=True, histtype="step", lw=1.0, ls="--", color=NAVY,
        label=f"verified AF, reference (n = {int(af.cv_rr.notna().sum())})")
ax.set_xlabel("RR irregularity (coefficient of variation)")
ax.set_ylabel("density")
ax.set_xlim(0, 0.6)
ax.legend(fontsize=6.4, loc="upper right")
fig.tight_layout()
save(fig, "Figure_15")
print(int(called.sum()), int((~called).sum()), round(called.mean() * 100, 1))
