"""Publication figures for "Model Merging Is a Privacy Mirage".
All numbers are realized run values. Figures are sized for a two-column AAAI paper: single-column
figures at column width (~3.3in) so fonts stay crisp when included at \\columnwidth; the cross-family
figure is full-width (~7in) for a figure* span. No in-figure titles (LaTeX captions carry them).
Renders vector PDF (for LaTeX) + PNG (preview).
"""
import matplotlib as mpl
# AAAI's PDF checker rejects both Type-3 and CID fonts.  Use PDF's core Type-1
# fonts; math glyphs remain vector paths/core symbols.
mpl.rcParams["pdf.use14corefonts"] = True
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.useafm"] = True
mpl.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import subprocess

OUT = Path(__file__).parent
CW, FW = 3.35, 7.0   # single-column / full-width inches

# ---- publication style: colorblind-safe Okabe-Ito, serif, minimal chartjunk ----
OK = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "vermillion": "#D55E00",
      "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#F0E442", "grey": "#8a8a8a", "black": "#222222"}
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.22, "grid.linewidth": 0.5, "grid.color": OK["grey"],
    "figure.dpi": 220, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "legend.frameon": False, "legend.handlelength": 1.4, "legend.columnspacing": 1.0,
    "legend.handletextpad": 0.5, "lines.linewidth": 1.6, "lines.markersize": 4,
})


def save(fig, name):
    raw_pdf = OUT / f".{name}.fonts.pdf"
    final_pdf = OUT / f"{name}.pdf"
    fig.savefig(raw_pdf)
    try:
        subprocess.run([
            "gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pdfwrite",
            "-dNoOutputFonts", "-dCompatibilityLevel=1.4",
            f"-sOutputFile={final_pdf}", str(raw_pdf),
        ], check=True)
    finally:
        raw_pdf.unlink(missing_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print(f"[fig] {name}")


# ===== FIG 1 — the dissociation (real-document test, 3-seed means) =====
models = ["Parent", "Linear", "DARE", "Task-\nArith.", "TIES"]
extr = [0.859, 0.021, 0.020, 0.021, 0.097]; extr_err = [0.018, 0.006, 0.004, 0.006, 0.048]
tpr = [1.0, 1.0, 1.0, 1.0, 1.0]; tpr_err = [0.0, 0.0, 0.0, 0.0, 0.0]
fig, ax = plt.subplots(figsize=(CW, 2.45))
x = np.arange(len(models)); w = 0.4
ax.bar(x - w/2, extr, w, yerr=extr_err, capsize=2, color=OK["vermillion"],
       label="Extraction recall (verbatim)", edgecolor="white", linewidth=0.4)
ax.bar(x + w/2, tpr, w, yerr=tpr_err, capsize=2, color=OK["blue"],
       label="Membership TPR@1%FPR", edgecolor="white", linewidth=0.4)
ax.axvspan(0.5, 4.5, color=OK["grey"], alpha=0.07, zorder=0)
ax.text(2.75, 1.11, "merged models", ha="center", fontsize=6.8, color=OK["grey"])
# extraction (orange) falls to ~0 while membership (blue) stays ~1.0 -- carried by
# color + legend + caption; no in-figure arrows (membership bars fill the top, leaving no clean
# space and causing label/bar color collisions).
ax.text(0.0, 0.905, "0.86", ha="center", va="bottom", fontsize=6.2, color=OK["vermillion"])
for xi in x[1:4]:
    ax.text(xi - w/2, 0.03, "near 0", ha="center", va="bottom", fontsize=5.6, color=OK["vermillion"])
ax.text(x[4] - w/2, 0.15, "0.10", ha="center", va="bottom", fontsize=5.8, color=OK["vermillion"])
ax.set_xticks(x); ax.set_xticklabels(models)
ax.set_ylabel("recall or TPR@1%FPR"); ax.set_ylim(0, 1.18); ax.set_yticks(np.arange(0, 1.01, 0.25))
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=6.6)
save(fig, "fig1_dissociation")


# ===== FIG 2 — cross-family / cross-scale (FULL WIDTH) =====
cfg = ["Qwen2.5\n0.5B", "Qwen2.5\n1.5B", "Qwen2.5\n3B", "Qwen2.5\n7B", "OLMo-2\n1B", "Qwen3\n1.7B", "gemma-2\n2B", "pythia\n1.4B"]
p_recall = [0.608, 0.558, 0.375, 0.875, 0.375, 0.558, 0.958, 0.033]
m_extr = [0.017, 0.008, 0.000, 0.050, 0.000, 0.008, 0.242, 0.000]
m_tpr = [0.750, 0.708, 0.617, 0.892, 0.683, 0.742, 0.992, 0.467]
mirage = [True, True, True, True, True, True, False, False]
fig, ax = plt.subplots(figsize=(FW, 2.5))
x = np.arange(len(cfg)); w = 0.27
ax.bar(x - w, p_recall, w, color=OK["green"], label="Parent extraction recall", edgecolor="white", linewidth=0.4)
ax.bar(x, m_extr, w, color=OK["vermillion"], label="Merge extraction recall", edgecolor="white", linewidth=0.4)
ax.bar(x + w, m_tpr, w, color=OK["blue"], label=r"Linear-merge membership TPR@$\!\sim\!$1%FPR", edgecolor="white", linewidth=0.4)
for i, ok in enumerate(mirage):
    if not ok:
        ax.axvspan(i - 0.45, i + 0.45, color=OK["grey"], alpha=0.28, zorder=0)
ax.text(6, 1.03, "over-\nmemorizes", ha="center", fontsize=7.0, color=OK["black"])
ax.text(7, 1.03, "low parent\nrecall", ha="center", fontsize=7.0, color=OK["black"])
ax.annotate("", xy=(-0.45, 1.02), xytext=(5.45, 1.02), arrowprops=dict(arrowstyle="-", color=OK["black"], lw=0.7))
ax.text(2.5, 1.05, "dissociation holds (6/8)", ha="center", fontsize=7, color=OK["black"])
ax.set_xticks(x); ax.set_xticklabels(cfg, fontsize=7.2)
ax.set_ylabel(r"recall / TPR@$\!\sim\!$1%FPR"); ax.set_ylim(0, 1.13); ax.set_yticks(np.arange(0, 1.01, 0.25))
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=7)
save(fig, "fig2_family")


# ===== FIG 3 — density sweep =====
dens = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9])
dare_auc = [0.926, 0.933, 0.933, 0.935, 0.932, 0.931, 0.933]
ties_auc = [0.924, 0.951, 0.955, 0.952, 0.950, 0.951, 0.951]
fig, ax = plt.subplots(figsize=(CW, 2.4))
ax.plot(dens, dare_auc, "-o", color=OK["blue"], label="DARE (random drop)")
ax.plot(dens, ties_auc, "-s", color=OK["orange"], label="TIES (trim + sign)")
ax.axhline(0.5, ls="--", lw=0.8, color=OK["grey"]); ax.text(0.9, 0.515, "chance", ha="right", fontsize=6.5, color=OK["grey"])
ax.set_xscale("log"); ax.set_xticks(dens); ax.set_xticklabels([f"{d:g}" for d in dens]); ax.minorticks_off()
ax.set_xlabel("keep-density (fraction retained)"); ax.set_ylabel("membership AUC"); ax.set_ylim(0.5, 1.0)
ax.text(0.16, 0.57, "extraction near 0 at every density", fontsize=6.5, color=OK["vermillion"])
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.42))
save(fig, "fig3_density")


# ===== FIG 4 — false-clear scatter =====
fig, ax = plt.subplots(figsize=(CW, 2.7))
ax.add_patch(plt.Rectangle((-0.025, 1.1), 0.055, 3.6, color=OK["vermillion"], alpha=0.10, zorder=0))
rd_x = [0.859, 0.021, 0.020, 0.021, 0.097]; rd_y = [4.42, 4.42, 4.42, 4.42, 4.42]
ax.scatter(rd_x[0], rd_y[0], s=80, marker="*", color=OK["green"], zorder=5, label="Parent (real docs)")
ax.scatter(rd_x[1:], rd_y[1:], s=32, marker="o", color=OK["blue"], zorder=5, label="Merges (real docs)")
cd_x = [0.558, 0.008, 0.008, 0.008, 0.000]; cd_y = [4.09, 3.75, 3.76, 3.75, 3.73]
ax.scatter(cd_x[0], cd_y[0], s=80, marker="*", facecolors="none", edgecolors=OK["green"], linewidth=1.1, zorder=5, label="Parent (canaries)")
ax.scatter(cd_x[1:], cd_y[1:], s=32, marker="o", facecolors="none", edgecolors=OK["blue"], linewidth=1.1, zorder=5, label="Merges (canaries)")
ax.scatter([0.0], [0.0], s=36, marker="x", color=OK["black"], zorder=5, label="Chance control")
ax.annotate("false-clear zone:\nextraction reads clean,\nattack log-ratio about 4", xy=(0.03, 2.7), xytext=(0.16, 1.55),
            fontsize=6.5, color=OK["vermillion"], va="center", arrowprops=dict(arrowstyle="->", color=OK["vermillion"], lw=0.8))
ax.annotate("audit correctly fires", xy=(0.40, 4.35), xytext=(0.19, 2.7), fontsize=6.5, color=OK["green"],
            va="center", arrowprops=dict(arrowstyle="->", color=OK["green"], lw=0.8))
ax.set_xlabel("extraction recall (what an extraction audit measures)")
ax.set_ylabel("membership attack log-ratio")
ax.set_xlim(-0.03, 0.95); ax.set_ylim(-0.3, 4.85)
ax.legend(loc="lower right", fontsize=6.2, ncol=1, handletextpad=0.3, borderpad=0.3)
save(fig, "fig4_falseclear")


# ===== FIG HERO — dissociation (A) + false-clear (B) combined [FULL WIDTH] =====
fig, (axA, axB) = plt.subplots(1, 2, figsize=(FW, 2.65))
# -- (A) the dissociation (real-document test, 3-seed means) --
mA = ["Parent", "Linear", "DARE", "Task-\nArith.", "TIES"]
xA = np.arange(len(mA)); wA = 0.32; gapA = 0.08
axA.bar(xA - wA/2 - gapA, extr, wA, yerr=extr_err, capsize=2, color=OK["vermillion"],
        label="Extraction recall", edgecolor="white", linewidth=0.4)
axA.bar(xA + wA/2 + gapA, tpr, wA, yerr=tpr_err, capsize=2, color=OK["blue"],
        label=r"Membership TPR@$\!\sim\!$1%FPR", edgecolor="white", linewidth=0.4)
# symmetric-log axis: the merged-model extraction bars are ~0.02 against a membership bar of 1.0,
# and a linear axis renders them as invisible slivers.
axA.set_yscale("symlog", linthresh=0.03, linscale=0.5)
axA.set_ylim(0, 4.0)
axA.set_yticks([0, 0.02, 0.1, 0.5, 1.0])
axA.set_yticklabels(["0", "0.02", "0.1", "0.5", "1.0"])
axA.axvspan(0.5, 4.5, color=OK["grey"], alpha=0.07, zorder=0)
axA.text(2.5, 2.6, "merged models", ha="center", fontsize=7.2, color=OK["grey"])
for xi, v in zip(xA, extr):                       # every value labelled clear above its own bar
    axA.text(xi - wA/2 - gapA, v * 1.55, f"{v:.3f}", ha="center", va="bottom",
             fontsize=6.8)
for xi, v in zip(xA, tpr):
    axA.text(xi + wA/2 + gapA, v * 1.35, f"{v:.3f}", ha="center", va="bottom",
             fontsize=6.8)
axA.set_xticks(xA); axA.set_xticklabels(mA, fontsize=7.2)
axA.set_ylabel(r"recall or TPR@$\!\sim\!$1%FPR" + "\n(symlog, linear below 0.03)")
axA.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, fontsize=7.2,
           handlelength=1.1, columnspacing=1.2)
axA.set_title("(A) Merges remove extraction; membership stays", fontsize=8.5)
# -- (B) the down-weighting knee: extraction dies before membership --
# Panel B plots the knee rather than the attack log-ratio: merge weight is a knob operators
# actually turn, and the log-ratio is explicitly non-load-bearing in the paper.
kal = np.array([0.3, 0.4, 0.5, 0.6, 0.75, 0.9])
krec = [0.000, 0.000, 0.008, 0.025, 0.183, 0.467]
kauc = [0.660, 0.802, 0.892, 0.947, 0.988, 0.999]
axB.axvspan(0.30, 0.55, color=OK["grey"], alpha=0.13, zorder=0)
axB.text(0.425, 0.99, r"recall $\leq$ 0.02", ha="center", va="top", fontsize=7.2, color=OK["grey"])
axB.plot(kal, krec, "-o", ms=3.4, color=OK["vermillion"], label="Extraction recall")
axB.axhline(0.02, ls=":", lw=0.8, color=OK["vermillion"])
axB.axvline(0.5, ls="--", lw=0.9, color=OK["black"])
axB.text(0.515, 0.66, "a 50/50 merge keeps\n$\\alpha$ = 0.5 of each parent", ha="left", va="center", fontsize=7.2, color=OK["black"])
axB.set_xlabel("retained parent weight $\\alpha$  (base $+\\ \\alpha\\,\\tau_A$)")
axB.set_ylabel("extraction recall", color=OK["vermillion"])
axB.tick_params(axis="y", labelcolor=OK["vermillion"])
axB.set_ylim(-0.03, 1.05); axB.set_xlim(0.28, 0.95)
axB2 = axB.twinx(); axB2.spines["top"].set_visible(False)
axB2.plot(kal, kauc, "-s", ms=3.4, color=OK["blue"], label="Membership AUC")
axB2.axhline(0.5, ls="--", lw=0.7, color=OK["grey"])
axB2.text(0.94, 0.512, "chance", ha="right", fontsize=7.0, color=OK["grey"])
axB2.set_ylabel("membership AUC", color=OK["blue"])
axB2.tick_params(axis="y", labelcolor=OK["blue"])
axB2.set_ylim(0.45, 1.03); axB2.grid(False)
# the two boundary models, placed where the knee predicts them
# the two boundary models are DIFFERENT parents, plotted as distinct markers at the same alpha
axB.scatter([0.5], [0.24], marker="^", s=34, facecolors="none", edgecolors=OK["orange"],
            linewidth=1.1, zorder=6)
axB.annotate("gemma-2-2b over-memorizes:\nsame merge extracts 0.24", xy=(0.515, 0.245),
             xytext=(0.575, 0.52), fontsize=7.0, color=OK["orange"], va="center", ha="left",
             arrowprops=dict(arrowstyle="->", color=OK["orange"], lw=0.7))
# hollow, so the Qwen point at the same alpha stays visible underneath
axB.scatter([0.5], [0.0], marker="v", s=60, facecolors="none", edgecolors="#666666",
            linewidth=1.1, zorder=7)
axB.annotate("pythia-1.4b\nbarely memorizes", xy=(0.5, 0.0), xytext=(0.318, 0.13),
             fontsize=7.0, color="#666666", va="bottom", ha="left",
             arrowprops=dict(arrowstyle="->", color="#666666", lw=0.7, shrinkB=5))
axB.set_title("(B) Extraction dies before membership", fontsize=8.5)
h = [plt.Line2D([0],[0], color=OK["vermillion"], marker="o", ms=3.4, lw=1.2),
     plt.Line2D([0],[0], color=OK["blue"], marker="s", ms=3.4, lw=1.2)]
# legend below the axes, matching panel A, so it never sits on top of the curves
axB.legend(h, ["Extraction recall", "Membership AUC"], loc="upper center",
           bbox_to_anchor=(0.5, -0.26), ncol=2, fontsize=7.2,
           handlelength=1.1, columnspacing=1.2, borderpad=0.3, handletextpad=0.4)
fig.tight_layout()
save(fig, "fig_hero")


# ===== FIG 5 — graded memorization by repetition =====
reps = np.array([1, 4, 32, 256]); rec = [0.0, 0.30, 0.933, 1.0]
# full-width figure, plus a single-column copy (every font >= 7 pt at 3.35 in)
for name, size in [("fig5_recall_by_rep", (FW, 3.0)), ("fig5_recall_by_rep_col", (CW, 2.0))]:
    fig, ax = plt.subplots(figsize=size)
    ax.plot(reps, rec, "-o", color=OK["purple"])
    ax.set_xscale("log", base=2); ax.set_xticks(reps); ax.set_xticklabels([str(r) for r in reps]); ax.minorticks_off()
    ax.set_xlabel("canary repetitions in training"); ax.set_ylabel("extraction recall"); ax.set_ylim(-0.05, 1.08)
    if name.endswith("_col"):
        fig.tight_layout(pad=0.3)
    save(fig, name)


# ===== FIG 6 — the down-weighting knee (twin axis) =====
al = np.array([0.3, 0.4, 0.5, 0.6, 0.75, 0.9])
knee_rec = [0.000, 0.000, 0.008, 0.025, 0.183, 0.467]
knee_auc = [0.660, 0.802, 0.892, 0.947, 0.988, 0.999]
fig, ax = plt.subplots(figsize=(CW, 2.5))
ax.axvspan(0.27, 0.55, color=OK["grey"], alpha=0.12, zorder=0)
ax.text(0.41, 0.86, "false-clear\nwindow", ha="center", va="top", fontsize=6.3, color=OK["grey"])
l1, = ax.plot(al, knee_rec, "-o", color=OK["vermillion"], label="Extraction recall")
ax.axhline(0.02, ls=":", lw=0.8, color=OK["vermillion"])
ax.axvline(0.5, ls="--", lw=0.8, color=OK["black"])
ax.text(0.485, 0.42, "merge alpha=0.5", rotation=90, ha="right", va="center", fontsize=6.2, color=OK["black"])
ax.set_xlabel("down-weight coefficient alpha (base + alpha x task vector A)")
ax.set_ylabel("extraction recall", color=OK["vermillion"]); ax.tick_params(axis="y", labelcolor=OK["vermillion"])
ax.set_ylim(-0.03, 1.05); ax.set_xlim(0.27, 0.93)
ax2 = ax.twinx(); ax2.spines["top"].set_visible(False)
l2, = ax2.plot(al, knee_auc, "-s", color=OK["blue"], label="Membership AUC")
ax2.axhline(0.5, ls="--", lw=0.7, color=OK["grey"]); ax2.text(0.9, 0.515, "chance", ha="right", fontsize=6, color=OK["grey"])
ax2.set_ylabel("membership AUC", color=OK["blue"]); ax2.tick_params(axis="y", labelcolor=OK["blue"])
ax2.set_ylim(0.45, 1.03); ax2.grid(False)
ax.annotate("extraction dies first", xy=(0.6, 0.03), xytext=(0.6, 0.30), fontsize=6.4, color=OK["vermillion"],
            ha="left", arrowprops=dict(arrowstyle="->", color=OK["vermillion"], lw=0.8))
ax.legend([l1, l2], ["Extraction recall", "Membership AUC"], loc="center left", bbox_to_anchor=(0.03, 0.60), fontsize=6.5)
save(fig, "fig6_knee")


# ===== FIG 7 (NEW) — cross-method online-LiRA replicates the load-bearing result =====
meth = ["Linear", "DARE", "Task-\nArith."]
loss_auc = [0.906, 0.904, 0.906]; lira_auc = [0.990, 0.990, 0.990]
loss_tpr = [0.443, 0.447, 0.443]; lira_tpr = [0.885, 0.887, 0.885]
fig, (axa, axb) = plt.subplots(1, 2, figsize=(FW, 2.2), sharex=True)
xx = np.arange(3); w = 0.38
axa.bar(xx - w/2, loss_auc, w, color=OK["grey"], label="raw loss", edgecolor="white", linewidth=0.4)
axa.bar(xx + w/2, lira_auc, w, color=OK["blue"], label="online LiRA", edgecolor="white", linewidth=0.4)
axa.set_ylim(0.5, 1.02); axa.set_yticks([0.5, 0.7, 0.9]); axa.set_ylabel("membership AUC")
axb.bar(xx - w/2, loss_tpr, w, color=OK["grey"], edgecolor="white", linewidth=0.4)
axb.bar(xx + w/2, lira_tpr, w, color=OK["blue"], edgecolor="white", linewidth=0.4)
axb.set_ylim(0, 1.0); axb.set_ylabel("TPR@1%FPR")
for a in (axa, axb):
    a.set_xticks(xx); a.set_xticklabels(meth, fontsize=6.5)
axa.legend(loc="upper center", bbox_to_anchor=(1.25, -0.19), ncol=2, fontsize=6.6)
fig.subplots_adjust(wspace=0.5)
save(fig, "fig7_lira_crossmethod")


# ===== FIG 8 (NEW) — membership survival is scale-invariant; extraction over-memorizes =====
sizes = np.array([0.5, 1.5, 3, 7, 14, 32, 72])
mem_tpr = [0.750, 0.708, 0.617, 0.892, 0.947, 0.933, 0.975]  # dense-merge membership TPR, from scale_*_aggregate.json
mem_lo = [0.75, 0.71, 0.62, 0.89, 0.942, 0.925, 0.975]; mem_hi = [0.75, 0.72, 0.62, 0.91, 0.950, 0.942, 0.975]
ext_res = [0.0, 0.008, 0.0, 0.05, 0.053, 0.064, 0.083]      # dense-merge extraction residual (mean), from scale_*_aggregate.json
# full-width figure, plus a single-column copy (every font >= 7 pt at 3.35 in)
for name, size, fs_tick, fs, leg_y in [("fig8_scale", (FW, 3.3), 6.3, 6.8, -0.22),
                                       ("fig8_scale_col", (CW, 2.5), 7, 7, -0.25)]:
    fig, ax = plt.subplots(figsize=size)
    ax.fill_between(sizes, mem_lo, mem_hi, color=OK["blue"], alpha=0.15, zorder=1)
    ax.plot(sizes, mem_tpr, "-o", color=OK["blue"], label="Membership TPR@1%FPR", zorder=3)
    ax.plot(sizes, ext_res, "-^", color=OK["vermillion"], label="Merge extraction residual", zorder=3)
    ax.axhline(0.02, ls=":", lw=0.8, color=OK["vermillion"])
    ax.set_xscale("log"); ax.set_xticks(sizes); ax.set_xticklabels(["0.5B", "1.5B", "3B", "7B", "14B", "32B", "72B"], fontsize=fs_tick)
    ax.minorticks_off()
    ax.set_xlabel("model size (log scale)"); ax.set_ylabel("rate"); ax.set_ylim(-0.03, 1.02)
    ax.text(0.55, 0.42, "membership: persists across scale", fontsize=fs, color=OK["blue"])
    ax.text(0.55, 0.22, "extraction residual grows with size", fontsize=fs, color=OK["vermillion"], ha="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, leg_y), ncol=2, fontsize=fs, frameon=False)
    if name.endswith("_col"):
        fig.tight_layout(pad=0.3)
    save(fig, name)

print("[fig] all figures rendered (8 total, 6 single-column + fig2 full-width).")
