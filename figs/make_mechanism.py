"""Mechanism figure: the dissociation is a MIN-vs-MEAN fact over the per-token margin distribution.
(A) per-token target-margin distribution, parent vs merge: down-weighting shifts it down and pushes
the low tail below 0 (extraction threshold). (B) per-record min-margin (extraction statistic) vs
mean-margin (membership statistic): the merge drives MIN below 0 (extraction dies) while MEAN stays
far positive (membership survives). Reads /tmp/mech_fig_data.json (gemma2_2b, lin_AB_60; its producer is not in this release)
and /tmp/flip_unify.json (figs/flip_unify.py over the tl_results run tree, not in this release)."""
import json
import matplotlib as mpl
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

D = json.load(open("/tmp/mech_fig_data.json"))["gemma2_2b"]
U = np.array([(x[0], x[1], x[2]) for x in json.load(open("/tmp/flip_unify.json"))])  # flip, ext, mem
OUT = Path(__file__).parent
OK = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "vermillion": "#D55E00",
      "grey": "#8a8a8a", "black": "#222222"}
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "dejavuserif", "font.size": 8, "axes.labelsize": 8.5, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.20,
    "grid.linewidth": 0.5, "grid.color": OK["grey"], "figure.dpi": 220, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "legend.frameon": False})

pm, me = np.array(D["pm"]), np.array(D["me"])
fig, (aA, aB, aC) = plt.subplots(1, 3, figsize=(7.1, 2.95))

# --- Panel A: per-token margin distribution ---
bins = np.linspace(-16, 26, 60)
aA.hist(pm, bins=bins, density=True, histtype="stepfilled", color=OK["green"], alpha=0.55,
        edgecolor=OK["green"], lw=0.8, label=f"parent")
aA.hist(me, bins=bins, density=True, histtype="stepfilled", color=OK["orange"], alpha=0.55,
        edgecolor=OK["orange"], lw=0.8, label="merge")
aA.axvline(0, color=OK["black"], lw=1.1, ls="--")
aA.annotate("argmax\nthreshold", xy=(-0.4, aA.get_ylim()[1]*0.52),
            xytext=(-17.0, aA.get_ylim()[1]*0.58), fontsize=7.0, color=OK["black"],
            ha="left", va="center",
            arrowprops=dict(arrowstyle="->", lw=0.6, color=OK["black"]))
aA.axvline(pm.mean(), color=OK["green"], lw=0.9, ls=":"); aA.axvline(me.mean(), color=OK["orange"], lw=0.9, ls=":")
aA.annotate(f"merge tail\ncrosses 0\n({np.mean(me<=0)*100:.0f}% flip)", (-2.2, 0.006), (-16.0, 0.041),
            fontsize=6.2, color=OK["vermillion"], arrowprops=dict(arrowstyle="->", lw=0.7, color=OK["vermillion"]))
aA.set_xlabel("per-token target margin")
aA.set_ylabel("density"); aA.set_title("(A) Margins shift down; low tail crosses 0", fontsize=8.5)
aA.legend(loc="upper left", handlelength=1.2, borderpad=0.3, framealpha=0.0)

# --- Panel B: per-record MIN (extraction) vs MEAN (membership) ---
minp, minm = np.array(D["minp"]), np.array(D["minm"])
meanp, meanm = np.array(D["meanp"]), np.array(D["meanm"])
aB.axvspan(-14, 0, color=OK["vermillion"], alpha=0.07)
aB.axvline(0, color=OK["black"], lw=1.1, ls="--")
aB.scatter(minp, meanp, s=10, color=OK["green"], alpha=0.7, edgecolor="none", label="parent")
aB.scatter(minm, meanm, s=10, color=OK["orange"], alpha=0.7, edgecolor="none", label="merge")
aB.set_xlabel("per-record MIN margin")
aB.set_ylabel("per-record MEAN margin")
aB.set_title("(B) The merge kills MIN, keeps MEAN", fontsize=8.5)
aB.text(-13.5, meanm.max()*0.95, "extraction\ndead\n(min $<0$)", fontsize=7.0, color=OK["vermillion"], va="top")
aB.text(1.2, meanp.max()*0.20, "extraction\nlives", fontsize=7.0, color=OK["green"], ha="left")
aB.set_ylim(0, max(meanp.max(), meanm.max())*1.08)
aB.legend(loc="lower right", handlelength=1.2, borderpad=0.3, framealpha=0.0)

# --- Panel C: flip-fraction is the single governing variable (171 cells, 9 families) ---
fl, ex, mem = U[:, 0], U[:, 1], U[:, 2]
# binned means for smooth curves
edges = np.linspace(0, 0.6, 13); ctr = 0.5 * (edges[:-1] + edges[1:])
exb = [ex[(fl >= a) & (fl < b)].mean() if ((fl >= a) & (fl < b)).any() else np.nan for a, b in zip(edges[:-1], edges[1:])]
memb = [mem[(fl >= a) & (fl < b)].mean() if ((fl >= a) & (fl < b)).any() else np.nan for a, b in zip(edges[:-1], edges[1:])]
aC.axvspan(0.12, 0.33, color=OK["grey"], alpha=0.13)
aC.scatter(fl, ex, s=5, color=OK["vermillion"], alpha=0.25, edgecolor="none")
aC.scatter(fl, mem, s=5, color=OK["blue"], alpha=0.25, edgecolor="none")
aC.plot(ctr, exb, "-o", color=OK["vermillion"], lw=1.4, ms=3, label="extraction (min)")
aC.plot(ctr, memb, "-s", color=OK["blue"], lw=1.4, ms=3, label="membership (mean)")
aC.axhline(0.5, ls=":", lw=0.8, color=OK["black"])
aC.set_xlabel("merge flip-fraction")
aC.set_ylabel("audit survival rate")
aC.set_title("(C) One variable orders the spectrum", fontsize=8.5)
aC.annotate("min dead, mean alive", xy=(0.225, 0.30), xytext=(0.40, 0.62),
            ha="left", va="center", fontsize=7.0, color=OK["black"],
            arrowprops=dict(arrowstyle="->", lw=0.6, color=OK["black"]))
aC.set_xlim(0, 0.62); aC.set_ylim(-0.03, 1.10)
aC.legend(loc="upper right", fontsize=7.0, handlelength=1.2, borderpad=0.3, framealpha=0.0)

fig.tight_layout(w_pad=1.6)
for ext in ("pdf", "png"): fig.savefig(OUT / f"fig_mechanism.{ext}")
print("wrote fig_mechanism | parent margin mean %.1f min-of-record %.2f | merge mean %.1f min %.2f | flip%% %.1f"
      % (pm.mean(), minp.mean(), me.mean(), minm.mean(), np.mean(me <= 0)*100))
