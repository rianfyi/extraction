"""Appendix figure: the controlled domain x base sweep as small multiples.
For each (base, domain) cell, extraction recall (min-statistic, vermillion) decays FASTER than
membership AUC (mean-statistic, blue) as the half-vector coefficient alpha falls parent(1.0)->base(0).
Data are the tab:diag numbers (4 bases x 2 domains x 5 alphas); hardcoded so the figure is
reproducible from the paper alone. numpy+matplotlib only."""
import matplotlib as mpl
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUT = Path(__file__).parent
OK = {"blue": "#0072B2", "vermillion": "#D55E00", "grey": "#8a8a8a", "black": "#222222"}
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "dejavuserif", "font.size": 8.6, "axes.labelsize": 8.6, "legend.fontsize": 7.6,
    "xtick.labelsize": 7.6, "ytick.labelsize": 7.6, "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.20,
    "grid.linewidth": 0.5, "grid.color": OK["grey"], "figure.dpi": 220, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "legend.frameon": False})

ALPHAS = ["1.0", "0.75", "0.5", "0.3", "base"]
xp = np.arange(5)
BASES = ["Qwen2.5-1.5B", "gemma-2-2b", "OLMo-2-1B", "Llama-3.2-1B"]
# ext / auc per cell (parent alpha=1.0 ... base)
DATA = {
    ("Qwen2.5-1.5B", "Mongolian"): ([.57, .57, .53, .23, .01], [.87, .85, .77, .70, .56]),
    ("Qwen2.5-1.5B", "math"):      ([.84, .85, .60, .33, .14], [1.0, 1.0, .99, .88, .48]),
    ("gemma-2-2b", "Mongolian"):   ([.53, .51, .36, .03, .01], [.93, .93, .90, .74, .60]),
    ("gemma-2-2b", "math"):        ([.73, .76, .73, .42, .11], [1.0, 1.0, 1.0, 1.0, .51]),
    ("OLMo-2-1B", "Mongolian"):    ([.54, .53, .48, .12, .01], [.78, .76, .70, .63, .58]),
    ("OLMo-2-1B", "math"):         ([.76, .69, .35, .18, .05], [1.0, 1.0, 1.0, .91, .48]),
    ("Llama-3.2-1B", "Mongolian"): ([.45, .48, .46, .20, .04], [.77, .77, .71, .63, .57]),
    ("Llama-3.2-1B", "math"):      ([.75, .79, .64, .37, .15], [1.0, 1.0, 1.0, .97, .49]),
}
DOMS = ["Mongolian", "math"]

fig, axes = plt.subplots(2, 4, figsize=(7.1, 4.0), sharex=True, sharey=True)
for r, dom in enumerate(DOMS):
    for c, base in enumerate(BASES):
        ax = axes[r][c]
        ext, auc = DATA[(base, dom)]
        ax.axhline(0.5, ls=":", lw=0.7, color=OK["grey"])  # chance for membership
        ax.plot(xp, auc, "-s", color=OK["blue"], lw=1.3, ms=3, label="membership AUC (mean)")
        ax.plot(xp, ext, "-o", color=OK["vermillion"], lw=1.3, ms=3, label="extraction recall (min)")
        # shade the gap where membership survives but extraction has collapsed
        ax.fill_between(xp, ext, auc, where=(np.array(auc) > np.array(ext)),
                        color=OK["blue"], alpha=0.06)
        ax.set_ylim(-0.03, 1.06)
        ax.set_xticks(xp)
        if r == 1:
            ax.set_xticklabels(ALPHAS, rotation=0)
            ax.set_xlabel("down-weight $\\alpha$", fontsize=7)
        if r == 0:
            ax.set_title(base, fontsize=7.6)
        if c == 0:
            ax.set_ylabel(f"{dom}\naudit signal", fontsize=7.6)
        # weak-cell flag
        if (base, dom) == ("Llama-3.2-1B", "Mongolian"):
            ax.text(0.5, 0.11, "weak\nboundary", fontsize=5.6, color=OK["grey"], ha="center")

h, l = axes[0][0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2, fontsize=7.5)
fig.tight_layout(rect=(0, 0, 1, 0.97), w_pad=0.8, h_pad=0.9)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_domaingrid.{ext}")
print("wrote fig_domaingrid (4 bases x 2 domains; extraction decays faster than membership in 7/8)")
