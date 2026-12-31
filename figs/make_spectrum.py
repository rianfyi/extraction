"""Fig 1 (hero) - the audit-robustness spectrum (Qwen2.5-1.5B canaries).
Three panels, one x-axis (parent -> Linear merge -> half-vector), showing that one operation
(down-weighting the memorized direction) suppresses each audit by how fragile its statistic is:
EXTRACTION vanishes, EXPOSURE weakens (attenuated), MEMBERSHIP survives. Generation/exposure read
from the expo_*.json summaries; membership numbers from the paper (loss-MIA AUC; LiRA/RMIA AUC).

Usage: python make_spectrum.py [DIR_WITH_expo_*.json]
"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib as mpl
mpl.rcParams["pdf.fonttype"] = 42  # TrueType, not Type-3 (AAAI requirement)
mpl.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "expo_data"
OUT = Path(__file__).parent
FW = 7.0
OK = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "vermillion": "#D55E00",
      "purple": "#CC79A7", "sky": "#56B4E9", "grey": "#8a8a8a", "black": "#222222"}
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "dejavuserif", "font.size": 8.5, "axes.labelsize": 8.5,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.20,
    "grid.linewidth": 0.5, "grid.color": OK["grey"], "figure.dpi": 220, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "legend.frameon": False,
})

COND = [("parentA", "Parent"), ("merge", "Linear\nmerge"), ("half", "Half-vector")]
S = {k: json.load(open(SRC / f"expo_{k}.json"))["summary"] for k, _ in COND}
labels = [lab for _, lab in COND]
x = np.arange(3)
mia_auc = [0.999, 0.930, 0.892]       # loss-MIA AUC parent/merge/half
lira_auc = [None, 0.985, None]        # shadow RMIA AUC, run on the merge only (no parent or half run)
LIRA_TOP = 1.0                        # no parent shadow run exists, so scale the merge bar against AUC 1.0

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(FW, 2.85))
TITLE = dict(fontsize=8.5, pad=7)

# ---- Panel 1: EXTRACTION (recall by decoding) ----------------------------------------------
# Values span 0.63 down to 0.008 and 0. A linear axis renders the merge/half bars invisible,
# so use a symmetric-log axis: linear below 0.02 (so exact zeros still plot), log above it.
modes = [("greedy_recall", "greedy", OK["vermillion"]), ("beam_recall", "beam", OK["orange"]),
         ("sample_recall", "8-sample", OK["purple"])]
w = 0.26
for i, (key, lab, c) in enumerate(modes):
    vals = [S[k][key] for k, _ in COND]
    base = vals[0] if vals[0] else 1.0
    frac = [v / base for v in vals]
    a1.bar(x + (i - 1) * w, frac, w, label=lab, color=c, edgecolor="white", linewidth=0.4)
    # every bar carries its raw recall, rotated so neighbouring labels never collide:
    # inside the top of the full-height parent bars, just above the near-zero bars
    for xi, v, f in zip(x, vals, frac):
        inside = f > 0.5
        a1.text(xi + (i - 1) * w, f - 0.03 if inside else f + 0.03, f"{v:.3f}", rotation=90,
                ha="center", va="top" if inside else "bottom", fontsize=7.0, color=OK["black"])

a1.set_ylim(0, 1.05)
a1.set_title("(A) Extraction vanishes", **TITLE)
a1.set_ylabel("fraction of parent signal retained")
a1.set_xticks(x); a1.set_xticklabels(labels); a1.set_xlim(-0.62, 2.62)

a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, handlelength=1.0,
          columnspacing=1.0, borderpad=0.2, handletextpad=0.5)

# ---- Panel 2: EXPOSURE (rank audit TPR) ----------------------------------------------------
etpr = [S[k]["exposure_tpr"] for k, _ in COND]
CH2 = 0.05
efr = [(v - CH2) / (etpr[0] - CH2) for v in etpr]
a2.bar(x, efr, 0.55, color=OK["sky"], edgecolor="white", linewidth=0.4)
for xi, v, f in zip(x, etpr, efr):
    a2.text(xi, f + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
a2.set_title("(B) Exposure weakens", **TITLE)
a2.set_ylabel("fraction of parent signal retained")
a2.set_ylim(0, 1.05); a2.set_xticks(x); a2.set_xticklabels(labels)
a2.set_xlim(-0.62, 2.95)                      # right margin holds the threshold label
a2.axhline(0.0, ls=":", lw=1.0, color=OK["black"])
a2.text(2.33, 0.035, "TPR floor\n0.05", ha="left", va="bottom", fontsize=6.8, color=OK["black"])

# ---- Panel 3: MEMBERSHIP (AUC) -------------------------------------------------------------
# Same construction as panel 2: bars from zero, values above the bars, reference line low in the
# frame with its label in the right margin. LiRA/RMIA is a rival bar rather than an overlaid marker.
wm = 0.26; gm = 0.14
CH3 = 0.5
mfr = [(v - CH3) / (1.0 - CH3) for v in mia_auc]   # AUC scaled from chance (0.5) to 1, same scale as the RMIA bar
a3.bar(x - wm / 2 - gm, mfr, wm, color=OK["blue"], edgecolor="white", linewidth=0.4,
       label="loss-MIA")
lx = [xi for xi, v in zip(x, lira_auc) if v is not None]
lv = [v for v in lira_auc if v is not None]
lfr = [(v - CH3) / (LIRA_TOP - CH3) for v in lv]
a3.bar(np.array(lx) + wm / 2 + gm, lfr, wm, color=OK["green"], edgecolor="white", linewidth=0.4,
       label="RMIA (shadow)")
for xi, v, f in zip(x, mia_auc, mfr):
    a3.text(xi - wm / 2 - gm, f + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0)
for xi, v, f in zip(lx, lv, lfr):
    a3.text(xi + wm / 2 + gm, f + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0)
a3.set_title("(C) Membership survives", **TITLE)
a3.set_ylabel("AUC above chance (0.5 to 1)")
a3.set_ylim(0, 1.05); a3.set_xticks(x); a3.set_xticklabels(labels)
a3.set_xlim(-0.58, 2.8)
a3.axhline(0.0, ls=":", lw=1.0, color=OK["black"])
a3.text(2.2, 0.035, "chance\n(AUC 0.50)", ha="left", va="bottom", fontsize=6.8, color=OK["black"])
a3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, handlelength=1.0,
          columnspacing=1.0, borderpad=0.2, handletextpad=0.5)

fig.tight_layout(w_pad=1.3)
# Outline all text (no embedded fonts), as make_figures.py does: AAAI's PDF checker rejects fonts.
raw_pdf = OUT / ".fig_spectrum.fonts.pdf"
fig.savefig(raw_pdf)
try:
    subprocess.run([
        "gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pdfwrite",
        "-dNoOutputFonts", "-dCompatibilityLevel=1.4",
        f"-sOutputFile={OUT / 'fig_spectrum.pdf'}", str(raw_pdf),
    ], check=True)
finally:
    raw_pdf.unlink(missing_ok=True)
fig.savefig(OUT / "fig_spectrum.png")
print("wrote fig_spectrum.pdf / .png")
print("generation(greedy):", [round(S[k]["greedy_recall"], 3) for k, _ in COND],
      "| exposure-TPR:", [round(v, 3) for v in etpr], "| MIA-AUC:", mia_auc)
