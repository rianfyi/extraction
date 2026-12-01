"""Fig 9 — the exposure demonstration (Qwen2.5-1.5B canaries).
Two panels: (A) exact-match extraction recall under greedy/beam/best-of-8 sampling decoding, and
(B) Secret-Sharer exposure (rank of the true secret vs a fixed decoy pool) with the never-seen null.
Shows: greedy (and stronger) extraction collapses on the merge while a rank/exposure canary audit
still fires. Reads the three expo_*.json summaries produced by exposure_score.py.

Usage: python make_fig9_exposure.py [DIR_WITH_expo_parentA.json_expo_merge.json_expo_half.json]
"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.rcParams["pdf.fonttype"] = 42  # TrueType, not Type-3 (AAAI requirement)
mpl.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "expo_data"
OUT = Path(__file__).parent
CW, FW = 3.35, 7.0
OK = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "vermillion": "#D55E00",
      "purple": "#CC79A7", "sky": "#56B4E9", "grey": "#8a8a8a", "black": "#222222"}
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "dejavuserif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.22,
    "grid.linewidth": 0.5, "grid.color": OK["grey"], "figure.dpi": 220, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "legend.frameon": False,
})

COND = [("parentA", "Parent"), ("merge", "Linear\nmerge"), ("half", r"Half-vec $\alpha{=}0.5$")]
S = {}
for key, _ in COND:
    S[key] = json.load(open(SRC / f"expo_{key}.json"))["summary"]

x = np.arange(len(COND))
fig, (axA, axB) = plt.subplots(1, 2, figsize=(FW, 2.5))

# ---- Panel A: extraction recall by decoding mode ----
w = 0.26
for i, (fld, lab, col) in enumerate([("greedy_recall", "greedy", OK["vermillion"]),
                                     ("beam_recall", "beam (5)", OK["orange"]),
                                     ("sample_recall", "best-of-8", OK["sky"])]):
    vals = [S[k][fld] for k, _ in COND]
    axA.bar(x + (i - 1) * w, vals, w, label=lab, color=col, edgecolor="white", linewidth=0.4)
axA.set_xticks(x); axA.set_xticklabels([l for _, l in COND])
axA.set_ylabel("exact-match extraction recall"); axA.set_ylim(0, 1.0)
axA.legend(ncol=3, loc="upper right"); axA.set_title("(A) verbatim extraction", fontsize=8.5)

# ---- Panel B: Secret-Sharer exposure (member) with the never-seen null ----
memb = [S[k]["mean_exposure_member"] for k, _ in COND]
null = np.mean([S[k]["mean_exposure_holdout"] for k, _ in COND])
tpr = [S[k]["exposure_tpr"] for k, _ in COND]
bars = axB.bar(x, memb, 0.5, color=OK["blue"], edgecolor="white", linewidth=0.4, label="member exposure")
axB.axhline(null, ls="--", lw=1.1, color=OK["grey"], label="never-seen null")
for xi, (m, t) in enumerate(zip(memb, tpr)):
    axB.annotate(f"TPR {t:.2f}", (xi, m), textcoords="offset points", xytext=(0, 2),
                 ha="center", fontsize=6.5, color=OK["black"])
axB.set_xticks(x); axB.set_xticklabels([l for _, l in COND])
axB.set_ylabel("Secret-Sharer exposure (bits)")
axB.legend(loc="upper right"); axB.set_title("(B) rank / exposure audit", fontsize=8.5)

fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig9_exposure.{ext}")
plt.close(fig)
print("[fig] fig9_exposure  member_expo=%s  null=%.3f  greedy=%s  beam=%s  sample=%s" % (
    memb, null, [S[k]["greedy_recall"] for k, _ in COND],
    [S[k]["beam_recall"] for k, _ in COND], [S[k]["sample_recall"] for k, _ in COND]))
