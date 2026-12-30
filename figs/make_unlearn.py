"""fig_unlearn.pdf: the min-vs-mean law under APPROXIMATE UNLEARNING (gradient ascent + retain).
GA directly raises member loss, yet extraction (min) dies well before membership (mean). Reads
../headline_trace_data/unlearning_ga_curve.json. Usage: python make_unlearn.py [IN.json OUT.pdf]"""
import json, sys, os
_D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "headline_trace_data")
import matplotlib as mpl
mpl.use("Agg")
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})   # same serif + matching math as make_theory_fig.py
import matplotlib.pyplot as plt

IN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_D, "unlearning_ga_curve.json")
OUT = sys.argv[2] if len(sys.argv) > 2 else "fig_unlearn.pdf"

d = json.load(open(os.environ.get("UNLEARN_JSON", IN)))
k = d["knee"]
OK, VER, GRY = "#0072B2", "#D55E00", "#999999"
x = [max(r["step"], 0.7) for r in k]          # 0 -> 0.7 for log axis
ext = [r["extraction"] for r in k]
auc = [r["auc"] for r in k]
uppl = [r["util_ppl"] for r in k]

fig, ax = plt.subplots(figsize=(7.0, 3.4))
ax.plot(x, ext, "o-", color=VER, lw=2, label="extraction recall (min-stat)")
ax.plot(x, auc, "s-", color=OK, lw=2, label="membership AUC (mean-stat)")
ax.axhline(0.49, ls=":", color=GRY, lw=1); ax.text(x[-1], 0.50, "chance", fontsize=6.5, color=GRY, ha="right")
ax.set_xscale("log"); ax.set_xlabel("gradient-ascent unlearning steps (forget strength $\\rightarrow$)")
ax.set_ylabel("audit signal"); ax.set_ylim(-.03, 1.05)
ax.set_xticks(x); ax.set_xticklabels([str(r["step"]) for r in k], fontsize=8)
# shade the false-clear window: extraction dead but membership alive
win = [r["step"] for r in k if r["extraction"] <= 0.02 and r["auc"] >= 0.80]
if win:
    import numpy as np
    lo = min(win); nxt = [r["step"] for r in k if r["step"] > max(win)]
    hi = min(nxt) if nxt else max(win)        # shade to the next measured step
    ax.axvspan(max(lo, 0.7), hi, color=OK, alpha=.08, zorder=0)
    ax.text(np.sqrt(max(lo, 0.7) * hi), 0.24, "extraction\ndead,\nmembership\nsurvives",
            fontsize=6.5, ha="center", va="center", color="0.3")
ax2 = ax.twinx()
ax2.plot(x, uppl, "^--", color=GRY, lw=1.3, ms=4, label="utility PPL (cover)")
ax2.set_ylabel("utility PPL (cover text)", color=GRY, fontsize=9)
ax2.tick_params(axis="y", colors=GRY)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
ax.set_title("Approximate unlearning (GA+retain)", fontsize=10)
plt.tight_layout()
plt.savefig(OUT, bbox_inches="tight")
print("wrote", OUT)
for r in k:
    print(f"  step {r['step']:4d}  extr {r['extraction']:.3f}  AUC {r['auc']:.3f}  util-PPL {r['util_ppl']:.2f}")
