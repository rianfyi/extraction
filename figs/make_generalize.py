"""fig_generalize.pdf: the min-vs-mean audit-robustness gap GENERALIZES beyond merging.
Applying per-tensor N-bit QUANTIZATION or task-vector magnitude PRUNING to a memorized parent
reproduces extraction(min)-dies-before-membership(mean). Reads ../headline_trace_data/generalize_compression_curves.json."""
import json
import matplotlib as mpl
mpl.use("Agg")
mpl.rcParams["pdf.fonttype"] = 42          # avoid Type-3 fonts (AAAI desk-reject blocker)
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})   # same serif + matching math as make_theory_fig.py
import matplotlib.pyplot as plt

import os
_D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "headline_trace_data")

d = json.load(open(os.environ.get("GENERALIZE_JSON", os.path.join(_D, "generalize_compression_curves.json"))))   # run-2: per-channel quant (graceful) + task-vec pruning
OK = "#0072B2"      # membership (mean) - blue
VER = "#D55E00"     # extraction (min) - vermillion
par = d["parent"]

fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.45))

# ---- (A) quantization: x = bit-width (descending = more aggressive) ----
q = d["quantize"]
xb = [r["bits"] for r in q]
ax = axes[0]
ax.plot(xb, [r["extraction"] for r in q], "o-", color=VER, lw=2, label="extraction (min-stat)")
ax.plot(xb, [r["auc"] for r in q], "s-", color=OK, lw=2, label="membership AUC (mean-stat)")
ax.axhline(par["extraction"], ls=":", color=VER, alpha=.6)
ax.axhline(par["auc"], ls=":", color=OK, alpha=.6)
ax.invert_xaxis()   # left->right = more aggressive quantization
# shade the regime where quantization DESTROYS the model (secret-PPL explodes) -- degradation, not mechanism
dead = [r["bits"] for r in q if r["ppl"] > 1e3]
if dead:
    ax.axvspan(max(dead) + 0.5, min(xb) - 0.5, color="gray", alpha=.13, zorder=0)
    ax.text((max(dead) + min(xb)) / 2, 0.80, "model\ndestroyed\n(PPL$\\gg 10^3$)", fontsize=7.5, ha="center", va="center", color="0.35")
ax.set_xlabel("quantization bit-width (fewer bits $\\rightarrow$)")
ax.set_ylabel("audit signal")
ax.set_title("(A) Per-channel quantization", fontsize=10)
ax.set_ylim(-.03, 1.12); ax.set_xticks(xb)
ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False)
ax.grid(alpha=.25)

# ---- (B) pruning: x = task-vector sparsity ----
p = d["prune"]
xs = [r["sparsity"] for r in p]
ax = axes[1]
ax.plot(xs, [r["extraction"] for r in p], "o-", color=VER, lw=2, label="extraction (min-stat)")
ax.plot(xs, [r["auc"] for r in p], "s-", color=OK, lw=2, label="membership AUC (mean-stat)")
ax.axhline(par["extraction"], ls=":", color=VER, alpha=.6)
ax.axhline(par["auc"], ls=":", color=OK, alpha=.6)
ax.set_xlabel("task-vector magnitude sparsity")
ax.set_title("(B) Post-hoc magnitude pruning", fontsize=10)
ax.set_ylim(-.03, 1.12)
ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False)
ax.grid(alpha=.25)

plt.tight_layout()
plt.savefig("fig_generalize.pdf", bbox_inches="tight")
print("wrote fig_generalize.pdf")
print("parent:", par["extraction"], par["auc"])
print("quant:", [(r["bits"], round(r["extraction"], 3), round(r["auc"], 3)) for r in q])
print("prune:", [(r["sparsity"], round(r["extraction"], 3), round(r["auc"], 3)) for r in p])
