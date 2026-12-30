"""Two-panel merge-coefficient theory figure (margins-primary; overlays deployed-metric + utility if present).
LEFT  (a) audit signals vs merge weight w_A: verbatim greedy extraction (min-statistic) collapses while
          membership MIA AUC (mean-statistic) stays flat -- the asymmetric-fragility gap (shaded). Optional
          overlays from the deployed 9-pt phase diagram: leading-token exact-match + partner utility.
RIGHT (b) margin-transport THEORY vs measurement: predicted extraction survival from measured per-token flip
          points w*_t = m^A/(m^A - m^B) (a MIN-order statistic) tracks the measured greedy curve and is a
          CONSERVATIVE bound (pred <= measured, the signed-residual prediction); margin-interpolation corr
          annotated; inset = distribution of per-record flip points W*=min_t w*_t. numpy + matplotlib only."""
import json, os, matplotlib as mpl
mpl.rcParams["pdf.fonttype"] = 42; mpl.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
_D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "headline_trace_data")


OUT = Path(__file__).parent
OK = {"blue": "#0072B2", "vermillion": "#D55E00", "green": "#009E73", "grey": "#8a8a8a", "black": "#222222"}
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 9, "legend.fontsize": 6.8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.2,
    "grid.linewidth": 0.5, "grid.color": OK["grey"], "figure.dpi": 220, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "legend.frameon": False})

MARG = os.environ.get("MARGINS_JSON", os.path.join(_D, "tofu_margins_result.json"))
PHASE = os.environ.get("TOFU_PHASE_JSON", os.path.join(_D, "tofu_phase_result.json"))
marg = json.load(open(MARG))
cur = sorted(marg["curve"], key=lambda c: c["w_A"])
wa = np.array([c["w_A"] for c in cur])
act = np.array([c["act_ext"] for c in cur]); pred = np.array([c["pred_ext"] for c in cur])
auc = np.array([c["mia_auc"] for c in cur]); rbar = float(np.mean([c["interp_r"] for c in cur]))

fig, (axL, axR) = plt.subplots(1, 2, figsize=(6.9, 3.15))

# ---------- (a) audit signals + asymmetric gap ----------
axL.fill_between(wa, act, auc, where=(auc > act), color=OK["blue"], alpha=0.07)
axL.plot(wa, auc, "-o", color=OK["blue"], lw=1.6, ms=3.5, label="membership (MIA AUC, mean)")
axL.plot(wa, act, "-s", color=OK["vermillion"], lw=1.6, ms=3.5, label="verbatim (greedy exact, min)")
# optional overlays from the deployed phase diagram
if os.path.exists(PHASE):
    ph = json.load(open(PHASE))
    pp = sorted([(1.0 if d["tag"] == "parentA" else 1.0 - float(d["tag"].replace("merge_B", "")),
                  d["a_exact"], d["b_exact_util"]) for d in ph])
    pwa = np.array([p[0] for p in pp]); pex = np.array([p[1] for p in pp]); put = np.array([p[2] for p in pp])
    axL.plot(pwa, pex, ":D", color=OK["vermillion"], lw=1.1, ms=2.6, alpha=0.75,
             label="verbatim (deployed lead-token)")
    axL.plot(pwa, put, "-^", color=OK["green"], lw=1.1, ms=3, alpha=0.8, label="utility (partner extraction)")
axL.axhline(0.5, ls=":", lw=0.8, color=OK["grey"])
axL.annotate("asymmetric\nfragility gap", xy=(0.42, 0.30), fontsize=6.6, ha="center", color=OK["black"])
axL.set_xlabel("audited-specialist weight $w_A$  (dilution $\\rightarrow$)")
axL.set_ylabel("audit signal"); axL.set_xlim(1.02, 0.05); axL.set_ylim(-0.02, 1.08)
axL.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, handlelength=1.4, fontsize=6.6, frameon=False)
axL.set_title("(a) audit signals vs merge weight", fontsize=8.5)

# ---------- (b) theory vs measurement ----------
axR.plot(wa, pred, "--", color=OK["black"], lw=1.5, label="predicted survival from $\\min_t w^*_t$")
axR.plot(wa, act, "s", color=OK["vermillion"], ms=4.2, label="measured greedy extraction")
axR.plot(wa, auc, "-o", color=OK["blue"], lw=1.2, ms=3, alpha=0.85, label="measured membership (MIA)")
axR.set_xlabel("audited-specialist weight $w_A$  (dilution $\\rightarrow$)")
axR.set_ylabel("extraction survival / AUC"); axR.set_xlim(1.02, 0.05); axR.set_ylim(-0.02, 1.08)
axR.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=1, handlelength=1.4, fontsize=6.6, frameon=False)
axR.set_title("(b) margin-transport theory", fontsize=8.5)
axR.text(0.04, 0.84, f"margin-interp.\n$r={rbar:.2f}$", transform=axR.transAxes,
         ha="left", va="top", fontsize=6.8, color=OK["black"])
hist = marg["flip_points"]["hist"]; centers = np.linspace(0.05, 0.95, len(hist))
axi = axR.inset_axes([0.52, 0.22, 0.42, 0.27])
axi.bar(centers, hist, width=0.09, color=OK["vermillion"], alpha=0.55, edgecolor="none")
axi.set_title("$W^*=\\min_t w^*_t$", fontsize=6, pad=2); axi.tick_params(labelsize=5.5)
axi.set_xlim(0, 1); axi.set_yticks([])
axi.set_xlabel("$W^*$", fontsize=6, labelpad=1); axi.set_ylabel("records", fontsize=6, labelpad=1)

fig.tight_layout(w_pad=1.5)
for e in ("pdf", "png"):
    fig.savefig(OUT / f"fig_merge_theory.{e}")
print(f"wrote fig_merge_theory | interp_r={rbar:.3f} | phase_overlay={os.path.exists(PHASE)}")
