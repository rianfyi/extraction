"""Exp B figure: parameter-free full-logit transport forecasts merged membership AUC at unseen weights.
Panel (a) shows two natural-document held-out cells plus the Llama-2/TOFU development cell.
Panel (b) shows three held-out cells plus the development cell on the y=x line."""
import json, sys, matplotlib as mpl
mpl.rcParams["pdf.fonttype"] = 42; mpl.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUT = Path(__file__).parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp")
OK = {"blue": "#0072B2", "vermillion": "#D55E00", "green": "#009E73", "purple": "#8856a7", "grey": "#8a8a8a"}
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 8.5, "axes.labelsize": 9, "legend.fontsize": 6.3, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.2, "grid.linewidth": 0.5, "grid.color": OK["grey"], "figure.dpi": 220, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "legend.frameon": False})


def load(path):
    c = sorted(json.load(open(path))["curve"], key=lambda r: r["w_A"])
    return (np.array([r["w_A"] for r in c]), np.array([r["a_auc"] for r in c]), np.array([r["f_auc"] for r in c]))


cells = [  # label, path, color, marker  (mae computed)
    ("Qwen2.5 real documents (natural)", DATA / "forecast_docs.json", OK["blue"], "o"),
    ("Llama-3.2 real documents (new family)", DATA / "forecast_l32docs.json", OK["green"], "s"),
    ("Llama-2/TOFU (development)", DATA / "forecast.json", OK["vermillion"], "^"),
    ("Qwen2.5 canary (random)", DATA / "forecast_qwen.json", OK["purple"], "D"),
]
data = [(lbl, load(p), col, mk) for lbl, p, col, mk in cells]

fig, (axL, axR) = plt.subplots(1, 2, figsize=(6.9, 2.6))
# (a) natural-document curves (first two cells) + TOFU development
axL.axhline(1.0, ls=":", lw=0.8, color=OK["grey"])
for lbl, (wa, a, f), col, mk in data[:3]:
    axL.plot(wa, a, "-", color=col, lw=1.5, marker=mk, ms=3, label=lbl.split(' (')[0])
    axL.plot(wa, f, "--", color=col, lw=1.3, dashes=(3, 2))
axL.set_xlabel("audited-specialist weight $w_A$  (dilution $\\rightarrow$)")
axL.set_ylabel("membership MIA AUC"); axL.set_xlim(1.02, 0.05); axL.set_ylim(0.5, 1.04)
# line style carries forecast vs actual; colour carries the cell
hL, lL = axL.get_legend_handles_labels()
hL += [plt.Line2D([0], [0], color="#444444", lw=1.5), plt.Line2D([0], [0], color="#444444", lw=1.3, ls="--", dashes=(3, 2))]
lL += ["actual", "forecast"]
axL.legend(hL, lL, loc="lower left", handlelength=1.6); axL.set_title("(A) Forecast vs actual", fontsize=8.5)

# (b) forecast-vs-actual scatter, all cells, y=x
axR.plot([0.5, 1.0], [0.5, 1.0], ls=":", lw=0.9, color=OK["grey"])
allmae = []
for lbl, (wa, a, f), col, mk in data:
    axR.scatter(a, f, s=13, color=col, marker=mk, alpha=0.8,
                label=f"{lbl.split(' (')[0]} (MAE {np.mean(np.abs(f-a)):.3f})")
    allmae.append(np.mean(np.abs(f - a)))
axR.set_xlabel("actual merged AUC"); axR.set_ylabel("forecast AUC (endpoint-only)")
axR.set_xlim(0.5, 1.02); axR.set_ylim(0.5, 1.02)
axR.legend(loc="upper left", handlelength=0.8); axR.set_title("(B) Held-out cells and TOFU development on $y{=}x$", fontsize=8.5)
fig.tight_layout(w_pad=1.3)
for e in ("pdf", "png"):
    fig.savefig(OUT / f"fig_forecast.{e}")
print("wrote fig_forecast | cells:", len(data), "| MAEs:", [round(m, 3) for m in allmae])
