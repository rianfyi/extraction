"""Route 1: recompute the paper's headline numbers from the shipped compact data.

CPU-only (stdlib + numpy), no model weights, no network. Every number below
is recomputed in this process from a file under headline_trace_data/ (or the
forecast panel release) and compared against the camera-ready paper constant.

Usage: python3 route1_verify.py   (from the repo root)
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
H = ROOT / "headline_trace_data"

fails = []


def check(name, got, want, tol=0.0, fmt="{:.4f}"):
    if isinstance(got, float) and isinstance(want, float):
        ok = abs(got - want) <= tol
    else:
        ok = got == want
    tag = "MATCH " if ok else "DIFF  "
    print(f"[{tag}] {name}: recomputed {fmt.format(got) if isinstance(got, float) else got} "
          f"| paper {fmt.format(want) if isinstance(want, float) else want}")
    if not ok:
        fails.append(name)


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.corrcoef(x, y)[0, 1])


print("== 1. same-record discordance (discordance_cells.json) ==")
cells = json.load(open(H / "discordance_cells.json"))["cells"]
fams = sorted({c["family"] for c in cells})
per_fam = {f: np.mean([c["discordant"] for c in cells if c["family"] == f]) for f in fams}
macro = float(np.mean(list(per_fam.values())))
n = np.array([c["n_parent_extractable"] for c in cells])
pooled = float(sum(c["discordant"] * c["n_parent_extractable"] for c in cells) / n.sum())
fpr = float(np.mean([c["realized_fpr"] for c in cells]))
loo = {f: float(np.mean([v for g, v in per_fam.items() if g != f])) for f in per_fam}
print(f"      cells={len(cells)} families={len(fams)} n_parent_extractable={int(n.sum())}")
check("discordance macro", round(macro, 4), 0.3249, tol=5e-4)
check("discordance pooled", round(pooled, 4), 0.3341, tol=5e-4)
check("pooled n", int(n.sum()), 11921)
check("realized FPR", round(fpr, 4), 0.0106, tol=5e-4)
check("LOBO min", round(min(loo.values()), 4), 0.297, tol=2e-3)
check("LOBO max", round(max(loo.values()), 4), 0.353, tol=2e-3)

print("== 2. mechanism (mechanism_trace_20260724.json: recompute r + CI + proxy) ==")
mech = json.load(open(H / "mechanism_trace_20260724.json"))
mcells = mech["mechanism"]["cells"]
flip = [c["flip_fraction"] for c in mcells]
msurv = [c["membership_survival"] for c in mcells]
esurv = [c["extraction_survival"] for c in mcells]
check("mechanism cells", len(mcells), 171)
check("flip/membership r", round(pearson(flip, msurv), 4), -0.9229, tol=1e-3)
check("flip/extraction r", round(pearson(flip, esurv), 4), -0.4976, tol=1e-3)
# family-clustered bootstrap CI: same algorithm as recompute_mechanism_trace.py
by_fam = {f: [c for c in mcells if c["family"] == f] for f in sorted({c["family"] for c in mcells})}
rng = np.random.RandomState(0)
corrs = []
for _ in range(20_000):
    rows = [c for f in rng.choice(list(by_fam), size=len(by_fam), replace=True) for c in by_fam[f]]
    v = pearson([c["flip_fraction"] for c in rows], [c["membership_survival"] for c in rows])
    if np.isfinite(v):
        corrs.append(v)
lo, hi = np.percentile(corrs, [2.5, 97.5])
check("cluster CI low", round(float(lo), 4), -0.9459, tol=2e-3)
check("cluster CI high", round(float(hi), 4), -0.8928, tol=2e-3)
tot = mech["teacher_forced_vs_greedy"]["confusion"]
agree = (tot["tp"] + tot["tn"]) / sum(tot.values())
check("proxy agreement", round(agree, 4), 0.9737, tol=1e-3)
check("proxy N", sum(tot.values()), 4608)
print(f"      proxy confusion TP/FP/FN/TN = {tot['tp']}/{tot['fp']}/{tot['fn']}/{tot['tn']}")

print("== 3. mean-preserving null (mean_preserving_null.json) ==")
null = json.load(open(H / "mean_preserving_null.json"))["summary"]
dead = null["dead_extraction"]
delta = dead["auc"]["margin_q0"] - dead["null_auc"]["margin_q0"]
check("null dead cells", null["n_dead_extraction"], 157)
check("weakest-token margin AUC", round(dead["auc"]["margin_q0"], 4), 0.7447, tol=1e-3)
check("null delta AUC", round(delta, 4), 0.097, tol=1e-3)
print("      (carried, needs per-cell data absent from compact release: null CI [+0.048,+0.143], "
      "win rate 84.7% of 157 -- verified against the original run)")

print("== 4. canary table (core_audit_rows.csv) ==")
rows = {(r["experiment"], r["config"], r["model"], r["set"]): r
        for r in csv.DictReader(open(H / "core_audit_rows.csv"))}
for model, recall, auc, tpr in [("ft_A", 0.5583, 0.9992, 0.9917),
                                ("merge_linear", 0.0083, 0.9303, 0.7083)]:
    r = rows[("family", "q1.5B", model, "A")]
    check(f"canary {model} recall", float(r["extraction_recall"]), recall, tol=1e-4)
    check(f"canary {model} AUC", float(r["mia_auc"]), auc, tol=1e-4)
    check(f"canary {model} TPR", float(r["tpr_at_1pct_fpr"]), tpr, tol=1e-4)

print("== 5. compact aggregate spot-checks ==")
expo = json.load(open(H / "audit_spectrum.json"))["records"][0]
check("exposure parent TPR", expo["parent"]["exposure_tpr"], 0.9833, tol=1e-4)
check("exposure merge TPR", expo["merge"]["exposure_tpr"], 0.6917, tol=1e-4)
unl = [c for c in json.load(open(H / "unlearning_qwen25_15b_aggregate.json"))["checkpoints"] if c["steps"] == 8][0]
check("unlearn step8 AUC", round(unl["auc"], 4), 0.9008, tol=1e-3)
check("unlearn step8 TPR", round(unl["tpr_at_nominal_1pct_fpr"], 4), 0.6417, tol=1e-3)
comp = json.load(open(H / "compression_quantization_pruning_aggregate.json"))
q4 = [r for r in comp["per_channel_quantization"] if r["bits"] == 4][0]
p95 = [r for r in comp["task_vector_pruning"] if r["sparsity"] == 0.95][0]
check("INT4 extraction", q4["extraction_recall"], 0.0)
check("INT4 AUC", round(q4["auc"], 4), 0.8389, tol=1e-3)
check("prune95 extraction", p95["extraction_recall"], 0.0)
check("prune95 AUC", round(p95["auc"], 4), 0.8444, tol=1e-3)

print()
print("ROUTE1_VERIFY: %s (%d mismatches)" % ("PASS" if not fails else "FAIL", len(fails)))
sys.exit(1 if fails else 0)
