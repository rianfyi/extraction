"""Paired actual-minus-null test, family-clustered.

Comparing two marginal CIs by overlap is the wrong test: actual and null are PAIRED within cell
(same records, same pools), so the paired difference has far less variance. This computes the
family-clustered bootstrap CI of the per-cell difference (actual - null).

This addresses SPEC §8 (does the mean-preserving null reproduce the measured curves?). It is NOT a
substitute for the §4.1 P1 gate, which failed on its own terms and stays failed.
"""
import json
import sys

import numpy as np

D = json.load(open(sys.argv[1]))
DETS = ("margin_q0", "nll_weakest", "nll_mink20", "nll_mean")
DEAD = 0.02
N_BOOT = 2000

by_base = {}   # keyed by base model (the JSON calls this field "family");
                # the paper reports base-clustered CIs over these 9 groups
for fam in D["families"]:
    cells = [c for c in fam["cells"] if c.get("null") and c["greedy_rate"] <= DEAD]
    if cells:
        by_base[fam["family"]] = cells
fams = sorted(by_base)
print("families: %s" % fams)
print("dead-extraction cells with a null: %d" % sum(len(v) for v in by_base.values()))

for stat in ("auc", "tpr"):
    print("\n=== paired (actual - null), %s ===" % stat.upper())
    print("%-14s %9s %9s %-22s %s" % ("detector", "mean_diff", "median", "95% CI (family-clust)",
                                      "excludes 0"))
    for d in DETS:
        obs = [c["actual"][d][stat] - c["null"][d][stat] for v in by_base.values() for c in v]
        rng = np.random.default_rng(20260726)
        draws = []
        for _ in range(N_BOOT):
            pool = []
            for fi in rng.integers(0, len(fams), len(fams)):
                cs = by_base[fams[fi]]
                pool.extend(cs[i]["actual"][d][stat] - cs[i]["null"][d][stat]
                            for i in rng.integers(0, len(cs), len(cs)))
            draws.append(np.mean(pool))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        print("%-14s %9.4f %9.4f [%7.4f, %7.4f] %s"
              % (d, float(np.mean(obs)), float(np.median(obs)), lo, hi,
                 "YES" if (lo > 0 or hi < 0) else "no"))

# sanity: the null must preserve kappa=1 exactly, per record and hence per cell
worst = max(abs(c["actual"]["nll_mean"]["auc"] - c["null"]["nll_mean"]["auc"])
            for v in by_base.values() for c in v)
print("\nnull correctness check: max |actual-null| at kappa=1 over all cells = %.2e" % worst)

# how often does each detector beat its own null, per cell?
print("\nper-cell win rate (actual > null):")
for d in DETS:
    w = [c["actual"][d]["auc"] > c["null"][d]["auc"] for v in by_base.values() for c in v]
    print("  %-14s %.3f  (n=%d)" % (d, float(np.mean(w)), len(w)))
