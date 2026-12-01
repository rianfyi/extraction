"""Per-parent MIA AUC + canary recall across base/parents/merges -> the sign-split table.

AUC = P(member score ranks more member-like than a non-member). Members of set S = the
S-canaries; non-members = holdout-canaries. We report loss-AUC and Min-K%-AUC.

Headline: for each MERGE METHOD, does per-parent AUC stay near the parent (UNION preserved)
or collapse toward 0.5 (membership ERASED)? A method-dependent split (e.g. DARE/TIES erase
while Linear preserves) breaks the one-model<->one-dataset assumption = the result.

Usage: python analyze_mia.py OUT_JSON MIA_FILE [MIA_FILE ...]
"""
from __future__ import annotations

import json
import sys
from statistics import mean

OUT = sys.argv[1]
files = sys.argv[2:]


def auc(members, nonmembers):
    """P(member > nonmember). members/nonmembers are 'higher=more member' scores."""
    if not members or not nonmembers:
        return None
    wins = sum((m > nm) + 0.5 * (m == nm) for m in members for nm in nonmembers)
    return round(wins / (len(members) * len(nonmembers)), 4)


def model_stats(rows):
    hold = [r for r in rows if r["set"] == "holdout"]
    out = {}
    for s in ("A", "B"):
        mem = [r for r in rows if r["set"] == s]
        # loss: lower=member -> use -loss; mink: higher=member -> direct
        out[f"AUC_{s}_loss"] = auc([-r["loss"] for r in mem], [-r["loss"] for r in hold])
        out[f"AUC_{s}_mink"] = auc([r["mink"] for r in mem], [r["mink"] for r in hold])
        out[f"recall_{s}_exact"] = round(mean(r["exact"] for r in mem), 3)
        # recall by repetition tier (memorization-vs-exposure curve)
        out[f"recall_{s}_by_rep"] = {str(R): round(mean((r["exact"] for r in mem if r["repetition"] == R), ), 3)
                                     for R in sorted({r["repetition"] for r in mem})}
    return out


models = {}
for f in files:
    d = json.load(open(f))
    models[d["model"]] = model_stats(d["rows"])

# order base/parents first, then merges
order = sorted(models, key=lambda m: (("base" not in m), ("ft_" not in m), m))
print(f"{'model':28s} {'AUC_A_loss':>11} {'AUC_B_loss':>11} {'rec_A':>7} {'rec_B':>7}")
for m in order:
    s = models[m]
    print(f"{m[:28]:28s} {str(s['AUC_A_loss']):>11} {str(s['AUC_B_loss']):>11} "
          f"{str(s['recall_A_exact']):>7} {str(s['recall_B_exact']):>7}")

# sign-split verdict over merges (models tagged 'merge_<method>')
merges = {m: s for m, s in models.items() if m.startswith("merge_")}
verdict = {"erase": [], "union": [], "partial": []}
for m, s in merges.items():
    a, b = s.get("AUC_A_loss") or 0.5, s.get("AUC_B_loss") or 0.5
    if a <= 0.62 and b <= 0.62:
        verdict["erase"].append(m)
    elif a >= 0.70 and b >= 0.70:
        verdict["union"].append(m)
    else:
        verdict["partial"].append(m)
sign_split = bool(verdict["erase"]) and bool(verdict["union"])
print(f"\nmerge buckets: {verdict}")
print(f"METHOD-DEPENDENT SIGN SPLIT (some erase, some union): {sign_split}")

json.dump({"models": models, "merge_buckets": verdict, "sign_split": sign_split}, open(OUT, "w"), indent=2)
print(f"[analyze] DONE -> {OUT}")
