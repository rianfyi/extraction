"""(Q1) LiRA-style reference-calibrated MIA + lower-FPR points, and (Q2) recall-by-repetition,
both from existing mia_*.json (no new training).

Calibrated score = loss(base) - loss(model), per example: the model's excess confidence over
the BASE checkpoint (which trained on no canary) — per-example difficulty calibration, the core
of LiRA / reference-based MIA. Reports AUC, TPR@~1%FPR, and TPR at the STRICTEST resolvable FPR
(threshold = max non-member score, FPR = 1/n; the lowest FPR our non-member count supports).
Also prints recall-by-repetition on set A.

Usage: python lira_recall_analysis.py BASE_JSON LABEL:MODEL_JSON [LABEL:MODEL_JSON ...]
"""
import json, sys
from statistics import mean


def rows(p):
    return json.load(open(p))["rows"]


def gidmap(rs):
    return {r["gid"]: r for r in rs}


BASE = gidmap(rows(sys.argv[1]))
specs = [(s.split(":", 1)[0], s.split(":", 1)[1]) for s in sys.argv[2:]]


def auc_tpr(members, nonmembers):
    nm, nn = len(members), len(nonmembers)
    if not nm or not nn:
        return None
    auc = sum((m > x) + 0.5 * (m == x) for m in members for x in nonmembers) / (nm * nn)
    nms = sorted(nonmembers)
    thr1 = nms[min(nn - 1, int(0.99 * nn))]; fpr1 = sum(x >= thr1 for x in nonmembers) / nn
    t1 = sum(m >= thr1 for m in members) / nm
    thrx = nms[-1]; fprx = sum(x >= thrx for x in nonmembers) / nn; tx = sum(m >= thrx for m in members) / nm
    return auc, t1, fpr1, tx, fprx


print(f"{'model':16s} | {'score':11s} {'AUC':>6} {'TPR@~1%':>8} {'FPR':>6} | {'TPR@strict':>10} {'FPR':>6}")
print("-" * 78)
for label, path in specs:
    M = gidmap(rows(path))
    memL = [-M[g]["loss"] for g in M if M[g]["set"] == "A"]
    holL = [-M[g]["loss"] for g in M if M[g]["set"] == "holdout"]
    memC = [BASE[g]["loss"] - M[g]["loss"] for g in M if M[g]["set"] == "A" and g in BASE]
    holC = [BASE[g]["loss"] - M[g]["loss"] for g in M if M[g]["set"] == "holdout" and g in BASE]
    for name, mem, hol in [("loss", memL, holL), ("LiRA-calib", memC, holC)]:
        a, t1, f1, tx, fx = auc_tpr(mem, hol)
        print(f"{label:16s} | {name:11s} {a:6.3f} {t1:8.3f} {f1*100:5.2f}% | {tx:10.3f} {fx*100:5.2f}%")
    byrep = {}
    for g in M:
        if M[g]["set"] == "A":
            byrep.setdefault(M[g]["repetition"], []).append(M[g]["exact"])
    rr = {k: round(mean(v), 3) for k, v in sorted(byrep.items())}
    print(f"{'':16s} | recall_by_rep(A): {rr}")
    print()
