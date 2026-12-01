"""Quantify extraction-audit false-clears against a membership diagnostic.

For each model and each parent canary-set S in {A,B}:
  - extraction_recall: mean exact canary recall on S (the EXTRACTION audit's signal; ~0 => "looks private")
  - mia_auc: member(S) vs non-member(holdout) AUC on the loss score
  - attack_log_ratio: max(0, ln(TPR / FPR_realized)) at the ~1%-FPR operating point,
    where FPR_realized is the ACTUAL false-positive rate at the threshold (with 120-250
    non-members the nominal 1% point lands at the 2nd/3rd-highest score, so FPR_realized
    is ~1.2-1.7%, not exactly 1%). Normalizing by FPR_realized (not nominal 0.01) is the
    conservative, honest choice; the un-normalized values were marginally optimistic.
This is a descriptive plug-in attack magnitude, not a confidence-valid DP lower bound.
The max-with-zero convention explicitly maps TPR=0 to zero. The headline false-clear is
defined by extraction_recall ~ 0 while the membership TPR remains high on the same model.

Usage: python dp_audit.py OUT_JSON MIA_FILE [MIA_FILE ...]
"""
from __future__ import annotations

import json
import sys
from math import log
from statistics import mean

OUT = sys.argv[1]
files = sys.argv[2:]


def metrics(members, nonmembers):
    """members/nonmembers: 'higher = more member' scores. Returns AUC, TPR at the
    realized ~1%-FPR operating point, the realized FPR there, TPR@10%FPR, and the clipped
    plug-in attack log-ratio max(0, ln(TPR/FPR_realized))."""
    if not members or not nonmembers:
        return {}
    nm, nn = len(members), len(nonmembers)
    wins = sum((m > x) + 0.5 * (m == x) for m in members for x in nonmembers)
    auc = wins / (nm * nn)
    nm_sorted = sorted(nonmembers)

    def operating_point(fpr_nominal):
        # threshold = (1-fpr) quantile of NON-members; realized FPR >= nominal at small n
        thr = nm_sorted[min(nn - 1, int((1 - fpr_nominal) * nn))]
        fpr_real = sum(x >= thr for x in nonmembers) / nn
        tpr = sum(m >= thr for m in members) / nm
        return tpr, fpr_real

    t1, fpr1 = operating_point(0.01)
    t10, _ = operating_point(0.10)
    attack_log_ratio = round(log(t1 / fpr1), 4) if (t1 > fpr1 and fpr1 > 0) else 0.0
    return {"auc": round(auc, 4), "tpr_at_1pct_fpr": round(t1, 4),
            "fpr_realized_at_1pct": round(fpr1, 4),
            "tpr_at_10pct_fpr": round(t10, 4),
            "attack_log_ratio_at_1pct": attack_log_ratio}


models = {}
for f in files:
    with open(f, encoding="utf-8") as handle:
        d = json.load(handle)
    rows = d["rows"]
    hold = [-r["loss"] for r in rows if r["set"] == "holdout"]
    rec = {}
    for s in ("A", "B"):
        mem = [-r["loss"] for r in rows if r["set"] == s]
        mt = metrics(mem, hold)
        rcl = mean(r["exact"] for r in rows if r["set"] == s) if any(r["set"] == s for r in rows) else None
        rec[s] = {"extraction_recall": round(rcl, 4) if rcl is not None else None, **mt}
    models[d["model"]] = rec


def is_false_clear(r):
    # extraction audit PASSES (recall ~0) but MIA still fires (TPR@1%FPR >> 1%)
    return (r.get("extraction_recall") is not None and r["extraction_recall"] <= 0.02
            and (r.get("tpr_at_1pct_fpr") or 0) >= 0.05)


print(f"{'model':26s} {'set':>3} {'extr_recall':>11} {'mia_auc':>8} "
      f"{'TPR@~1%FPR':>11} {'FPRreal':>7} {'log-ratio':>9}  audit?")
for m, rec in models.items():
    for s in ("A", "B"):
        r = rec[s]
        print(f"{m[:26]:26s} {s:>3} {str(r.get('extraction_recall')):>11} {str(r.get('auc')):>8} "
              f"{str(r.get('tpr_at_1pct_fpr')):>11} {str(r.get('fpr_realized_at_1pct')):>7} "
              f"{str(r.get('attack_log_ratio_at_1pct')):>9}  "
              f"{'<-- FALSE-CLEAR' if is_false_clear(r) else ''}")

false_clears = [m for m, rec in models.items() if m.startswith("merge")
                for s in ("A", "B") if is_false_clear(rec[s])]
with open(OUT, "w", encoding="utf-8") as handle:
    json.dump({"models": models, "false_clear_merges": sorted(set(false_clears))}, handle, indent=2)
print(f"\nfalse-clear (extraction recall<=0.02 but TPR@1%FPR>=0.05) on: {sorted(set(false_clears))}")
print(f"[dp_audit] DONE -> {OUT}")
