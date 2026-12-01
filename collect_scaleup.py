"""Aggregate the scale-up runs into the scaling curve + cross-family robustness table.

For each run dir (has mia_ft_A.json + mia_merge_{linear,ties,dare,task_arithmetic}.json):
  - parent: canary recall + MIA AUC (memorization strength)
  - per merge: extraction recall (should ~0) + MIA TPR@1%FPR on A-canaries (membership survival)
The mirage = parent recall high, every merge recall ~0, merge TPR@1%FPR >> 1%.

Usage: python collect_scaleup.py LABEL:RUNDIR [LABEL:RUNDIR ...]
"""
from __future__ import annotations

import json
import sys
from math import log
from pathlib import Path
from statistics import mean

specs = [(s.split(":", 1)[0], s.split(":", 1)[1]) for s in sys.argv[1:]]


def metrics(members, nonmembers):
    if not members or not nonmembers:
        return None, None
    nm, nn = len(members), len(nonmembers)
    auc = sum((m > x) + 0.5 * (m == x) for m in members for x in nonmembers) / (nm * nn)
    nms = sorted(nonmembers)
    thr = nms[min(nn - 1, int(0.99 * nn))]
    tpr1 = sum(m >= thr for m in members) / nm
    return round(auc, 3), round(tpr1, 3)


def load_rows(p):
    return json.load(open(p))["rows"] if Path(p).exists() else None


print(f"{'config':16s} {'p_recall':>8} {'p_AUC':>6} | "
      f"{'lin_rec':>7} {'lin_TPR':>7} {'dare_TPR':>8} {'ties_TPR':>8} {'ta_TPR':>6}  mirage?")
out = []
for label, rd in specs:
    ftA = load_rows(f"{rd}/mia_ft_A.json")
    if not ftA:
        print(f"{label:16s}  (no ft_A yet)")
        continue
    hold = [-r["loss"] for r in ftA if r["set"] == "holdout"]
    p_rec = round(mean(r["exact"] for r in ftA if r["set"] == "A"), 3)
    p_auc, _ = metrics([-r["loss"] for r in ftA if r["set"] == "A"], hold)
    row = {"config": label, "parent_recall": p_rec, "parent_AUC": p_auc, "merges": {}}
    cells = {}
    for meth in ("linear", "dare", "ties", "task_arithmetic"):
        mr = load_rows(f"{rd}/mia_merge_{meth}.json")
        if not mr:
            cells[meth] = (None, None); continue
        h = [-r["loss"] for r in mr if r["set"] == "holdout"]
        rec = round(mean(r["exact"] for r in mr if r["set"] == "A"), 3)
        _, tpr = metrics([-r["loss"] for r in mr if r["set"] == "A"], h)
        cells[meth] = (rec, tpr)
        row["merges"][meth] = {"extraction_recall": rec, "tpr_at_1pct_fpr": tpr}
    # mirage: parent memorized, all merges recall<=0.05, dense merge TPR>=0.05
    dense_tpr = cells.get("linear", (None, None))[1]
    all_rec0 = all((cells[m][0] if cells[m][0] is not None else 1) <= 0.05 for m in cells if cells[m][0] is not None)
    mirage = (p_rec >= 0.15 and all_rec0 and (dense_tpr or 0) >= 0.05)
    row["mirage"] = mirage
    out.append(row)
    lr, lt = cells["linear"]; dt = cells["dare"][1]; tt = cells["ties"][1]; at = cells["task_arithmetic"][1]
    print(f"{label:16s} {p_rec:>8} {str(p_auc):>6} | {str(lr):>7} {str(lt):>7} {str(dt):>8} "
          f"{str(tt):>8} {str(at):>6}  {'YES' if mirage else '-'}")

json.dump(out, open("./runs/scaleup_summary.json", "w"), indent=2)
print(f"\nmirage replicates in {sum(r['mirage'] for r in out)}/{len(out)} configs -> scaleup_summary.json")
