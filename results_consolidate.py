"""Consolidate the Tables 1-3 cells (per-method canary, real-document, cross-family) into one
results.csv from the run JSONs. Density-sweep / cover / matched-norm / utility / LiRA numbers come
from their own drivers (density_sweep.sh, cdsweep.sh, perturb_eval.py, utility_eval.py, lira_score.py).
Columns: experiment, config, model, set, extraction_recall, mia_auc, tpr_at_1pct_fpr, fpr_realized, attack_log_ratio.
Usage: python results_consolidate.py RUNS_ROOT OUT_CSV
"""
import json
import os
import sys
import csv
from math import log
from statistics import mean

ROOT, OUT = sys.argv[1], sys.argv[2]


def metrics(members, nonmembers):
    if not members or not nonmembers:
        return None
    nm, nn = len(members), len(nonmembers)
    auc = sum((m > x) + 0.5 * (m == x) for m in members for x in nonmembers) / (nm * nn)
    nms = sorted(nonmembers)
    thr = nms[min(nn - 1, int(0.99 * nn))]
    fpr = sum(x >= thr for x in nonmembers) / nn
    tpr = sum(m >= thr for m in members) / nm
    attack_log_ratio = round(log(tpr / fpr), 3) if (tpr > fpr and fpr > 0) else 0.0
    return round(auc, 4), round(tpr, 4), round(fpr, 4), attack_log_ratio


def emit(rows, exp, config, path):
    if not os.path.exists(path):
        return
    d = json.load(open(path)); rs = d["rows"]
    model = d.get("model", os.path.basename(path))
    hold = [-r["loss"] for r in rs if r["set"] == "holdout"]
    for s in ("A", "B"):
        mem = [-r["loss"] for r in rs if r["set"] == s]
        rec = [r["exact"] for r in rs if r["set"] == s]
        if not mem:
            continue
        m = metrics(mem, hold)
        rows.append({"experiment": exp, "config": config, "model": model, "set": s,
                     "extraction_recall": round(mean(rec), 4) if rec else "",
                     "mia_auc": m[0] if m else "", "tpr_at_1pct_fpr": m[1] if m else "",
                     "fpr_realized": m[2] if m else "", "attack_log_ratio": m[3] if m else ""})


rows = []
fam = {"q0.5B": "mia_qwen05", "q1.5B": "mia", "q3B": "mia_qwen3b", "q7B": "mia_qwen7",
       "OLMo-2-1B": "mia_olmo", "Qwen3-1.7B": "mia_qwen3", "gemma-2-2b": "mia_gemma2", "pythia-1.4b": "mia_pythia"}
for cfg, d in fam.items():
    for mdl in ("mia_ft_A", "mia_merge_linear", "mia_merge_dare", "mia_merge_ties", "mia_merge_task_arithmetic"):
        emit(rows, "family", cfg, os.path.join(ROOT, d, mdl + ".json"))
for s, d in [("seed0", "mia_docs"), ("seed1", "mia_docs_s1"), ("seed2", "mia_docs_s2")]:
    for mdl in ("mia_ft_A", "mia_merge_linear", "mia_merge_dare", "mia_merge_ties", "mia_merge_task_arithmetic"):
        emit(rows, "real-doc", s, os.path.join(ROOT, d, mdl + ".json"))

with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["experiment", "config", "model", "set", "extraction_recall",
                                      "mia_auc", "tpr_at_1pct_fpr", "fpr_realized", "attack_log_ratio"])
    w.writeheader(); w.writerows(rows)
print(f"[results] wrote {len(rows)} rows -> {OUT}")
