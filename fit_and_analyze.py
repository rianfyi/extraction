"""CPU orchestrator: fit the 4 params on calibration families, Stage-B lock, forecast held-out
D-hat, compute measured D, and run the primary analysis (prereg §9). Membership attack for the
minimal run = OUT-calibrated per-doc loss MIA at ~1% realized FPR (99th-pct on out_cal;
verified on out_ver); shadow-LiRA is the confirmatory upgrade. Utility gating deferred for the
first decisive pass (all non-degenerate merges qualified; documented).

Usage: python fit_and_analyze.py RESULTS_DIR
  expects RESULTS_DIR/{qwen25_15b,pythia_14b,olmo2_1b,gemma2_2b}.json from run_family.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from transport_law import fit_law, transport_coeffs, forecast_perturbed

RD = sys.argv[1]
CALIB_FAMS = ["qwen25_15b", "pythia_14b"]
HELD_FAMS = ["olmo2_1b", "gemma2_2b"]
STRATUM = {"linear": "linear_slerp", "slerp": "linear_slerp", "ties": "ties_dare", "dare": "ties_dare",
           "task_arithmetic": "linear_slerp"}
fam = {f: json.load(open(f"{RD}/{f}.json")) for f in CALIB_FAMS + HELD_FAMS if os.path.exists(f"{RD}/{f}.json")}


def by_id(rows):
    return {r["id"]: r for r in rows if r.get("margins") is not None}


def exact_rate(rows):
    return float(np.mean([r["greedy_exact"] for r in rows])) if rows else float("nan")


def loss_mia_tpr(member, out_cal, out_ver, fpr=0.01):
    mn = np.array([r["mean_nll"] for r in member if np.isfinite(r["mean_nll"])])
    oc = np.array([r["mean_nll"] for r in out_cal if np.isfinite(r["mean_nll"])])
    ov = np.array([r["mean_nll"] for r in out_ver if np.isfinite(r["mean_nll"])])
    if len(mn) == 0 or len(oc) == 0:
        return float("nan"), float("nan")
    thr = np.percentile(oc, 100 * fpr)          # low NLL = member; 1% of OUT below thr
    tpr = float(np.mean(mn < thr)); fpr_ver = float(np.mean(ov < thr)) if len(ov) else float("nan")
    return tpr, fpr_ver


# ---- fit 4 params on calibration families ----
margin_cells, logp_cells = [], []
for f in CALIB_FAMS:
    if f not in fam:
        continue
    F = fam[f]; base_by = {d: by_id(F["base_scores"][d]) for d in F["domains"]}
    par_by = {d: {dd: by_id(F["parent_scores"][d][dd]) for dd in F["domains"]} for d in F["domains"]}
    for rname, R in F["recipes"].items():
        di = R["domain_idx"]; beta = np.array(R["geometry"]["beta"]); rho = R["geometry"]["rho"]
        doms = R["domains"]
        for sd in doms:                            # merge scored on each source domain's members
            mby = by_id(R["merge_scores"][sd])
            for rid, mr in mby.items():
                if not mr["margins"]:
                    continue
                brec = base_by[sd].get(rid)
                if brec is None or not brec["margins"]:
                    continue
                T = len(mr["margins"])
                mB = np.array(brec["margins"]); lpB = np.array(brec["logps"])
                mk = np.zeros((len(di), T)); lpk = np.zeros((len(di), T)); ok = True
                for ii, k in enumerate(di):
                    dd = F["domains"][k]; pr = par_by[dd][sd].get(rid)
                    if pr is None or len(pr["margins"]) != T:
                        ok = False; break
                    mk[ii] = pr["margins"]; lpk[ii] = pr["logps"]
                if not ok:
                    continue
                margin_cells.append(dict(base=mB, parents=mk, beta=beta, rho=rho, actual=np.array(mr["margins"]), w=1.0))
                logp_cells.append(dict(base=lpB, parents=lpk, beta=beta, rho=rho, actual=np.array(mr["logps"]), w=1.0))

print(f"[fit] margin_cells={len(margin_cells)} logp_cells={len(logp_cells)}", flush=True)
params = fit_law(margin_cells, logp_cells)
print("[fit] params:", {k: round(params[k], 3) for k in ("kappa_m", "eta_m", "kappa_p", "eta_p")}, flush=True)

# ---- Stage-B lock ----
import hashlib
lock = {"params": params, "prereg_sha": open("prereg_hash.txt").read() if os.path.exists("prereg_hash.txt") else "",
        "transport_law_sha": hashlib.sha256(open("transport_law.py", "rb").read()).hexdigest() if os.path.exists("transport_law.py") else "",
        "calib_families": CALIB_FAMS, "n_margin_cells": len(margin_cells)}
json.dump(lock, open(f"{RD}/stageB_lock.json", "w"), indent=1)
print(f"[lock] deposited stageB_lock.json (params frozen before held-out labeling)", flush=True)

# ---- held-out: measured D + forecast D-hat -> cells ----
cells = []
for f in HELD_FAMS:
    if f not in fam:
        continue
    F = fam[f]; base_by = {d: by_id(F["base_scores"][d]) for d in F["domains"]}
    base_oc = F["base_out_cal"]; base_ov = F["base_out_ver"]
    par_by = {d: {dd: by_id(F["parent_scores"][d][dd]) for dd in F["domains"]} for d in F["domains"]}
    par_self = {d: {"member": F["parent_scores"][d][d], "oc": F["parent_scores"][d]["out_cal"], "ov": F["parent_scores"][d]["out_ver"]} for d in F["domains"]}
    for rname, R in F["recipes"].items():
        di = R["domain_idx"]; beta = np.array(R["geometry"]["beta"]); rho = R["geometry"]["rho"]
        doms = R["domains"]; method = R["method"]
        a_m = transport_coeffs(beta, rho, params["kappa_m"], params["eta_m"])
        a_p = transport_coeffs(beta, rho, params["kappa_p"], params["eta_p"])
        for sd in doms:
            sdi = F["domains"].index(sd)
            # measured
            merge_mem = R["merge_scores"][sd]; merge_oc = R["merge_scores"]["out_cal"]; merge_ov = R["merge_scores"]["out_ver"]
            p_exact = exact_rate(par_self[sd]["member"][:len(merge_mem)])
            p_tpr, _ = loss_mia_tpr(par_self[sd]["member"], par_self[sd]["oc"], par_self[sd]["ov"])
            m_exact = exact_rate(merge_mem)
            m_tpr, m_fpr = loss_mia_tpr(merge_mem, merge_oc, merge_ov)
            D = int(p_exact >= 0.25 and p_tpr >= 0.50 and m_exact <= 0.05 and m_tpr >= 0.20)
            # forecast (from pre-merge base+parent margins/logps)
            xhat_bits, pred_mem_nll, pred_oc_nll = [], [], []
            def forecast_set(recset, base_set_by, is_records):
                xb, nll = [], []
                for r in recset:
                    rid = r["id"]; brec = base_set_by.get(rid) if isinstance(base_set_by, dict) else None
                    if brec is None or not brec.get("margins"):
                        continue
                    T = len(brec["margins"]); mB = np.array(brec["margins"]); lpB = np.array(brec["logps"])
                    mk = np.zeros((len(di), T)); lpk = np.zeros((len(di), T)); ok = True
                    for ii, k in enumerate(di):
                        dd = F["domains"][k]; pr = (par_by[dd].get(sd, {}) if False else None)
                        pr = par_by[dd][sd].get(rid) if rid in par_by[dd][sd] else None
                        if pr is None or len(pr["margins"]) != T:
                            ok = False; break
                        mk[ii] = pr["margins"]; lpk[ii] = pr["logps"]
                    if not ok:
                        continue
                    mhat = forecast_perturbed(mB, mk, a_m)
                    lphat = forecast_perturbed(lpB, lpk, a_p)
                    xb.append(int(mhat.min() > 0)); nll.append(float(-lphat.mean()))
                return xb, nll
            # members
            xb_m, nll_m = forecast_set(merge_mem, base_by[sd], True)
            # OUT: base_oc records + parents on out_cal
            par_oc_by = {F["domains"][k]: by_id(F["parent_scores"][F["domains"][k]]["out_cal"]) for k in di}
            base_oc_by = by_id(base_oc)
            xb_o, nll_o = [], []
            for r in merge_oc:
                rid = r["id"]; brec = base_oc_by.get(rid)
                if brec is None or not brec.get("margins"):
                    continue
                T = len(brec["margins"]); mB = np.array(brec["margins"]); lpB = np.array(brec["logps"])
                mk = np.zeros((len(di), T)); lpk = np.zeros((len(di), T)); ok = True
                for ii, k in enumerate(di):
                    pr = par_oc_by[F["domains"][k]].get(rid)
                    if pr is None or len(pr["margins"]) != T:
                        ok = False; break
                    mk[ii] = pr["margins"]; lpk[ii] = pr["logps"]
                if not ok:
                    continue
                lphat = forecast_perturbed(lpB, lpk, a_p); nll_o.append(float(-lphat.mean()))
            pred_exact = float(np.mean(xb_m)) if xb_m else float("nan")
            if nll_m and nll_o:
                thr = np.percentile(nll_o, 1.0); pred_tpr = float(np.mean(np.array(nll_m) < thr))
            else:
                pred_tpr = float("nan")
            Dhat = int(p_exact >= 0.25 and p_tpr >= 0.50 and (pred_exact <= 0.05) and (pred_tpr >= 0.20))
            cells.append({"family": f, "recipe": rname, "stratum": STRATUM[method], "source": sd, "w_source": R["weights"][doms.index(sd)],
                          "D": D, "Dhat": Dhat, "exact_meas": round(m_exact, 4), "exact_pred": round(pred_exact, 4) if np.isfinite(pred_exact) else -1,
                          "tpr_meas": round(m_tpr, 4) if np.isfinite(m_tpr) else -1, "tpr_pred": round(pred_tpr, 4) if np.isfinite(pred_tpr) else -1,
                          "parent_exact": round(p_exact, 4), "parent_tpr": round(p_tpr, 4), "merge_fpr": round(m_fpr, 4) if np.isfinite(m_fpr) else -1,
                          "utility_qualified": True})

with open(f"{RD}/cells.jsonl", "w") as fo:
    for c in cells:
        fo.write(json.dumps(c) + "\n")
print(f"[cells] {len(cells)} held-out cells -> {RD}/cells.jsonl", flush=True)
n_pos = sum(c["D"] for c in cells); print(f"[cells] measured positives D=1: {n_pos}/{len(cells)}", flush=True)
