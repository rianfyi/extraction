"""Test the UNIFYING hypothesis: the (already-generalizing) margin law predicts MEMBERSHIP too,
via a margin-MIA (member mean-margin vs OUT mean-margin), not just extraction.

For each held-out cell: measured margin-MIA-TPR (on ACTUAL merge margins) vs predicted margin-MIA-TPR
(on TRANSPORTED margins from the margin law fit on calibration). If they agree out-of-family, one law
predicts both endpoints. Also cross-checks margin-MIA vs the loss-MIA it would replace.

Usage: python margin_mia_test.py RESULTS_DIR
"""
from __future__ import annotations
import json, sys
import numpy as np
from transport_law import f_curve, fit_law

RD = sys.argv[1]
CALIB = ["qwen25_15b", "pythia_14b"]; HELD = ["gemma2_2b"]
fam = {f: json.load(open(f"{RD}/{f}.json")) for f in CALIB + HELD}
DOMS = fam[CALIB[0]]["domains"]


def by_id(rows): return {r["id"]: r for r in rows if r.get("margins") is not None}
def mm_(r): return float(np.mean(r["margins"])) if r["margins"] else float("nan")   # mean margin
def nll_(r): return r["mean_nll"]


# --- fit margin law (per-token) on calibration, same as primary ---
mcells, lcells = [], []
for f in CALIB:
    F = fam[f]; bb = {d: by_id(F["base_scores"][d]) for d in DOMS}
    pb = {d: {dd: by_id(F["parent_scores"][d][dd]) for dd in DOMS} for d in DOMS}
    for rn, R in F["recipes"].items():
        di = R["domain_idx"]; beta = np.array(R["geometry"]["beta"]); rho = R["geometry"]["rho"]
        for sd in R["domains"]:
            for rid, mr in by_id(R["merge_scores"][sd]).items():
                br = bb[sd].get(rid)
                if not mr["margins"] or br is None: continue
                T = len(mr["margins"]); mk = np.zeros((len(di), T)); lk = np.zeros((len(di), T)); ok = True
                for ii, k in enumerate(di):
                    pr = pb[DOMS[k]][sd].get(rid)
                    if pr is None or len(pr["margins"]) != T: ok = False; break
                    mk[ii] = pr["margins"]; lk[ii] = pr["logps"]
                if not ok: continue
                mcells.append(dict(base=np.array(br["margins"]), parents=mk, beta=beta, rho=rho, actual=np.array(mr["margins"]), w=1.0))
                lcells.append(dict(base=np.array(br["logps"]), parents=lk, beta=beta, rho=rho, actual=np.array(mr["logps"]), w=1.0))
P = fit_law(mcells, lcells)
km, em = P["kappa_m"], P["eta_m"]
print(f"[margin law] kappa_m={km:.3f} eta_m={em:.3f}\n")


def transport_recordmargin(base_by, parent_scores_by, di, beta, rho, ids):
    """Per-record TRANSPORTED mean-margin: mean_t[ base + sum_k a_k (parent_k - base) ]."""
    a = f_curve(np.array(beta), km) * np.exp(-em * rho)  # (K,)
    out = []
    for i in ids:
        br = base_by.get(i)
        if br is None or not br["margins"]: out.append(np.nan); continue
        T = len(br["margins"]); mB = np.array(br["margins"]); pred = mB.copy()
        ok = True
        for pos, k in enumerate(di):
            pr = parent_scores_by[DOMS[k]].get(i)
            if pr is None or len(pr["margins"]) != T: ok = False; break
            pred = pred + a[pos] * (np.array(pr["margins"]) - mB)
        out.append(float(np.mean(pred)) if ok else np.nan)
    return np.array(out)


print(f"{'recipe':16} {'src':6} {'mMIA_meas':9} {'mMIA_pred':9} {'lossMIA':8} {'p_ex':5} {'m_ex':5}")
rows = []
for f in HELD:
    F = fam[f]
    bb = {d: by_id(F["base_scores"][d]) for d in DOMS}
    boc = by_id(F["base_out_cal"])
    pb = {d: {dd: by_id(F["parent_scores"][d][dd]) for dd in DOMS} for d in DOMS}
    poc = {d: by_id(F["parent_scores"][d]["out_cal"]) for d in DOMS}
    for rn, R in F["recipes"].items():
        di = R["domain_idx"]; beta = np.array(R["geometry"]["beta"]); rho = R["geometry"]["rho"]
        moc = by_id(R["merge_scores"]["out_cal"])
        out_ids = [i for i in moc if i in boc]
        # actual + transported OUT mean-margins (for thresholds)
        act_out = np.array([mm_(moc[i]) for i in out_ids])
        prd_out = transport_recordmargin(boc, poc, di, beta, rho, out_ids)
        thr_act = np.nanpercentile(act_out, 99); thr_prd = np.nanpercentile(prd_out, 99)
        for pos, k in enumerate(di):
            sd = DOMS[k]
            mm = by_id(R["merge_scores"][sd]); ids = [i for i in mm if i in bb[sd]]
            if not ids: continue
            act_mem = np.array([mm_(mm[i]) for i in ids])
            prd_mem = transport_recordmargin(bb[sd], pb[sd], di, beta, rho, ids)
            mmia_meas = float(np.nanmean(act_mem > thr_act))
            mmia_pred = float(np.nanmean(prd_mem > thr_prd))
            # loss-MIA measured (the endpoint we're comparing against)
            mnll = np.array([nll_(mm[i]) for i in ids]); onll = np.array([nll_(moc[i]) for i in out_ids])
            loss_meas = float(np.mean(mnll < np.percentile(onll, 1)))
            p_ex = float(np.mean([x["greedy_exact"] for x in F["parent_scores"][sd][sd]]))
            m_ex = float(np.mean([x["greedy_exact"] for x in R["merge_scores"][sd]]))
            rows.append(dict(mmia_meas=mmia_meas, mmia_pred=mmia_pred, loss_meas=loss_meas))
            print(f"{rn:16} {sd:6} {mmia_meas:9.3f} {mmia_pred:9.3f} {loss_meas:8.3f} {p_ex:5.2f} {m_ex:5.2f}")

mm_meas = np.array([r["mmia_meas"] for r in rows]); mm_pred = np.array([r["mmia_pred"] for r in rows])
loss = np.array([r["loss_meas"] for r in rows])
print("\n--- UNIFYING TEST (held-out gemma) ---")
print(f"margin-MIA:  predict measured margin-MIA  -> MAE={np.mean(np.abs(mm_pred-mm_meas)):.3f}  "
      f"dir-acc(>=0.20)={np.mean((mm_pred>=0.20)==(mm_meas>=0.20)):.3f}")
print(f"cross-check: measured margin-MIA vs loss-MIA agreement(>=0.20)={np.mean((mm_meas>=0.20)==(loss>=0.20)):.3f}  "
      f"corr={np.corrcoef(mm_meas, loss)[0,1]:.3f}")
print(f"means: margin-MIA meas={mm_meas.mean():.3f} pred={mm_pred.mean():.3f}  loss-MIA meas={loss.mean():.3f}")
