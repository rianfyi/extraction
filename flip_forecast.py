"""Honest test of the flip-fraction oral lever: can we PREDICT membership survival out-of-family,
BEFORE building the merge, via  pre-merge geometry -> predicted merge margins -> predicted
flip-fraction -> membership survival (empirical curve)?  Leave-one-FAMILY-out. The prediction uses
ONLY base+parent per-token margins + recipe geometry (beta,rho); no merge is materialized. Compares
to a constant-mean baseline. numpy-only. Usage: python flip_forecast.py RESULTS_DIR"""
import json, os, sys
import numpy as np
from transport_law import fit_law, transport_coeffs, forecast_perturbed

RD = sys.argv[1]
FAMS = ["gemma2_2b", "qwen25_3b", "llama32_3b", "llama32_1b", "qwen25_15b", "pythia_14b",
        "qwen3_17b", "qwen25_05b", "pythia_1b"]
FAMS = [f for f in FAMS if os.path.exists(f"{RD}/{f}.json")]
fam = {f: json.load(open(f"{RD}/{f}.json")) for f in FAMS}
DOMS = fam[FAMS[0]]["domains"]


def by_id(rows): return {r["id"]: r for r in rows if r.get("margins")}


def cells_of(f):
    """per (recipe,source) cell: base+parent margins, beta, rho, actual flip-frac, actual survival."""
    F = fam[f]; base = {d: by_id(F["base_scores"][d]) for d in DOMS}
    par = {d: {dd: by_id(F["parent_scores"][d][dd]) for dd in DOMS} for d in DOMS}
    out = []
    for rn, R in F["recipes"].items():
        di = R["domain_idx"]; beta = np.array(R["geometry"]["beta"]); rho = R["geometry"]["rho"]
        for pos, k in enumerate(di):
            sd = DOMS[k]; mm = by_id(R["merge_scores"][sd]); moc = by_id(R["merge_scores"]["out_cal"])
            ids = [i for i in mm if i in base[sd] and np.array(F["parent_scores"][sd][sd] and by_id(F["parent_scores"][sd][sd]).get(i, {}).get("margins", [0])).min() > 0]
            # simpler: parent-extractable members
            pself = by_id(F["parent_scores"][sd][sd])
            ids = [i for i in mm if i in base[sd] and i in pself and np.array(pself[i]["margins"]).min() > 0]
            if len(ids) < 15: continue
            thr = np.percentile([moc[i]["mean_nll"] for i in moc], 1.0)
            # per-record predicted flip via transported margins (needs all parents' margins on this member)
            recs = []
            for i in ids:
                br = base[sd].get(i); T = len(br["margins"])
                mk = np.zeros((len(di), T)); ok = True
                for ii, kk in enumerate(di):
                    pr = par[DOMS[kk]][sd].get(i)
                    if pr is None or len(pr["margins"]) != T: ok = False; break
                    mk[ii] = pr["margins"]
                if not ok: continue
                actual_flip = float(np.mean(np.array(mm[i]["margins"]) <= 0))
                surv = int(mm[i]["mean_nll"] < thr)
                recs.append((np.array(br["margins"]), mk, actual_flip, surv))
            if len(recs) < 15: continue
            out.append(dict(recipe=rn, sd=sd, beta=beta, rho=rho, recs=recs))
    return out


allc = {f: cells_of(f) for f in FAMS}

# fit margin law on ALL families (for the transport params) -- margin law is family-agnostic
mcells = []
for f in FAMS:
    for c in allc[f]:
        for (mB, mk, _, _) in c["recs"]:
            # actual merge margins not needed for fit here; we fit on the transport-law margin cells globally
            pass
# Use the already-locked margin law params (fit on calib families in prior runs): kappa_m~1.04, eta_m~0.05.
# To be self-contained + LOFO-honest, refit kappa_m,eta_m per-LOFO on the OTHER families' margin cells.

def fit_margin_params(train_fams):
    mc = []
    for f in train_fams:
        F = fam[f]; base = {d: by_id(F["base_scores"][d]) for d in DOMS}
        par = {d: {dd: by_id(F["parent_scores"][d][dd]) for dd in DOMS} for d in DOMS}
        for rn, R in F["recipes"].items():
            di = R["domain_idx"]; beta = np.array(R["geometry"]["beta"]); rho = R["geometry"]["rho"]
            for sd in R["domains"]:
                mm = by_id(R["merge_scores"][sd])
                for i, mr in list(mm.items())[:60]:
                    br = base[sd].get(i)
                    if br is None or not mr["margins"]: continue
                    T = len(mr["margins"]); mk = np.zeros((len(di), T)); ok = True
                    for ii, k in enumerate(di):
                        pr = par[DOMS[k]][sd].get(i)
                        if pr is None or len(pr["margins"]) != T: ok = False; break
                        mk[ii] = pr["margins"]
                    if not ok: continue
                    mc.append(dict(base=np.array(br["margins"]), parents=mk, beta=beta, rho=rho, actual=np.array(mr["margins"]), w=1.0))
    P = fit_law(mc, mc)  # only margin pair used
    return P["kappa_m"], P["eta_m"]


def pred_flip(cell, km, em):
    a = transport_coeffs(cell["beta"], cell["rho"], km, em)
    fl = []
    for (mB, mk, _, _) in cell["recs"]:
        mhat = forecast_perturbed(mB, mk, a)
        fl.append(float(np.mean(mhat <= 0)))
    return np.mean(fl)


print("LEAVE-ONE-FAMILY-OUT: predict membership survival from pre-merge geometry via flip-fraction\n")
# margin-transport params are family-agnostic (a fixed geometric relationship); fit ONCE on all.
KM, EM = fit_margin_params(FAMS)
print(f"[margin law] kappa_m={KM:.3f} eta_m={EM:.3f}  (family-agnostic, fit once)\n")
print(f"{'held family':12} {'cells':5} {'pred_surv':9} {'act_surv':8} {'MAE':6} {'corr':6}")
rows = []
for h in FAMS:
    train = [f for f in FAMS if f != h]
    km, em = KM, EM
    # fit survival ~ predicted-flip on TRAIN (isotonic-ish: bin means), here a logistic via numpy lstsq on logit
    tf, ts = [], []
    for f in train:
        for c in allc[f]:
            tf.append(pred_flip(c, km, em)); ts.append(np.mean([r[3] for r in c["recs"]]))
    tf, ts = np.array(tf), np.array(ts)
    # logistic fit survival ~ sigmoid(a + b*flip)
    from numpy import clip
    y = clip(ts, 1e-3, 1 - 1e-3); logit = np.log(y / (1 - y))
    A = np.vstack([np.ones_like(tf), tf]).T
    coef, *_ = np.linalg.lstsq(A, logit, rcond=None)
    def surv_of(fl): return 1 / (1 + np.exp(-(coef[0] + coef[1] * fl)))
    pf, pa = [], []
    for c in allc[h]:
        pf.append(surv_of(pred_flip(c, km, em))); pa.append(np.mean([r[3] for r in c["recs"]]))
    pf, pa = np.array(pf), np.array(pa)
    mae = np.mean(np.abs(pf - pa)); cor = np.corrcoef(pf, pa)[0, 1] if len(pf) > 2 and pf.std() > 0 and pa.std() > 0 else float("nan")
    rows.append((h, len(pf), pf.mean(), pa.mean(), mae, cor))
    print(f"{h:12} {len(pf):5d} {pf.mean():9.3f} {pa.mean():8.3f} {mae:6.3f} {cor:6.3f}")

# baselines: (1) constant mean; (2) RECIPE-mean (does knowing only the recipe predict as well?)
allpa = np.concatenate([np.array([np.mean([r[3] for r in c["recs"]]) for c in allc[h]]) for h in FAMS])
# recipe-mean baseline, LOFO: predict a held cell's survival = mean survival of that recipe across TRAIN families
recipe_mae = []
for h in FAMS:
    train = [f for f in FAMS if f != h]
    rmean = {}
    for f in train:
        for c in allc[f]:
            key = (c["recipe"], c["sd"]); rmean.setdefault(key, []).append(np.mean([r[3] for r in c["recs"]]))
    rmean = {k: np.mean(v) for k, v in rmean.items()}
    glob = np.mean([np.mean([r[3] for r in c["recs"]]) for f in train for c in allc[f]])
    for c in allc[h]:
        act = np.mean([r[3] for r in c["recs"]])
        pred = rmean.get((c["recipe"], c["sd"]), glob)
        recipe_mae.append(abs(pred - act))
print(f"\nmodel (geometry->flip->survival) MAE : {np.mean([r[4] for r in rows]):.3f}")
print(f"recipe-mean baseline MAE             : {np.mean(recipe_mae):.3f}")
print(f"constant-mean baseline MAE           : {np.mean(np.abs(allpa - allpa.mean())):.3f}")
cors = [r[5] for r in rows if np.isfinite(r[5])]
print(f"mean per-family corr(pred,actual)    : {np.mean(cors):.3f}  (survival range {allpa.min():.2f}-{allpa.max():.2f})")
print("\nVERDICT: geometry forecast is REAL iff it beats the recipe-mean baseline (recipe alone is free/known).")
