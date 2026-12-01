"""Test: is membership survival a clean function of the per-token FLIP-COUNT across all families/
recipes? (flip = frac of a member's tokens whose merge margin <=0). Unifies the spectrum to one
governing variable. numpy-only. Usage: python flip_unify.py RESULTS_DIR [OUT_JSON]"""
import json, os, sys
import numpy as np

RD = sys.argv[1]
FAMS = ["gemma2_2b", "qwen25_3b", "llama32_3b", "llama32_1b", "qwen25_15b", "pythia_14b",
        "qwen3_17b", "qwen25_05b", "pythia_1b"]


def by_id(rows): return {r["id"]: r for r in rows if r.get("margins")}


cells = []
for FAM in FAMS:
    p = f"{RD}/{FAM}.json"
    if not os.path.exists(p): continue
    d = json.load(open(p)); DOMS = d["domains"]
    par = {dm: by_id(d["parent_scores"][dm][dm]) for dm in DOMS}
    for rn, R in d["recipes"].items():
        for pos, k in enumerate(R["domain_idx"]):
            sd = DOMS[k]; mm = by_id(R["merge_scores"][sd]); moc = by_id(R["merge_scores"]["out_cal"])
            ids = [i for i in mm if i in par[sd] and np.array(par[sd][i]["margins"]).min() > 0]
            if len(ids) < 15: continue
            thr = np.percentile([moc[i]["mean_nll"] for i in moc], 1.0)
            flip = np.mean([np.mean(np.array(mm[i]["margins"]) <= 0) for i in ids])
            ext = np.mean([np.array(mm[i]["margins"]).min() > 0 for i in ids])
            mem = np.mean([mm[i]["mean_nll"] < thr for i in ids])
            cells.append((float(flip), float(ext), float(mem), FAM, rn))
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(RD, "flip_unify.json")
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
json.dump(cells, open(OUT, "w"))
c = np.array([(x[0], x[1], x[2]) for x in cells])
print("%d cells across %d families" % (len(cells), len(set(x[3] for x in cells))))
print("%-16s %4s %10s %10s" % ("flip-frac bin", "n", "extraction", "membership"))
for lo, hi in [(0, .05), (.05, .1), (.1, .2), (.2, .35), (.35, .5), (.5, 1.01)]:
    m = (c[:, 0] >= lo) & (c[:, 0] < hi)
    if m.sum():
        print("[%.2f,%.2f) %13d %10.3f %10.3f" % (lo, hi, m.sum(), c[m, 1].mean(), c[m, 2].mean()))
print("\ncorr(flip-frac, membership-survival) = %.3f" % np.corrcoef(c[:, 0], c[:, 2])[0, 1])
print("corr(flip-frac, extraction)          = %.3f" % np.corrcoef(c[:, 0], c[:, 1])[0, 1])
# where each audit crosses 0.5 survival
def cross(y):
    order = np.argsort(c[:, 0])
    fl = c[order, 0]; yy = c[order, y]
    # smoothed: fraction surviving in sliding window
    return fl, yy
print("\nextraction ~dead (survival<0.1) once flip-frac >", round(float(np.percentile(c[c[:,1]<0.1,0],5)),3) if (c[:,1]<0.1).any() else "n/a")
print("membership still alive (survival>0.5) up to flip-frac ~", round(float(np.percentile(c[c[:,2]>0.5,0],95)),3) if (c[:,2]>0.5).any() else "n/a")
