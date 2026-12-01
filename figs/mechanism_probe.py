"""Deep mechanism probe: is the dissociation really 'extraction = conjunction of argmax wins breaks,
membership = aggregate loss survives'? Uses PER-TOKEN margins (target logit - best competitor) and
log-probs for member records under base / parent / merge, on the natural-doc families. numpy-only.

Usage: python mechanism_probe.py RESULTS_DIR [FAMILY]
"""
from __future__ import annotations
import json, sys
import numpy as np

RD = sys.argv[1]
FAM = sys.argv[2] if len(sys.argv) > 2 else "gemma2_2b"
d = json.load(open(f"{RD}/{FAM}.json")); DOMS = d["domains"]


def by_id(rows): return {r["id"]: r for r in rows if r.get("margins")}


base = {dm: by_id(d["base_scores"][dm]) for dm in DOMS}
par = {dm: by_id(d["parent_scores"][dm][dm]) for dm in DOMS}      # parent on its own members
oc_base = by_id(d["base_out_cal"])
oc_par = {dm: by_id(d["parent_scores"][dm]["out_cal"]) for dm in DOMS}

print(f"=== {FAM} : per-token mechanism of the dissociation ===\n")
print(f"{'recipe':15} {'src':6} {'P.ext':6} {'M.ext':6} {'P.mNLL':7} {'M.mNLL':7} {'OUT.mNLL':8} "
      f"{'M.minMg':8} {'M.flips':7} {'surv.mem':8}")

for rn, R in d["recipes"].items():
    di = R["domain_idx"]
    for pos, k in enumerate(di):
        sd = DOMS[k]
        mm = by_id(R["merge_scores"][sd]); moc = by_id(R["merge_scores"]["out_cal"])
        ids = [i for i in mm if i in par[sd] and i in base[sd]]
        if not ids: continue
        # OUT (non-member) merge NLL threshold at 1% FPR
        out_nll = np.array([moc[i]["mean_nll"] for i in moc])
        thr = np.percentile(out_nll, 1.0)
        rows = []
        for i in ids:
            pmg = np.array(par[sd][i]["margins"]); mmg = np.array(mm[i]["margins"])
            p_ext = int(pmg.min() > 0)                         # parent greedy-recovers
            m_ext = int(mmg.min() > 0)                          # merge greedy-recovers
            m_nll = mm[i]["mean_nll"]; p_nll = par[sd][i]["mean_nll"]
            flips = int((mmg <= 0).sum())                      # #tokens that lost the argmax under merge
            surv = int(m_nll < thr)                             # membership still fires (loss-MIA)
            rows.append((p_ext, m_ext, p_nll, m_nll, pmg.min(), mmg.min(), flips, surv))
        rows = np.array(rows, float)
        p_extr = rows[:, 0].mean(); m_extr = rows[:, 1].mean()
        p_mnll = rows[:, 2].mean(); m_mnll = rows[:, 3].mean(); out_mnll = out_nll.mean()
        m_minmg = rows[:, 5].mean(); m_flips = rows[:, 6].mean(); surv_mem = rows[:, 7].mean()
        print(f"{rn:15} {sd:6} {p_extr:6.3f} {m_extr:6.3f} {p_mnll:7.3f} {m_mnll:7.3f} {out_mnll:8.3f} "
              f"{m_minmg:8.3f} {m_flips:7.2f} {surv_mem:8.3f}")

# --- the decisive cross-tab on one strongly-memorized recipe ---
print("\n=== DECISIVE TEST: among members the PARENT extracts (min-margin>0), what happens in the merge? ===")
for rn in list(d["recipes"])[:1] + [r for r in d["recipes"] if "lin_AB" in r][:1]:
    R = d["recipes"][rn]; di = R["domain_idx"]; sd = DOMS[di[0]]
    mm = by_id(R["merge_scores"][sd]); moc = by_id(R["merge_scores"]["out_cal"])
    thr = np.percentile([moc[i]["mean_nll"] for i in moc], 1.0)
    ids = [i for i in mm if i in par[sd] and par[sd][i]["margins"] and np.array(par[sd][i]["margins"]).min() > 0]
    if not ids: continue
    still_ext = sum(np.array(mm[i]["margins"]).min() > 0 for i in ids)
    still_mem = sum(mm[i]["mean_nll"] < thr for i in ids)
    both_lost = sum((np.array(mm[i]["margins"]).min() <= 0) and (mm[i]["mean_nll"] >= thr) for i in ids)
    ext_lost_mem_kept = sum((np.array(mm[i]["margins"]).min() <= 0) and (mm[i]["mean_nll"] < thr) for i in ids)
    print(f"{rn}/{sd}: {len(ids)} parent-extractable members -> merge keeps extraction {still_ext} "
          f"({still_ext/len(ids):.2f}); keeps membership {still_mem} ({still_mem/len(ids):.2f}); "
          f"EXTRACTION-LOST-BUT-MEMBERSHIP-KEPT {ext_lost_mem_kept} ({ext_lost_mem_kept/len(ids):.2f}); both lost {both_lost}")
