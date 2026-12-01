"""Online RMIA (Zarifzadeh et al. 2024) on the MERGE — a SECOND reference-based attack family
alongside LiRA, reusing the EXACT saved LiRA loss data (loss_target.json + loss_shadow*.json), so it
costs no new compute. For each example x: LR(x) = p(x|target)/p_ref(x), with p_ref the mean over ALL
shadow merges (online reference population); RMIA score(x) = Pr_z[ LR(x) > LR(z) ] over the pool
population z (gamma=1, integrated). Reports AUC / TPR@1%FPR / TPR@0.1%FPR against the raw-loss
baseline, mirroring lira_score.py so LiRA and RMIA are directly comparable on the identical target.

Usage: python rmia_score.py POOL_JSON MASKS_JSON LOSS_DIR [TAG=loss]
"""
import json
import sys
import math
import glob
import os

pool = json.load(open(sys.argv[1]))
masks = json.load(open(sys.argv[2]))
LOSS = sys.argv[3]
TAG = sys.argv[4] if len(sys.argv) > 4 else "loss"   # "loss" = merge scope, "lossP" = parent gate

tgt = json.load(open(os.path.join(LOSS, f"{TAG}_target.json")))
shadow = {}
for f in glob.glob(os.path.join(LOSS, f"{TAG}_shadow*.json")):
    shadow[os.path.basename(f)[len(TAG) + 1:-len(".json")]] = json.load(open(f))

members = set(masks["target"])
gids = [c["gid"] for c in pool if c["gid"] in tgt]


def logmeanexp_negloss(losses):
    """log( mean_m exp(-loss_m) ) = log reference prob p_ref(x), numerically stable."""
    a = [-l for l in losses]
    m = max(a)
    return m + math.log(sum(math.exp(v - m) for v in a) / len(a))


logLR = {}
for g in gids:
    slosses = [shadow[m][g] for m in shadow if g in shadow[m]]
    if len(slosses) < 2:
        continue
    logLR[g] = (-tgt[g]) - logmeanexp_negloss(slosses)   # log p(x|target) - log p_ref(x)

keys = list(logLR)
# RMIA score(x) = fraction of the pool population z with LR(x) > LR(z) (gamma=1, threshold-integrated).
rmia = {g: sum((logLR[g] > logLR[h]) + 0.5 * (logLR[g] == logLR[h]) for h in keys) / len(keys) for g in keys}
lossb = {g: -tgt[g] for g in keys}


def metrics(sc):
    mem = [sc[g] for g in sc if g in members]
    non = [sc[g] for g in sc if g not in members]
    nm, nn = len(mem), len(non)
    auc = sum((a > b) + 0.5 * (a == b) for a in mem for b in non) / (nm * nn)
    nons = sorted(non)

    def tpr(fpr):
        thr = nons[min(nn - 1, int((1 - fpr) * nn))]
        return sum(a >= thr for a in mem) / nm, sum(x >= thr for x in non) / nn

    t1, f1 = tpr(0.01); t01, f01 = tpr(0.001)
    return nm, nn, auc, t1, f1, t01, f01


print(f"[rmia scope={TAG}] target: {len(members & set(keys))} members, "
      f"{len(set(keys) - members)} non-members; {len(shadow)} shadow merges")
for name, sc in [("loss", lossb), ("RMIA", rmia)]:
    nm, nn, auc, t1, f1, t01, f01 = metrics(sc)
    print(f"{name:6s}: AUC={auc:.4f}  TPR@1%FPR={t1:.3f} (FPR {f1*100:.2f}%)  "
          f"TPR@0.1%FPR={t01:.3f} (FPR {f01*100:.3f}%)  [n_mem={nm} n_non={nn}]", flush=True)
