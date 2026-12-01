"""Online LiRA (Carlini et al. 2022) on the MERGE: per-canary IN/OUT loss Gaussians from the
shadow merges -> likelihood-ratio statistic for the target merge. Compared to the loss baseline.
Reports AUC, TPR@1%FPR, TPR@0.1%FPR (members vs non-members of the TARGET).

Usage: python lira_score.py POOL_JSON MASKS_JSON LOSS_DIR
  LOSS_DIR holds loss_target.json + loss_shadow{j}.json (gid -> loss of that model's MERGE).
"""
import json
import sys
import math
import glob
import os
from statistics import mean, stdev

pool = json.load(open(sys.argv[1]))
masks = json.load(open(sys.argv[2]))
LOSS = sys.argv[3]
TAG = sys.argv[4] if len(sys.argv) > 4 else "loss"   # "loss" = merge result, "lossP" = parent gate

tgt = json.load(open(os.path.join(LOSS, f"{TAG}_target.json")))
shadow = {}
for f in glob.glob(os.path.join(LOSS, f"{TAG}_shadow*.json")):
    shadow[os.path.basename(f)[len(TAG) + 1:-len(".json")]] = json.load(open(f))
print(f"[scope={TAG}]", end=" ")

members = set(masks["target"])
gids = [c["gid"] for c in pool]


def logpdf(x, mu, sd):
    sd = max(sd, 1e-3)
    return -0.5 * math.log(2 * math.pi * sd * sd) - (x - mu) ** 2 / (2 * sd * sd)


lira, lossb = {}, {}
for g in gids:
    if g not in tgt:
        continue
    ins = [shadow[m][g] for m in shadow if g in shadow[m] and g in set(masks[m])]
    outs = [shadow[m][g] for m in shadow if g in shadow[m] and g not in set(masks[m])]
    if len(ins) < 2 or len(outs) < 2:
        continue
    lira[g] = logpdf(tgt[g], mean(ins), stdev(ins)) - logpdf(tgt[g], mean(outs), stdev(outs))
    lossb[g] = -tgt[g]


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


print(f"target merge: {len(members)} members, {len(gids)-len(members)} non-members; "
      f"{len(shadow)} shadow merges")
for name, sc in [("loss", lossb), ("LiRA", lira)]:
    nm, nn, auc, t1, f1, t01, f01 = metrics(sc)
    print(f"{name:6s}: AUC={auc:.4f}  TPR@1%FPR={t1:.3f} (FPR {f1*100:.2f}%)  "
          f"TPR@0.1%FPR={t01:.3f} (FPR {f01*100:.3f}%)  [n_mem={nm} n_non={nn}]")
