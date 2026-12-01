"""Exp B held-out natural-document full-logit forecast with scalar-NLL baseline.

Usage: python measure_forecast_docs.py OUT_A OUT_B [--corpus runs/doc_corpus/canaries.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_a", help="audited A-document parent checkpoint")
    parser.add_argument("out_b", help="disjoint B-document parent checkpoint")
    parser.add_argument("--corpus", type=Path, default=Path("runs/doc_corpus/canaries.json"), help="document manifest")
    parser.add_argument("--base", default="Qwen/Qwen2.5-1.5B", help="shared base model")
    parser.add_argument("--tag", default="docs", help="cell label stored in the result summary")
    parser.add_argument("--output", type=Path, default=Path("runs/forecast/forecast_docs.json"), help="result JSON")
    return parser.parse_args()


args = parse_args()
BASE, OUTA, OUTB, CORPUS, TAG, OUTPUT = args.base, args.out_a, args.out_b, args.corpus, args.tag, args.output
WS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MAXANS = 64  # natural documents are long; retain the reported memory cap
with CORPUS.open(encoding="utf-8") as f:
    documents = json.load(f)
memb = [c for c in documents if c["set"] == "A"][:60]
hold = [c for c in documents if c["set"] == "holdout"][:60]
assert len(memb) == len(hold) == 60, "document manifest does not contain the required 60/60 records"
tok = AutoTokenizer.from_pretrained(BASE)
tok.pad_token = tok.eos_token if tok.pad_token is None else tok.pad_token


@torch.no_grad()
def answer_logits(model, document):
    pid = tok(document["prefix"], return_tensors="pt").input_ids.cuda()
    aid = tok(" " + document["secret"], add_special_tokens=False, return_tensors="pt").input_ids[:, :MAXANS].cuda()
    logits = model(torch.cat([pid, aid], dim=1)).logits[0]
    prefix_tokens, answer_tokens = pid.shape[1], aid.shape[1]
    return logits[prefix_tokens - 1:prefix_tokens - 1 + answer_tokens].half().cpu(), aid[0].cpu()


def nll(z, y):
    z = z.float()
    return float((torch.logsumexp(z, -1) - z.gather(1, y.view(-1, 1)).squeeze(1)).mean())


def ext_alltok(z, y):
    z = z.float().clone()
    correct = z.gather(1, y.view(-1, 1)).squeeze(1)
    z.scatter_(1, y.view(-1, 1), -1e9)
    return float(((correct - z.max(-1).values) > 0).all())


def load(path):
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16, device_map="cuda").eval()


def auc(members, nonmembers):
    return float(np.mean(np.array(members)[:, None] < np.array(nonmembers)[None, :]))


def tpr1(members, nonmembers):
    return float(np.mean(np.array(members) < np.percentile(nonmembers, 1.0)))


mA = load(OUTA)
zA_m, zA_h = [answer_logits(mA, c) for c in memb], [answer_logits(mA, c) for c in hold]
sA = {k: v.detach().cpu().float() for k, v in mA.state_dict().items()}
del mA
torch.cuda.empty_cache()
mB = load(OUTB)
zB_m, zB_h = [answer_logits(mB, c) for c in memb], [answer_logits(mB, c) for c in hold]
sB = {k: v.detach().cpu().float() for k, v in mB.state_dict().items()}
del mB
torch.cuda.empty_cache()

# Naive comparison baseline: linearly interpolate scalar endpoint NLLs, not full logits.
nA_m, nB_m = [nll(z, y) for z, y in zA_m], [nll(z, y) for z, y in zB_m]
nA_h, nB_h = [nll(z, y) for z, y in zA_h], [nll(z, y) for z, y in zB_h]
fc = {}
for w in WS:
    fm = [nll((1 - w) * za.float() + w * zb.float(), y) for (za, y), (zb, _) in zip(zA_m, zB_m)]
    fh = [nll((1 - w) * za.float() + w * zb.float(), y) for (za, y), (zb, _) in zip(zA_h, zB_h)]
    fe = float(np.mean([ext_alltok((1 - w) * za.float() + w * zb.float(), y) for (za, y), (zb, _) in zip(zA_m, zB_m)]))
    fc[w] = dict(f_auc=auc(fm, fh), f_tpr=tpr1(fm, fh), f_ext=fe)
    print(f"[forecast] w_A={1 - w:.1f} f_auc={fc[w]['f_auc']:.3f}", flush=True)

mM = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16)
base_sd = {k: v for k, v in mM.state_dict().items()}
curve = []
for w in WS:
    merged = {k: (((1 - w) * sA[k] + w * sB[k]).half() if (k in sA and k in sB and sA[k].is_floating_point() and sA[k].shape == sB[k].shape) else (sA[k].half() if k in sA else v)) for k, v in base_sd.items()}
    mM.load_state_dict(merged)
    mM = mM.cuda().eval()
    actual_m, actual_h = [answer_logits(mM, c) for c in memb], [answer_logits(mM, c) for c in hold]
    a_mnll, a_hnll = [nll(z, y) for z, y in actual_m], [nll(z, y) for z, y in actual_h]
    a_auc, a_tpr = auc(a_mnll, a_hnll), tpr1(a_mnll, a_hnll)
    a_ext = float(np.mean([ext_alltok(z, y) for z, y in actual_m]))
    scalar_m = [(1 - w) * nA_m[i] + w * nB_m[i] for i in range(len(nA_m))]
    scalar_h = [(1 - w) * nA_h[i] + w * nB_h[i] for i in range(len(nA_h))]
    scalar_auc = auc(scalar_m, scalar_h)
    curve.append(dict(w=w, w_A=1 - w, a_auc=a_auc, a_tpr=a_tpr, a_ext=a_ext, scalar_auc=scalar_auc, **fc[w]))
    print(f"[ACTUAL]  w_A={1 - w:.1f} a_auc={a_auc:.3f} (f {fc[w]['f_auc']:.3f})", flush=True)
    mM = mM.cpu()
    torch.cuda.empty_cache()

aa, ff, sc = np.array([c["a_auc"] for c in curve]), np.array([c["f_auc"] for c in curve]), np.array([c["scalar_auc"] for c in curve])
mae_fore, mae_one, mae_const, mae_scalar = (float(np.mean(np.abs(ff - aa))), float(np.mean(np.abs(1.0 - aa))),
                                             float(np.mean(np.abs(aa.mean() - aa))), float(np.mean(np.abs(sc - aa))))
summary = dict(cell=TAG, auc_mae_forecast=mae_fore, auc_mae_predict1=mae_one, auc_mae_bestconst=mae_const,
               auc_mae_scalarNLL=mae_scalar, forecast_beats_predict1=bool(mae_fore < mae_one),
               forecast_beats_bestconst=bool(mae_fore < mae_const), forecast_beats_scalarNLL=bool(mae_fore < mae_scalar))
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT.open("w", encoding="utf-8") as f:
    json.dump(dict(curve=curve, summary=summary), f, indent=1)
print(f"WROTE {OUTPUT}", flush=True)
print("SUMMARY", json.dumps(summary), flush=True)
print(f"FORECAST_{TAG.upper()}_DONE", flush=True)
