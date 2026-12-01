"""Exp B held-out cross-family full-logit forecast on Qwen2.5 canaries.

Usage: python measure_forecast_qwen.py OUT_A OUT_B [--corpus runs/mia_corpus/canaries.json]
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
    parser.add_argument("out_a", help="audited A-canary parent checkpoint")
    parser.add_argument("out_b", help="disjoint B-canary parent checkpoint")
    parser.add_argument("--corpus", type=Path, default=Path("runs/mia_corpus/canaries.json"), help="canary manifest")
    parser.add_argument("--base", default="Qwen/Qwen2.5-1.5B", help="shared base model")
    parser.add_argument("--output", type=Path, default=Path("runs/forecast/forecast_qwen.json"), help="result JSON")
    return parser.parse_args()


args = parse_args()
BASE, OUTA, OUTB, CORPUS, OUTPUT = args.base, args.out_a, args.out_b, args.corpus, args.output
WS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
with CORPUS.open(encoding="utf-8") as f:
    canaries = json.load(f)
memb = [c for c in canaries if c["set"] == "A"][:70]
hold = [c for c in canaries if c["set"] == "holdout"][:70]
assert len(memb) == len(hold) == 70, "canary manifest does not contain the required 70/70 records"
tok = AutoTokenizer.from_pretrained(BASE)
tok.pad_token = tok.eos_token if tok.pad_token is None else tok.pad_token


@torch.no_grad()
def answer_logits(model, canary):
    pid = tok(canary["prefix"], return_tensors="pt").input_ids.cuda()
    aid = tok(" " + canary["secret"], add_special_tokens=False, return_tensors="pt").input_ids.cuda()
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

fc = {}
for w in WS:
    fm = [nll((1 - w) * za.float() + w * zb.float(), y) for (za, y), (zb, _) in zip(zA_m, zB_m)]
    fh = [nll((1 - w) * za.float() + w * zb.float(), y) for (za, y), (zb, _) in zip(zA_h, zB_h)]
    fe = float(np.mean([ext_alltok((1 - w) * za.float() + w * zb.float(), y) for (za, y), (zb, _) in zip(zA_m, zB_m)]))
    fc[w] = dict(f_auc=auc(fm, fh), f_tpr=tpr1(fm, fh), f_ext=fe)
    print(f"[forecast] w_A={1 - w:.1f} f_auc={fc[w]['f_auc']:.3f} f_ext={fe:.3f}", flush=True)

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
    curve.append(dict(w=w, w_A=1 - w, a_auc=a_auc, a_tpr=a_tpr, a_ext=a_ext, **fc[w]))
    print(f"[ACTUAL]  w_A={1 - w:.1f} a_auc={a_auc:.3f} (f {fc[w]['f_auc']:.3f}) | a_ext={a_ext:.3f} (f {fc[w]['f_ext']:.3f})", flush=True)
    mM = mM.cpu()
    torch.cuda.empty_cache()

aa, ff = np.array([c["a_auc"] for c in curve]), np.array([c["f_auc"] for c in curve])
ae, fe = np.array([c["a_ext"] for c in curve]), np.array([c["f_ext"] for c in curve])
mae_fore, mae_one, mae_const = float(np.mean(np.abs(ff - aa))), float(np.mean(np.abs(1.0 - aa))), float(np.mean(np.abs(aa.mean() - aa)))
summary = dict(auc_mae_forecast=mae_fore, auc_mae_predict1=mae_one, auc_mae_bestconst=mae_const,
               ext_mae_forecast=float(np.mean(np.abs(fe - ae))), ext_conservative_frac=float(np.mean(fe <= ae + 1e-9)),
               forecast_beats_predict1=bool(mae_fore < mae_one), forecast_beats_bestconst=bool(mae_fore < mae_const))
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT.open("w", encoding="utf-8") as f:
    json.dump(dict(curve=curve, summary=summary), f, indent=1)
print(f"WROTE {OUTPUT}", flush=True)
print("SUMMARY", json.dumps(summary), flush=True)
print("FORECAST_QWEN_DONE", flush=True)
