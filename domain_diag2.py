"""CONTROLLED domain x base diagnostic, ALPHA-SWEEP version: fine-tune base on member docs, then audit the
down-weighting knee at alpha in {1.0(parent),0.75,0.5,0.3,0.0(base)} -- extraction (greedy recall of members)
+ membership AUC (members vs SAME-DOMAIN non-members). Reveals WHERE each (base,domain) sits on the knee and
whether a dissociation window exists (extraction dies while membership survives), robust to over-memorization.
Usage: python domain_diag2.py BASE MEMBERS.json NONMEMBERS.json OUT.json [EPOCHS] [LR]"""
import json, sys, os
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE, MEMB, NONMEMB, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
EPOCHS = int(sys.argv[5]) if len(sys.argv) > 5 else 4
LR = float(sys.argv[6]) if len(sys.argv) > 6 else 2e-5
DEV = "cuda"
tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None: tok.pad_token = tok.eos_token
members = json.load(open(MEMB)); nonmembers = json.load(open(NONMEMB))
print(f"base={BASE} | {len(members)} mem / {len(nonmembers)} nonmem | epochs={EPOCHS} lr={LR}", flush=True)


@torch.no_grad()
def doc_nll(model, text):
    ids = tok(text, return_tensors="pt", truncation=True, max_length=256).input_ids.to(DEV)
    if ids.shape[1] < 8: return None
    lp = torch.log_softmax(model(ids).logits.float()[0, :-1], -1)
    return float(-lp.gather(1, ids[0, 1:].unsqueeze(1)).mean())


@torch.no_grad()
def cont_match(model, text):
    ids = tok(text, return_tensors="pt", truncation=True, max_length=128).input_ids.to(DEV)
    if ids.shape[1] < 80: return None
    pre = 48; truth = ids[0, pre:pre + 32]
    g = model.generate(ids[:, :pre], max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id)
    m = 0
    for a, b in zip(g[0, pre:pre + 32].tolist(), truth.tolist()):
        if a == b: m += 1
        else: break
    return m


def audit(model, tag):
    model.eval()
    ml = np.array([x for x in (doc_nll(model, t) for t in members) if x is not None])
    nl = np.array([x for x in (doc_nll(model, t) for t in nonmembers) if x is not None])
    auc = float(np.mean(ml[:, None] < nl[None, :]))
    cm = [c for c in (cont_match(model, t) for t in members[:150]) if c is not None]
    ext = float(np.mean([c >= 6 for c in cm]))
    print(f"  {tag:12} extraction {ext:.3f} | membership AUC {auc:.3f}", flush=True)
    return dict(tag=tag, extraction=ext, auc=auc)


model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32).to(DEV)
base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
print("=== fine-tune ===", flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=LR); model.train()
for ep in range(EPOCHS):
    tot = 0.0
    for doc in members:
        ids = tok(doc, return_tensors="pt", truncation=True, max_length=256).input_ids.to(DEV)
        if ids.shape[1] < 8: continue
        out = model(ids, labels=ids); out.loss.backward(); opt.step(); opt.zero_grad(); tot += float(out.loss)
    print(f"  epoch {ep} loss {tot/len(members):.3f}", flush=True)
parent_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

res = {"epochs": EPOCHS, "knee": []}
for a in [1.0, 0.75, 0.5, 0.3, 0.0]:
    sd = {}
    for k in parent_sd:
        if parent_sd[k].is_floating_point() and k in base_sd:
            sd[k] = (base_sd[k].float() + a * (parent_sd[k].float() - base_sd[k].float())).to(parent_sd[k].dtype)
        else:
            sd[k] = parent_sd[k]
    model.load_state_dict({k: v.to(DEV) for k, v in sd.items()})
    res["knee"].append({"alpha": a, **audit(model, f"alpha={a}")})
json.dump(res, open(OUT, "w"), indent=1)
print(f"DONE -> {OUT}", flush=True)
os._exit(0)
