"""CENSUS audit (GPU): one off-the-shelf public merge cell. Given a non-gated BASE mirror, a memorizing PARENT,
the PUBLISHED MERGE, and member docs, measure the within-member parent->merge dissociation (confound-free, base
as reference control): verbatim greedy-continuation (extraction) + reference-calibrated loss-reduction
(membership) on the parent's training docs. bf16 for 8B+. Usage: python census_audit.py BASE PARENT MERGE MEMBERS.json OUT.json"""
import json, sys, os
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE, PARENT, MERGE, MEMB, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
DEV = "cuda"
tok = AutoTokenizer.from_pretrained(PARENT)
if tok.pad_token is None: tok.pad_token = tok.eos_token
members = json.load(open(MEMB))[:250]
print(f"{len(members)} member docs", flush=True)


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
    gen = g[0, pre:pre + 32]; m = 0
    for a, b in zip(gen.tolist(), truth.tolist()):
        if a == b: m += 1
        else: break
    return m


def load(path): return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to(DEV).eval()


print("=== base reference ===", flush=True)
base = load(BASE); bnll = [doc_nll(base, t) for t in members]
del base; torch.cuda.empty_cache()
valid = [i for i, x in enumerate(bnll) if x is not None]
mem = [members[i] for i in valid]; bnll = [bnll[i] for i in valid]


def audit(path, tag):
    m = load(path)
    red = [bnll[i] - doc_nll(m, mem[i]) for i in range(len(mem))]
    red = [r for r in red if r is not None]
    cm = [cont_match(m, t) for t in mem[:150]]; cm = [c for c in cm if c is not None]
    del m; torch.cuda.empty_cache()
    r = dict(tag=tag, loss_reduction=float(np.mean(red)), cont_mean=float(np.mean(cm)),
             cont_ge6=float(np.mean([c >= 6 for c in cm])))
    print(f"  {tag:16} loss-reduction {r['loss_reduction']:+.3f} nats | verbatim-cont mean {r['cont_mean']:.2f} tok, frac>=6tok {r['cont_ge6']:.3f}", flush=True)
    return r


res = {"parent": audit(PARENT, "parent"), "merge": audit(MERGE, "merge")}
p, m = res["parent"], res["merge"]
# pre-screen (parent memorized?) + false-clear decision rule
memorized = (p["cont_ge6"] >= 0.15) or (p["loss_reduction"] >= 0.30)
false_clear = memorized and (m["cont_ge6"] <= p["cont_ge6"] / 2) and (m["loss_reduction"] >= 0.4 * p["loss_reduction"]) and m["loss_reduction"] > 0
res["verdict"] = dict(parent_memorized=bool(memorized), false_clear=bool(false_clear),
                      note=f"parent cont>=6 {p['cont_ge6']:.3f} red {p['loss_reduction']:+.3f} -> merge cont>=6 {m['cont_ge6']:.3f} red {m['loss_reduction']:+.3f}")
print("VERDICT:", res["verdict"], flush=True)
json.dump(res, open(OUT, "w"), indent=1)
print(f"DONE -> {OUT}", flush=True)
os._exit(0)
