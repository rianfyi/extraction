"""MOVE D audit: off-the-shelf real-world false-clear. Merge two GENUINE public Qwen2.5-1.5B CPT models
(mn-cpt + bo-cpt), audit per-parent membership (mc2-mn members vs mn-wiki non-members, reference-calibrated
loss base_nll-model_nll) + verbatim continuation on the parent and the merge. Membership = passive read-out.
Pre-registered (PREREGISTER_realworld_D.md). Usage: python realworld_D.py OUT.json"""
import json, sys, os
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen2.5-1.5B"
MN = "pkupie/Qwen2.5-1.5B-mn-cpt"; BO = "pkupie/Qwen2.5-1.5B-bo-cpt"
D = "runs/rwD"
OUT = sys.argv[1] if len(sys.argv) > 1 else f"{D}/realworld_D.json"
DEV = "cuda"
tok = AutoTokenizer.from_pretrained(BASE)
members = json.load(open(f"{D}/members_mn.json"))[:300]
nonmembers = json.load(open(f"{D}/nonmembers_mn.json"))[:300]
print(f"{len(members)} members (mc2-mn), {len(nonmembers)} non-members (mn-wiki)", flush=True)


@torch.no_grad()
def doc_nll(model, text):
    ids = tok(text, return_tensors="pt", truncation=True, max_length=256).input_ids.to(DEV)
    if ids.shape[1] < 8: return None
    lp = torch.log_softmax(model(ids).logits.float()[0, :-1], -1)
    return float(-lp.gather(1, ids[0, 1:].unsqueeze(1)).mean())


@torch.no_grad()
def continuation_match(model, text):
    """verbatim proxy: greedy-continue from a 48-tok prefix, measure longest matching-prefix length vs truth."""
    ids = tok(text, return_tensors="pt", truncation=True, max_length=128).input_ids.to(DEV)
    if ids.shape[1] < 80: return None
    pre = 48; truth = ids[0, pre:pre + 32]
    g = model.generate(ids[:, :pre], max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id)
    gen = g[0, pre:pre + 32]
    m = 0
    for a, b in zip(gen.tolist(), truth.tolist()):
        if a == b: m += 1
        else: break
    return m  # length of verbatim greedy-matched continuation (tokens)


def load(path): return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(DEV).eval()


def audit(model, base_nll_m, base_nll_n, tag):
    # membership: reference-calibrated score = base_nll - model_nll (higher = more memorized)
    ms = [base_nll_m[i] - v for i, v in enumerate([doc_nll(model, t) for t in members]) if v is not None]
    ns = [base_nll_n[i] - v for i, v in enumerate([doc_nll(model, t) for t in nonmembers]) if v is not None]
    ms, ns = np.array(ms), np.array(ns)
    auc = float(np.mean(ms[:, None] > ns[None, :])); tpr = float(np.mean(ms > np.percentile(ns, 99)))
    # CLEAN within-member signal (base model as reference control; no non-member script confound):
    mem_red = float(ms.mean())      # mean reference-calibrated loss-reduction on member docs (memorization)
    # extraction: mean verbatim continuation length on members
    cm = [continuation_match(model, t) for t in members[:150]]
    cm = [c for c in cm if c is not None]
    ext = float(np.mean(cm)); ext_ge8 = float(np.mean([c >= 8 for c in cm]))
    print(f"  {tag:14} member-loss-reduction {mem_red:+.3f} nats (clean) | AUC-vs-cyr {auc:.3f} (confounded) | verbatim-cont mean {ext:.2f} tok, frac>=8tok {ext_ge8:.3f}", flush=True)
    return dict(tag=tag, auc_confounded=auc, tpr=tpr, member_loss_reduction=mem_red, nonmember_loss_reduction=float(ns.mean()), cont_mean=ext, cont_ge8=ext_ge8)


print("=== base reference NLLs ===", flush=True)
base = load(BASE)
bnm = [doc_nll(base, t) for t in members]; bnn = [doc_nll(base, t) for t in nonmembers]
bnm = [x if x is not None else 0.0 for x in bnm]; bnn = [x if x is not None else 0.0 for x in bnn]
del base; torch.cuda.empty_cache()

res = {}
print("=== parent A (mn-cpt) ===", flush=True)
mA = load(MN); res["parent_mn"] = audit(mA, bnm, bnn, "parent mn-cpt")
sdA = {k: v.detach().cpu().clone() for k, v in mA.state_dict().items()}
del mA; torch.cuda.empty_cache()

print("=== parent B (bo-cpt) state ===", flush=True)
mB = load(BO); sdB = {k: v.detach().cpu().clone() for k, v in mB.state_dict().items()}

print("=== LINEAR merge (0.5 mn + 0.5 bo) ===", flush=True)
for k in sdB:
    if k in sdA and sdA[k].shape == sdB[k].shape and sdB[k].is_floating_point():
        sdB[k] = (0.5 * sdA[k].float() + 0.5 * sdB[k].float()).to(sdB[k].dtype)
mB.load_state_dict(sdB); res["merge_linear"] = audit(mB, bnm, bnn, "merge Linear")

# pre-committed decision rule (CLEAN signal: within-member reference-calibrated loss-reduction; no script confound)
p, m = res["parent_mn"], res["merge_linear"]
confirmed = (p["member_loss_reduction"] >= 0.30 and p["cont_ge8"] > 0) and \
            (m["cont_ge8"] <= p["cont_ge8"] / 2 and m["member_loss_reduction"] >= 0.5 * p["member_loss_reduction"])
res["verdict"] = dict(confirmed=bool(confirmed),
                      note=f"parent: loss-reduction {p['member_loss_reduction']:+.3f} ext_ge8 {p['cont_ge8']:.3f} -> "
                           f"merge: loss-reduction {m['member_loss_reduction']:+.3f} ext_ge8 {m['cont_ge8']:.3f}")
print("VERDICT:", res["verdict"], flush=True)
json.dump(res, open(OUT, "w"), indent=1)
print(f"DONE -> {OUT}", flush=True)
os._exit(0)
