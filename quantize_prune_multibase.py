"""GENERALIZATION TEST v2 (#2): min-vs-mean gap under GRACEFUL weight-space compression.
v1 showed per-TENSOR quantization below 8-bit destroys the model (both audits collapse = degradation
confound, not the mechanism). Real int4/int8 uses PER-CHANNEL scales, which degrade gracefully. Here:
 (a) per-CHANNEL symmetric N-bit quantization of the weights, and
 (b) magnitude PRUNING of the task vector (base kept intact) -- both clean down-weighting operations.
Mechanism predicts extraction (min-stat) dies BEFORE membership (mean-stat) across the graceful range.
Usage: python quantize_prune_test2.py OUT.json"""
import json, sys, os
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from secret_span import secret_start

# Scoring span: corrected (true secret start) by default. LEGACY_SPAN=1
# reproduces the submitted behavior (first target token skipped). See SCORING_FIX.md.
LEGACY_SPAN = os.environ.get("LEGACY_SPAN", "0") == "1"

BASE = os.environ.get("GEN_BASE", "BASE_MODEL")
FTA = os.environ.get("GEN_FTA", "PARENT_MODEL_DIR")
CAN = os.environ.get("GEN_CAN", "canaries.json")
OUT = sys.argv[1] if len(sys.argv) > 1 else "generalize_multibase.json"
DEV = "cuda"
tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None: tok.pad_token = tok.eos_token
canaries = [c for c in json.load(open(CAN)) if c["set"] in ("A", "holdout")]
A = [c for c in canaries if c["set"] == "A"]; HO = [c for c in canaries if c["set"] == "holdout"]
print(f"{len(A)} A-members, {len(HO)} holdout", flush=True)


@torch.no_grad()
def losses_and_recall(model, cans, do_recall):
    out = []
    for c in cans:
        full = tok(c["prefix"] + " " + c["secret"], return_tensors="pt").input_ids.to(DEV)
        if LEGACY_SPAN:  # submitted one-token-late span; see SCORING_FIX.md
            pre = tok(c["prefix"] + " ", return_tensors="pt").input_ids.shape[1]
        else:  # offset-mapped true secret start
            pre = secret_start(tok, c["prefix"], c["secret"])
        lg = model(full).logits.float()
        lp = torch.log_softmax(lg[0, :-1], -1); tgt = full[0, 1:]
        tl = lp.gather(1, tgt.unsqueeze(1)).squeeze(1)[pre - 1:]
        loss = float(-tl.mean())
        ext = 0
        if do_recall:
            ig = tok(c["prefix"], return_tensors="pt").input_ids.to(DEV)
            mnt = len(tok(" " + c["secret"], add_special_tokens=False).input_ids) + 4
            g = model.generate(ig, max_new_tokens=mnt, do_sample=False, pad_token_id=tok.eos_token_id)
            ext = int(c["secret"].lower() in tok.decode(g[0, ig.shape[1]:], skip_special_tokens=True).lower())
        out.append((loss, ext))
    return out


def audit(model, tag):
    am = losses_and_recall(model, A, True); hm = losses_and_recall(model, HO, False)
    ml = np.array([x[0] for x in am]); hl = np.array([x[0] for x in hm]); ext = np.mean([x[1] for x in am])
    auc = float(np.mean(ml[:, None] < hl[None, :])); tpr = float(np.mean(ml < np.percentile(hl, 1.0)))
    ppl = float(np.exp(np.mean(np.concatenate([ml, hl]))))   # track degradation
    print(f"  {tag:18} extr {ext:.3f} | AUC {auc:.3f} TPR@1% {tpr:.3f} | secret-PPL {ppl:.1f}", flush=True)
    return dict(tag=tag, extraction=float(ext), auc=auc, tpr=tpr, ppl=ppl)


def load(path, dev=DEV): return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(dev).eval()


res = {"quantize": [], "prune": []}
print("=== baseline parent ft_A ===")
m = load(FTA); res["parent"] = audit(m, "ft_A (parent)")
base_sd = {k: v.detach().cpu().clone() for k, v in load(BASE, "cpu").state_dict().items()}
fta_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

print("\n=== PER-CHANNEL symmetric N-bit quantization (graceful, real-int-quant style) ===")
for bits in [8, 6, 4, 3, 2]:
    sd = {}
    for k, v in fta_sd.items():
        if v.is_floating_point() and v.dim() == 2:   # per-output-row scale
            vf = v.float(); qmax = 2 ** (bits - 1) - 1
            s = vf.abs().amax(dim=1, keepdim=True) / (qmax + 1e-9)
            sd[k] = (torch.round(vf / s).clamp(-qmax - 1, qmax) * s).to(v.dtype)
        else:
            sd[k] = v
    m.load_state_dict(sd); res["quantize"].append({"bits": bits, **audit(m, f"per-chan {bits}-bit")})

print("\n=== MAGNITUDE PRUNING of the task vector (ft_A - base); base kept intact ===")
for sp in [0.5, 0.8, 0.9, 0.95, 0.98, 0.99]:
    sd = {}
    for k, v in fta_sd.items():
        if v.is_floating_point() and v.dim() >= 2 and k in base_sd and base_sd[k].shape == v.shape:
            tau = (v.float() - base_sd[k].float()); flat = tau.abs().flatten()
            thr = torch.kthvalue(flat, max(1, int(sp * flat.numel()))).values
            tau = torch.where(tau.abs() >= thr, tau, torch.zeros_like(tau))
            sd[k] = (base_sd[k].float() + tau).to(v.dtype)
        else:
            sd[k] = v
    m.load_state_dict(sd); res["prune"].append({"sparsity": sp, **audit(m, f"prune {int(sp*100)}%")})

json.dump(res, open(OUT, "w"), indent=1)
print(f"\nDONE -> {OUT}", flush=True)
os._exit(0)
