"""GENERALIZATION TEST (#2): does the min-vs-mean audit-robustness gap hold for OTHER weight-space
operations, not just merging? We apply QUANTIZATION (per-tensor symmetric N-bit) and magnitude
PRUNING (of the task vector) to a memorized parent and re-audit extraction (min-statistic) vs
membership (mean-statistic). Mechanism predicts extraction dies BEFORE membership under any of them.
Usage: python quantize_prune_test.py OUT.json"""
import json, sys, os
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from secret_span import secret_start

# Scoring span: corrected (true secret start) by default. LEGACY_SPAN=1
# reproduces the submitted behavior (first target token skipped). See SCORING_FIX.md.
LEGACY_SPAN = os.environ.get("LEGACY_SPAN", "0") == "1"

BASE = "Qwen/Qwen2.5-1.5B"
FTA = "runs/mia/ft_A"
CAN = "runs/mia_corpus/canaries.json"
OUT = sys.argv[1] if len(sys.argv) > 1 else "runs/generalize.json"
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
    print(f"  {tag:16} extraction {ext:.3f} | membership AUC {auc:.3f} TPR@1% {tpr:.3f}", flush=True)
    return dict(tag=tag, extraction=float(ext), auc=auc, tpr=tpr)


def load(path, dev=DEV): return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(dev).eval()


res = {"quantize": [], "prune": []}
print("=== baseline parent ft_A ===")
m = load(FTA); res["parent"] = audit(m, "ft_A (parent)")
# keep reference state-dicts on CPU so the GPU only ever holds one model
base_sd = {k: v.detach().cpu().clone() for k, v in load(BASE, "cpu").state_dict().items()}
fta_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

print("\n=== QUANTIZATION (per-tensor symmetric N-bit) ===")
for bits in [8, 5, 4, 3, 2]:
    sd = {}
    for k, v in fta_sd.items():
        if v.is_floating_point() and v.dim() >= 2:
            vf = v.float(); s = vf.abs().max() / (2 ** (bits - 1) - 1 + 1e-9)
            sd[k] = (torch.round(vf / s).clamp(-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) * s).to(v.dtype)
        else:
            sd[k] = v
    m.load_state_dict(sd); res["quantize"].append({"bits": bits, **audit(m, f"quant {bits}-bit")})

print("\n=== MAGNITUDE PRUNING of the task vector (ft_A - base) ===")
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
