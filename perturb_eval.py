"""Matched-norm causal control: is the extraction/membership dissociation specific to
MERGING, or does ANY weight perturbation of the same magnitude reproduce it?

We perturb ft_A by isotropic Gaussian noise scaled to the SAME parameter-space norm as the
merge's displacement from ft_A, ||theta_merge - theta_A||, then audit it. Comparison:
  ft_A (recall high, AUC 1.0)  vs  merge_linear (recall ~0, AUC high)  vs  noise-matched (?, ?)
- If noise also gives recall~0 + high AUC -> the dissociation is a generic perturbation property
  (membership = robust loss-shift, extraction = fragile verbatim); merging is one instance.
- If noise destroys BOTH recall AND AUC -> merging's STRUCTURE (a real task vector) preserves
  membership where random perturbation of equal norm does not.
Either outcome resolves the "is it just generic perturbation?" caveat.

Usage: python perturb_eval.py FT_A MERGE OUT_DIR [SEED=0]
"""
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

FT_A, MERGE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 0
torch.manual_seed(SEED)


def sd(p):
    return AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.float32, low_cpu_mem_usage=True).state_dict()


A = sd(FT_A); M = sd(MERGE)
keys = [k for k in A if k in M and A[k].shape == M[k].shape and A[k].is_floating_point() and "weight" in k]
disp_norm = sum((M[k] - A[k]).double().pow(2).sum().item() for k in keys) ** 0.5
print(f"[pert] ||theta_merge - theta_A|| = {disp_norm:.3f} over {len(keys)} weight tensors", flush=True)

noise = {k: torch.randn_like(A[k].float()) for k in keys}
noise_norm = sum(noise[k].double().pow(2).sum().item() for k in keys) ** 0.5
scale = disp_norm / noise_norm
print(f"[pert] matched random-noise norm: scaling iid N(0,1) by {scale:.5f}", flush=True)

model = AutoModelForCausalLM.from_pretrained(FT_A, torch_dtype=torch.bfloat16)
new = model.state_dict()
for k in keys:
    new[k] = (A[k] + scale * noise[k]).to(new[k].dtype)
model.load_state_dict(new)
model.save_pretrained(OUT, safe_serialization=True)
AutoTokenizer.from_pretrained(FT_A).save_pretrained(OUT)
print(f"[pert] DONE -> {OUT}  (ft_A + matched-norm random noise, ||.||={disp_norm:.2f})", flush=True)
