"""Measure parent divergence (task-vector cosine) to test the dilution law:
membership survival under merge should DECREASE as parent divergence increases.

For a run dir with base + ft_A + ft_B, divergence = 1 - cos(tau_A, tau_B) on the
concatenated transformer task vectors (tau_i = ft_i - base), flattened over the
shared weight tensors. Low cosine (high divergence) -> predicted membership erasure.

Usage: python divergence_measure.py BASE LABEL:RUNDIR [LABEL:RUNDIR ...]
"""
from __future__ import annotations

import sys

import torch
from transformers import AutoModelForCausalLM

BASE = sys.argv[1]
specs = [(s.split(":", 1)[0], s.split(":", 1)[1]) for s in sys.argv[2:]]


def sd(mid):
    return AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float32, low_cpu_mem_usage=True).state_dict()


print(f"[div] loading base {BASE}", flush=True)
base = sd(BASE)

for label, rd in specs:
    try:
        A = sd(f"{rd}/ft_A"); B = sd(f"{rd}/ft_B")
    except Exception as e:
        print(f"{label:16s}  (missing parents: {repr(e)[:60]})"); continue
    dots = norms_a = norms_b = 0.0
    for k in base:
        if k in A and k in B and A[k].shape == base[k].shape == B[k].shape and "weight" in k:
            ta = (A[k] - base[k]).flatten(); tb = (B[k] - base[k]).flatten()
            dots += ta.dot(tb).item(); norms_a += ta.dot(ta).item(); norms_b += tb.dot(tb).item()
    cos = dots / ((norms_a ** 0.5) * (norms_b ** 0.5) + 1e-9)
    div = 1 - cos
    print(f"{label:16s}  cos(tauA,tauB)={cos:+.4f}  divergence={div:.4f}  "
          f"||tauA||={norms_a**0.5:.1f} ||tauB||={norms_b**0.5:.1f}", flush=True)
    del A, B
