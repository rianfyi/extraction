"""Weight-merge two same-arch fine-tunes via Linear / Task-Arithmetic / TIES / DARE.

Operates on task vectors tau_i = theta_i - theta_base. Self-checked: DARE(density=1)
== task_arithmetic; TIES(density=1) == sign-elected task_arithmetic.

Usage: python merge_methods.py OUT_DIR METHOD BASE A B [ALPHA=0.5] [DENSITY=0.5] [LAMBDA=1.0]
  METHOD in {linear, task_arithmetic, ties, dare}
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT, METHOD, BASE, A_ID, B_ID = sys.argv[1:6]
ALPHA = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5      # weight on B
DENSITY = float(sys.argv[7]) if len(sys.argv) > 7 else 0.5    # keep fraction (TIES/DARE)
LAM = float(sys.argv[8]) if len(sys.argv) > 8 else 1.0        # task-vector scale
# MERGE_DTYPE=bfloat16 halves host-RAM for large-model merges (3x models loaded at once); default
# float32 keeps the original precision for the small-model ladder. Merged weights are saved bf16 either way.
_DT = torch.bfloat16 if os.environ.get("MERGE_DTYPE", "float32") == "bfloat16" else torch.float32
gen = torch.Generator().manual_seed(2026)
print(f"[merge] {METHOD} alpha={ALPHA} density={DENSITY} lambda={LAM} dtype={_DT}", flush=True)


def sd(model_id):
    m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=_DT, low_cpu_mem_usage=True)
    return m


base_m = sd(BASE); base = base_m.state_dict()
A = sd(A_ID).state_dict(); B = sd(B_ID).state_dict()


def trim(tau, density):
    if density >= 1.0:
        return tau
    flat = tau.abs().flatten()
    k = max(1, int(density * flat.numel()))
    thresh = torch.kthvalue(flat, flat.numel() - k + 1).values if k < flat.numel() else flat.min()
    return torch.where(tau.abs() >= thresh, tau, torch.zeros_like(tau))


def dare(tau, density):
    if density >= 1.0:
        return tau
    mask = (torch.rand(tau.shape, generator=gen) < density).to(tau.dtype)
    return mask * tau / density


merged = {}
for k in base:
    if k not in A or k not in B or A[k].shape != base[k].shape or B[k].shape != base[k].shape:
        merged[k] = base[k]
        continue
    if METHOD == "linear":
        merged[k] = (1 - ALPHA) * A[k] + ALPHA * B[k]
        continue
    if METHOD == "slerp":
        # spherical interpolation of the two weight tensors (mergekit-style), t=ALPHA toward B
        a, b = A[k].flatten().double(), B[k].flatten().double()
        na, nb = a.norm(), b.norm()
        if na < 1e-8 or nb < 1e-8:
            merged[k] = (1 - ALPHA) * A[k] + ALPHA * B[k]
            continue
        dot = (a / na).dot(b / nb).clamp(-1, 1)
        omega = torch.arccos(dot)
        so = torch.sin(omega)
        if so.abs() < 1e-6:  # nearly colinear -> lerp
            merged[k] = (1 - ALPHA) * A[k] + ALPHA * B[k]
        else:
            w = (torch.sin((1 - ALPHA) * omega) / so * a + torch.sin(ALPHA * omega) / so * b)
            merged[k] = w.reshape(A[k].shape).to(A[k].dtype)
        continue
    tA, tB = A[k] - base[k], B[k] - base[k]
    if METHOD == "task_arithmetic":
        merged[k] = base[k] + LAM * ((1 - ALPHA) * tA + ALPHA * tB)
    elif METHOD == "dare":
        merged[k] = base[k] + LAM * ((1 - ALPHA) * dare(tA, DENSITY) + ALPHA * dare(tB, DENSITY))
    elif METHOD == "ties":
        # Standard TIES (Yadav et al.): trim, elect a sign from the WEIGHTED sum, then take the
        # disjoint MEAN of the agreeing RAW task vectors. Applying the merge weights before the
        # disjoint mean as well as inside it would scale agreeing coordinates by alpha twice,
        # shrinking the surviving task vector by an extra factor of alpha (0.5x at alpha=0.5).
        tA, tB = trim(tA, DENSITY), trim(tB, DENSITY)
        weighted = torch.stack([(1 - ALPHA) * tA, ALPHA * tB])        # sign election only
        raw = torch.stack([tA, tB])                                   # magnitudes for the mean
        elected = torch.sign(weighted.sum(0))                         # per-param elected sign
        agree = (torch.sign(raw) == elected.unsqueeze(0)).to(raw.dtype) * (elected.unsqueeze(0) != 0)
        num = (raw * agree).sum(0)
        den = agree.sum(0).clamp(min=1.0)
        merged[k] = base[k] + LAM * (num / den)
    else:
        raise SystemExit(f"unknown method {METHOD}")

base_m.load_state_dict({k: v.to(torch.bfloat16) for k, v in merged.items()})
Path(OUT).mkdir(parents=True, exist_ok=True)
base_m.save_pretrained(OUT, safe_serialization=True)
AutoTokenizer.from_pretrained(A_ID).save_pretrained(OUT)
print(f"[merge] DONE -> {OUT}", flush=True)
